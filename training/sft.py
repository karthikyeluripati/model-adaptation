"""
Supervised Fine-Tuning (SFT) with LoRA / PEFT.

Pipeline:
  1. Load base GPT-2 tokenizer + model
  2. Attach LoRA adapters (via peft)
  3. Build a causal-LM dataset where the full "Input: ... Output: ..." string
     is the label — loss is computed over the entire sequence.
  4. Train with a standard AdamW loop; log loss every N steps.
  5. Save adapter weights + merged model to output_dir.

Run standalone:
    python training/sft.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

try:
    from peft import LoraConfig, TaskType, get_peft_model, PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("[SFT] Warning: peft not installed. Training without LoRA.")

from configs.config_loader import Config, load_config
from models.base_model import format_training_example


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class SFTDataset(Dataset):
    """Causal-LM dataset — each item is the full input+output string tokenised."""

    def __init__(self, examples: List[dict], tokenizer, max_length: int):
        self.samples = []
        for ex in examples:
            text = format_training_example(ex["input"], ex["output"])
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
            # Labels = input_ids; padding tokens masked with -100
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class SFTTrainer:
    """
    LoRA-based Supervised Fine-Tuning trainer.

    Parameters
    ----------
    config : Config
    """

    def __init__(self, config: Config):
        self.config = config
        self.train_cfg = config.sft
        self.lora_cfg = config.lora
        self.device = torch.device(config.model.device)
        self.log: List[dict] = []

    # ------------------------------------------------------------------

    def train(self) -> dict:
        """
        Full training loop.

        Returns
        -------
        training_summary : dict
        """
        t0 = time.time()

        # 1. Load data
        train_examples = self._load_data(self.config.resolve(self.config.data.train_path))
        val_examples = self._load_data(self.config.resolve(self.config.data.val_path))
        print(f"[SFT] Train: {len(train_examples)} | Val: {len(val_examples)}")

        # 2. Tokenizer + model
        model_name = self.config.model.name
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        base_model = AutoModelForCausalLM.from_pretrained(model_name)

        # 3. Attach LoRA
        if PEFT_AVAILABLE:
            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.lora_cfg.r,
                lora_alpha=self.lora_cfg.lora_alpha,
                lora_dropout=self.lora_cfg.lora_dropout,
                target_modules=self.lora_cfg.target_modules,
                bias=self.lora_cfg.bias,
            )
            model = get_peft_model(base_model, peft_config)
            model.print_trainable_parameters()
        else:
            model = base_model

        model.to(self.device)
        model.train()

        # 4. DataLoaders
        train_dataset = SFTDataset(train_examples, tokenizer, self.train_cfg.max_length)
        val_dataset = SFTDataset(val_examples, tokenizer, self.train_cfg.max_length)
        train_loader = DataLoader(
            train_dataset, batch_size=self.train_cfg.batch_size, shuffle=True
        )
        val_loader = DataLoader(val_dataset, batch_size=self.train_cfg.batch_size)

        # 5. Optimizer + scheduler
        optimizer = AdamW(
            model.parameters(),
            lr=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
        )
        total_steps = (
            len(train_loader)
            // self.train_cfg.gradient_accumulation_steps
            * self.train_cfg.num_epochs
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.train_cfg.warmup_steps,
            num_training_steps=total_steps,
        )

        # 6. Training loop
        global_step = 0
        best_val_loss = float("inf")
        out_dir = self.config.resolve(self.train_cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"[SFT] Starting training for {self.train_cfg.num_epochs} epoch(s) ...")
        print(f"[SFT] Output dir: {out_dir}")

        for epoch in range(1, self.train_cfg.num_epochs + 1):
            epoch_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader, 1):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss / self.train_cfg.gradient_accumulation_steps
                loss.backward()
                epoch_loss += outputs.loss.item()

                if step % self.train_cfg.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % self.train_cfg.logging_steps == 0:
                        avg = epoch_loss / step
                        print(
                            f"  Epoch {epoch} | Step {global_step} | "
                            f"Loss: {avg:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                        )
                        self.log.append(
                            {
                                "epoch": epoch,
                                "step": global_step,
                                "train_loss": round(avg, 6),
                                "lr": scheduler.get_last_lr()[0],
                            }
                        )

                    # Checkpoint
                    if global_step % self.train_cfg.save_steps == 0:
                        ckpt = out_dir / f"checkpoint-{global_step}"
                        self._save(model, tokenizer, ckpt)

            # End-of-epoch validation loss
            val_loss = self._eval_loss(model, val_loader)
            print(
                f"[SFT] Epoch {epoch} complete | "
                f"Train Loss: {epoch_loss/len(train_loader):.4f} | "
                f"Val Loss: {val_loss:.4f}"
            )
            self.log.append(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "val_loss": round(val_loss, 6),
                }
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save(model, tokenizer, out_dir / "best")

        # Final save
        self._save(model, tokenizer, out_dir / "final")

        elapsed = time.time() - t0
        summary = {
            "mode": "sft",
            "model": self.config.model.name,
            "lora_r": self.lora_cfg.r if PEFT_AVAILABLE else None,
            "epochs": self.train_cfg.num_epochs,
            "best_val_loss": round(best_val_loss, 6),
            "train_examples": len(train_examples),
            "val_examples": len(val_examples),
            "training_time_s": round(elapsed, 2),
            "output_dir": str(out_dir / "final"),
            "log": self.log,
        }
        self._save_log(summary, out_dir / "training_log.json")
        print(f"[SFT] Training complete in {elapsed:.1f}s. Best val loss: {best_val_loss:.4f}")
        return summary

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _eval_loss(self, model, loader: DataLoader) -> float:
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                loss = model(**batch).loss
                total += loss.item()
                count += 1
        model.train()
        return total / count if count else float("inf")

    def _save(self, model, tokenizer, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(path))
        tokenizer.save_pretrained(str(path))
        print(f"  [SFT] Saved checkpoint -> {path}")

    def _save_log(self, summary: dict, path: Path):
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)

    def _load_data(self, path: Path) -> List[dict]:
        with open(path) as f:
            return json.load(f)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SFT training")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    trainer = SFTTrainer(cfg)
    trainer.train()
