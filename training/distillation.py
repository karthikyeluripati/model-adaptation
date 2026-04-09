"""
Knowledge Distillation — teacher → student pipeline.

Two-phase process:
  Phase 1 (offline):  Call the teacher (Claude) on every training example
                      and save teacher outputs to data/distilled/.
  Phase 2 (training): Fine-tune the student model on teacher outputs using
                      LoRA + a combined cross-entropy loss (same as SFT).

The distillation loss is simply standard cross-entropy on the teacher's
answers — "response-based" distillation that is practical with black-box
teacher APIs where logits are unavailable.

For teachers where logits ARE available, uncomment the KL-divergence path.

Run standalone:
    python training/distillation.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

try:
    from peft import LoraConfig, TaskType, get_peft_model
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

from configs.config_loader import Config, load_config
from models.base_model import format_training_example
from models.teacher_model import TeacherModel


# ---------------------------------------------------------------------------
# Dataset — uses teacher_output as the target label
# ---------------------------------------------------------------------------


class DistillationDataset(Dataset):
    """
    Like SFTDataset but uses `teacher_output` as the target when available,
    falling back to the ground-truth `output`.
    """

    def __init__(self, examples: List[dict], tokenizer, max_length: int):
        self.samples = []
        for ex in examples:
            target = ex.get("teacher_output") or ex["output"]
            text = format_training_example(ex["input"], target)
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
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
# DistillationTrainer
# ---------------------------------------------------------------------------


class DistillationTrainer:
    """
    Two-phase distillation: teacher generation + student training.

    Parameters
    ----------
    config : Config
    """

    def __init__(self, config: Config):
        self.config = config
        self.dist_cfg = config.distillation
        self.lora_cfg = config.lora
        self.device = torch.device(config.model.device)
        self.log: List[dict] = []

    # ------------------------------------------------------------------
    # Phase 1: generate distillation dataset from teacher
    # ------------------------------------------------------------------

    def generate_teacher_data(
        self,
        api_key: Optional[str] = None,
        force_regen: bool = False,
        use_local_teacher: bool = False,
    ) -> List[dict]:
        """
        Run the teacher model over the training set and save outputs.

        Parameters
        ----------
        use_local_teacher : bool
            If True, use GPT-2 Medium (345M) as a local teacher instead of
            the Claude API. Useful when API credits are unavailable.
            Skips generation if distilled dataset already exists (unless force_regen).
        """
        out_path = self.config.resolve(self.config.data.distilled_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and not force_regen:
            print(f"[Distillation] Loading existing teacher data from {out_path}")
            with open(out_path) as f:
                return json.load(f)

        train_path = self.config.resolve(self.config.data.train_path)
        with open(train_path) as f:
            train_examples = json.load(f)

        if use_local_teacher:
            return self._generate_local_teacher_data(train_examples, out_path)

        print(f"[Distillation] Running teacher on {len(train_examples)} examples ...")
        teacher = TeacherModel(self.config.teacher, api_key=api_key)
        distilled = teacher.generate_distillation_dataset(train_examples)

        with open(out_path, "w") as f:
            json.dump(distilled, f, indent=2)
        print(f"[Distillation] Teacher data saved to {out_path}")
        return distilled

    # ------------------------------------------------------------------
    # Phase 2: train student on teacher outputs
    # ------------------------------------------------------------------

    def _generate_local_teacher_data(self, train_examples: List[dict], out_path) -> List[dict]:
        """
        Use GPT-2 Medium (345M) as a local teacher to generate distillation targets.
        Larger than the GPT-2 Small student (117M) — demonstrates the distillation
        hierarchy without any API dependency.
        """
        import time as _time
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from models.base_model import format_prompt

        TEACHER_MODEL = "gpt2-medium"
        print(f"[Distillation] Using local teacher: {TEACHER_MODEL} (345M params)")
        print(f"[Distillation] Generating teacher outputs for {len(train_examples)} examples ...")

        tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(TEACHER_MODEL)
        model.to(self.device)
        model.eval()

        results = []
        total = len(train_examples)
        for i, ex in enumerate(train_examples, 1):
            prompt = format_prompt(ex["input"])
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400).to(self.device)
            t0 = _time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            latency = _time.perf_counter() - t0
            prompt_len = inputs["input_ids"].shape[1]
            teacher_out = tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True).strip()

            results.append({
                **ex,
                "teacher_output": teacher_out if teacher_out else ex["output"],
                "teacher_latency": round(latency, 4),
                "teacher_model": TEACHER_MODEL,
            })
            if i % 20 == 0 or i == total:
                print(f"  [{i:>3}/{total}] {ex['id']} | {latency:.2f}s | {teacher_out[:50]!r}")

        # Cleanup to free RAM before student training
        del model
        import gc; gc.collect()

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[Distillation] Local teacher data saved -> {out_path}")
        return results

    def train(self, distilled_examples: Optional[List[dict]] = None) -> dict:
        """
        Train the student model on distilled data.

        Parameters
        ----------
        distilled_examples : list | None
            Pre-loaded distilled dataset. If None, loads from disk.

        Returns
        -------
        training_summary : dict
        """
        t0 = time.time()

        if distilled_examples is None:
            out_path = self.config.resolve(self.config.data.distilled_path)
            if not out_path.exists():
                raise FileNotFoundError(
                    f"Distilled dataset not found at {out_path}. "
                    "Run generate_teacher_data() first."
                )
            with open(out_path) as f:
                distilled_examples = json.load(f)

        val_path = self.config.resolve(self.config.data.val_path)
        with open(val_path) as f:
            val_examples = json.load(f)

        print(
            f"[Distillation] Train: {len(distilled_examples)} | Val: {len(val_examples)}"
        )

        # Tokenizer + model
        model_name = self.config.model.name
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        base_model = AutoModelForCausalLM.from_pretrained(model_name)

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

        train_dataset = DistillationDataset(
            distilled_examples, tokenizer, self.dist_cfg.max_length
        )
        val_dataset = DistillationDataset(
            val_examples, tokenizer, self.dist_cfg.max_length
        )
        train_loader = DataLoader(
            train_dataset, batch_size=self.dist_cfg.batch_size, shuffle=True
        )
        val_loader = DataLoader(val_dataset, batch_size=self.dist_cfg.batch_size)

        optimizer = AdamW(
            model.parameters(),
            lr=self.dist_cfg.learning_rate,
            weight_decay=self.dist_cfg.weight_decay,
        )
        total_steps = (
            len(train_loader)
            // self.dist_cfg.gradient_accumulation_steps
            * self.dist_cfg.num_epochs
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.dist_cfg.warmup_steps,
            num_training_steps=max(total_steps, 1),
        )

        global_step = 0
        best_val_loss = float("inf")
        out_dir = self.config.resolve(self.dist_cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"[Distillation] Training for {self.dist_cfg.num_epochs} epoch(s) ...")

        for epoch in range(1, self.dist_cfg.num_epochs + 1):
            epoch_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader, 1):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss / self.dist_cfg.gradient_accumulation_steps
                loss.backward()
                epoch_loss += outputs.loss.item()

                if step % self.dist_cfg.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % self.dist_cfg.logging_steps == 0:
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
                            }
                        )

                    if global_step % self.dist_cfg.save_steps == 0:
                        ckpt = out_dir / f"checkpoint-{global_step}"
                        self._save(model, tokenizer, ckpt)

            val_loss = self._eval_loss(model, val_loader)
            print(
                f"[Distillation] Epoch {epoch} | "
                f"Train Loss: {epoch_loss/len(train_loader):.4f} | "
                f"Val Loss: {val_loss:.4f}"
            )
            self.log.append({"epoch": epoch, "step": global_step, "val_loss": round(val_loss, 6)})

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save(model, tokenizer, out_dir / "best")

        self._save(model, tokenizer, out_dir / "final")

        elapsed = time.time() - t0
        summary = {
            "mode": "distillation",
            "teacher_model": self.config.teacher.model_id,
            "student_model": self.config.model.name,
            "lora_r": self.lora_cfg.r if PEFT_AVAILABLE else None,
            "epochs": self.dist_cfg.num_epochs,
            "best_val_loss": round(best_val_loss, 6),
            "train_examples": len(distilled_examples),
            "val_examples": len(val_examples),
            "training_time_s": round(elapsed, 2),
            "output_dir": str(out_dir / "final"),
            "log": self.log,
        }
        with open(out_dir / "training_log.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(
            f"[Distillation] Complete in {elapsed:.1f}s. Best val loss: {best_val_loss:.4f}"
        )
        return summary

    # ------------------------------------------------------------------

    def _eval_loss(self, model, loader: DataLoader) -> float:
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                total += model(**batch).loss.item()
                count += 1
        model.train()
        return total / count if count else float("inf")

    def _save(self, model, tokenizer, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(path))
        tokenizer.save_pretrained(str(path))
        print(f"  [Distillation] Saved -> {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run distillation pipeline")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--api-key", default=None, help="Anthropic API key")
    parser.add_argument("--skip-teacher", action="store_true",
                        help="Skip teacher generation (use existing distilled data)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    trainer = DistillationTrainer(cfg)

    if not args.skip_teacher:
        distilled = trainer.generate_teacher_data(api_key=args.api_key)
    else:
        distilled = None

    trainer.train(distilled_examples=distilled)
