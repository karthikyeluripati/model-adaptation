"""
BaseModel — wraps a HuggingFace causal-LM (default: GPT-2).

Responsibilities:
  - Load / reload from a checkpoint directory
  - Generate predictions given a list of prompts
  - Report generation latency per sample
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from configs.config_loader import ModelConfig


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------
# We frame every example as:
#   Input: <user input>
#   Output:
# and ask the model to complete from "Output:".

PROMPT_TEMPLATE = "Input: {input}\nOutput:"


def format_prompt(input_text: str) -> str:
    return PROMPT_TEMPLATE.format(input=input_text.strip())


def format_training_example(input_text: str, output_text: str) -> str:
    """Full input+output string used during training."""
    return f"Input: {input_text.strip()}\nOutput: {output_text.strip()}"


# ---------------------------------------------------------------------------
# BaseModel
# ---------------------------------------------------------------------------


class BaseModel:
    """
    Thin wrapper around a HuggingFace AutoModelForCausalLM.

    Parameters
    ----------
    config : ModelConfig
        Loaded from config.yaml.
    checkpoint_path : str | None
        If provided, load weights from this directory instead of the
        default HuggingFace hub model.
    """

    def __init__(self, config: ModelConfig, checkpoint_path: Optional[str] = None):
        self.config = config
        self.device = torch.device(config.device)
        model_id = checkpoint_path if checkpoint_path else config.name

        print(f"[BaseModel] Loading '{model_id}' on {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)

        # GPT-2 has no pad token by default — use eos
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model.to(self.device)
        self.model.eval()
        print(f"[BaseModel] Loaded. Parameters: {self._param_count():,}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, input_text: str) -> tuple[str, float]:
        """
        Generate a prediction for a single input.

        Returns
        -------
        prediction : str
        latency_s  : float  (wall-clock seconds)
        """
        prompt = format_prompt(input_text)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,          # greedy — deterministic eval
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        latency = time.perf_counter() - start

        # Decode only the newly generated tokens (skip the prompt)
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = outputs[0][prompt_len:]
        prediction = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return prediction, latency

    def predict_batch(
        self, input_texts: List[str]
    ) -> List[tuple[str, float]]:
        """Generate predictions for a list of inputs sequentially."""
        results = []
        for text in input_texts:
            results.append(self.predict(text))
        return results

    def get_model(self):
        return self.model

    def get_tokenizer(self):
        return self.tokenizer

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _param_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
