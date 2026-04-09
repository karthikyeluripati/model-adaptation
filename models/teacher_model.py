"""
TeacherModel — wraps the Anthropic Claude API as the distillation teacher.

Responsibilities:
  - Call Claude to generate high-quality target outputs for each training example
  - Rate-limit / retry on transient errors
  - Return structured distillation records ready to write to disk
"""

from __future__ import annotations

import os
import time
from typing import List, Optional

import anthropic

from configs.config_loader import TeacherConfig


# ---------------------------------------------------------------------------
# System prompt that primes the teacher for concise, accurate answers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert assistant. Answer questions accurately and concisely. "
    "For factual questions, give a brief direct answer. "
    "For reasoning questions, show key steps then state the answer. "
    "For extraction questions, extract only the requested information. "
    "Keep answers short — one sentence to a short paragraph at most."
)


class TeacherModel:
    """
    Claude-backed teacher used to generate distillation targets.

    Parameters
    ----------
    config : TeacherConfig
    api_key : str | None
        If None, reads from ANTHROPIC_API_KEY environment variable.
    """

    def __init__(self, config: TeacherConfig, api_key: Optional[str] = None):
        self.config = config
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not resolved_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. "
                "Export it or pass api_key= explicitly."
            )
        self.client = anthropic.Anthropic(api_key=resolved_key)
        print(f"[TeacherModel] Using '{config.model_id}' as teacher.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, input_text: str) -> tuple[str, float]:
        """
        Call the teacher model for a single input.

        Returns
        -------
        output : str
        latency_s : float
        """
        start = time.perf_counter()
        message = self.client.messages.create(
            model=self.config.model_id,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": input_text}],
        )
        latency = time.perf_counter() - start
        output = message.content[0].text.strip()
        return output, latency

    def generate_distillation_dataset(
        self,
        examples: List[dict],
        delay_between_calls: float = 0.2,
    ) -> List[dict]:
        """
        Run every example through the teacher and return enriched records.

        Each output record has the original fields plus:
          - "teacher_output"   : teacher-generated answer
          - "teacher_latency"  : seconds
          - "teacher_model"    : model id used

        Parameters
        ----------
        examples : list of dataset records (must have "input" key)
        delay_between_calls : float
            Seconds to sleep between API calls to avoid rate limiting.
        """
        BILLING_ERRORS = {"credit_balance_too_low", "insufficient_quota", "billing"}
        consecutive_failures = 0
        MAX_CONSECUTIVE_FAILURES = 3

        results = []
        total = len(examples)
        for i, ex in enumerate(examples, 1):
            try:
                teacher_out, latency = self.generate(ex["input"])
                record = {
                    **ex,
                    "teacher_output": teacher_out,
                    "teacher_latency": round(latency, 4),
                    "teacher_model": self.config.model_id,
                }
                results.append(record)
                consecutive_failures = 0
                print(
                    f"  [{i:>3}/{total}] {ex['id']} | "
                    f"{latency:.2f}s | {teacher_out[:60]!r}"
                )
            except anthropic.BadRequestError as e:
                err_msg = str(e).lower()
                # Abort immediately on billing errors — no point calling 152 times
                if any(kw in err_msg for kw in BILLING_ERRORS):
                    raise RuntimeError(
                        "\n\n[TeacherModel] Billing error — credit balance too low.\n"
                        "Add credits at: https://console.anthropic.com/settings/billing\n"
                        "Then re-run with: --force-regen\n"
                    ) from e
                consecutive_failures += 1
                print(f"  [{i:>3}/{total}] ERROR on {ex['id']}: {e}")
                results.append({**ex, "teacher_output": None, "teacher_latency": None, "teacher_model": self.config.model_id})
            except anthropic.APIError as e:
                consecutive_failures += 1
                print(f"  [{i:>3}/{total}] ERROR on {ex['id']}: {e}")
                results.append({**ex, "teacher_output": None, "teacher_latency": None, "teacher_model": self.config.model_id})
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(
                        f"[TeacherModel] Aborting — {consecutive_failures} consecutive API failures. "
                        "Check your API key and network connection."
                    ) from e

            if delay_between_calls > 0 and i < total:
                time.sleep(delay_between_calls)

        return results
