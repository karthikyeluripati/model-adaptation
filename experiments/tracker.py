"""
Experiment Tracker — persists runs to a JSON log file.

Every run stores:
  - run_id          : unique identifier (timestamp-based)
  - timestamp       : ISO 8601
  - mode            : "base_eval" | "sft" | "distillation" | "eval"
  - model_label     : short name for display
  - config_snapshot : key hyperparameters
  - metrics         : evaluation results
  - training_summary: loss curves, timing (if applicable)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from configs.config_loader import Config


class ExperimentTracker:
    """
    Append-only JSON log of experiment runs.

    Parameters
    ----------
    config : Config
    """

    def __init__(self, config: Config):
        self.config = config
        log_path = config.resolve(config.experiment.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self._runs: list = self._load_existing()

    # ------------------------------------------------------------------

    def log_run(
        self,
        mode: str,
        model_label: str,
        metrics: Optional[dict] = None,
        training_summary: Optional[dict] = None,
        extra: Optional[dict] = None,
    ) -> str:
        """
        Persist one experiment run.

        Returns
        -------
        run_id : str
        """
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
        record: Dict[str, Any] = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "model_label": model_label,
            "config_snapshot": self._config_snapshot(),
        }
        if metrics:
            # Strip per-example arrays from the top-level log (keep them in predictions file)
            record["metrics"] = {
                k: v for k, v in metrics.items() if not k.startswith("_per_example")
            }
        if training_summary:
            record["training_summary"] = {
                k: v for k, v in training_summary.items() if k != "log"
            }
            # Keep loss curve separately, compacted
            if "log" in training_summary:
                record["loss_curve"] = training_summary["log"]
        if extra:
            record["extra"] = extra

        self._runs.append(record)
        self._save()
        print(f"[Tracker] Run logged: {run_id}")
        return run_id

    def print_history(self):
        """Print a summary table of all logged runs."""
        if not self._runs:
            print("[Tracker] No runs logged yet.")
            return

        print(f"\n{'='*70}")
        print("  EXPERIMENT HISTORY")
        print(f"{'='*70}")
        header = f"{'Run ID':<28} {'Mode':<14} {'Label':<14} {'EM':>6} {'RL':>6} {'Sim':>6}"
        print(header)
        print("-" * 70)
        for run in self._runs:
            m = run.get("metrics", {})
            em = f"{m.get('exact_match', 0):.3f}" if "exact_match" in m else "N/A"
            rl = f"{m.get('rougeL', 0):.3f}" if "rougeL" in m else "N/A"
            sim = f"{m.get('semantic_similarity', 0):.3f}" if "semantic_similarity" in m else "N/A"
            print(
                f"{run['run_id']:<28} {run['mode']:<14} {run['model_label']:<14} "
                f"{em:>6} {rl:>6} {sim:>6}"
            )
        print()

    def get_best_run(self, metric: str = "exact_match") -> Optional[dict]:
        """Return the run with the highest value for a given metric."""
        scored = [
            (run, run.get("metrics", {}).get(metric, -1))
            for run in self._runs
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[0][0] if scored else None

    # ------------------------------------------------------------------

    def _load_existing(self) -> list:
        if self.log_path.exists():
            try:
                with open(self.log_path) as f:
                    data = json.load(f)
                return data if isinstance(data, list) else []
            except (json.JSONDecodeError, ValueError):
                return []
        return []

    def _save(self):
        with open(self.log_path, "w") as f:
            json.dump(self._runs, f, indent=2)

    def _config_snapshot(self) -> dict:
        return {
            "base_model": self.config.model.name,
            "teacher_model": self.config.teacher.model_id,
            "lora_r": self.config.lora.r,
            "sft_lr": self.config.sft.learning_rate,
            "sft_epochs": self.config.sft.num_epochs,
            "distill_lr": self.config.distillation.learning_rate,
            "distill_epochs": self.config.distillation.num_epochs,
        }
