"""
Evaluator — runs a model over the validation set and collects results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from configs.config_loader import Config
from models.base_model import BaseModel
from evals.metrics import compute_all_metrics


class Evaluator:
    """
    Evaluate a BaseModel against a dataset split.

    Parameters
    ----------
    model : BaseModel
    config : Config
    """

    def __init__(self, model: BaseModel, config: Config):
        self.model = model
        self.config = config

    def run(
        self,
        dataset_path: Optional[str] = None,
        split: str = "val",
        model_label: str = "model",
        save_predictions: bool = True,
    ) -> dict:
        """
        Evaluate the model on a dataset file.

        Parameters
        ----------
        dataset_path : str | None
            Path to a JSON file with dataset records.
            Defaults to val split from config.
        split : str
            Used only for display / file-naming.
        model_label : str
            Short label for this model (e.g. "base", "sft", "distilled").
        save_predictions : bool
            If True, writes predictions to experiments/<label>_predictions.json.

        Returns
        -------
        results : dict  (metrics + metadata)
        """
        if dataset_path is None:
            dataset_path = self.config.resolve(self.config.data.val_path)
        else:
            dataset_path = Path(dataset_path)

        examples = self._load(dataset_path)
        print(f"\n[Evaluator] Running '{model_label}' on {len(examples)} examples ({split} split) ...")

        predictions, references, latencies, ids = [], [], [], []
        task_types = []

        for i, ex in enumerate(examples, 1):
            pred, lat = self.model.predict(ex["input"])
            predictions.append(pred)
            references.append(ex["output"])
            latencies.append(lat)
            ids.append(ex["id"])
            task_types.append(ex.get("task_type", "unknown"))

            if i % 10 == 0 or i == len(examples):
                print(f"  {i}/{len(examples)} evaluated ...")

        metrics = compute_all_metrics(predictions, references, latencies)
        metrics["model_label"] = model_label
        metrics["split"] = split
        metrics["dataset_path"] = str(dataset_path)

        # Per-task breakdown
        metrics["per_task"] = self._per_task_metrics(
            predictions, references, latencies, task_types
        )

        if save_predictions:
            self._save_predictions(
                ids, predictions, references, latencies, task_types, model_label
            )

        self._print_summary(metrics)
        return metrics

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self, path: Path) -> List[dict]:
        with open(path) as f:
            return json.load(f)

    def _per_task_metrics(
        self,
        predictions: List[str],
        references: List[str],
        latencies: List[float],
        task_types: List[str],
    ) -> dict:
        from evals.metrics import compute_exact_match, compute_rouge
        tasks = sorted(set(task_types))
        breakdown = {}
        for task in tasks:
            idx = [i for i, t in enumerate(task_types) if t == task]
            preds = [predictions[i] for i in idx]
            refs = [references[i] for i in idx]
            lats = [latencies[i] for i in idx]
            em = compute_exact_match(preds, refs)["exact_match"]
            rouge = compute_rouge(preds, refs)["rougeL"]
            breakdown[task] = {
                "n": len(idx),
                "exact_match": round(em, 4),
                "rougeL": round(rouge, 4),
                "latency_mean_s": round(sum(lats) / len(lats), 4),
            }
        return breakdown

    def _save_predictions(
        self,
        ids, predictions, references, latencies, task_types, model_label
    ):
        out_dir = self.config.resolve(self.config.experiment.results_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        records = [
            {
                "id": eid,
                "task_type": tt,
                "prediction": pred,
                "reference": ref,
                "latency_s": round(lat, 4),
            }
            for eid, tt, pred, ref, lat in zip(
                ids, task_types, predictions, references, latencies
            )
        ]
        out_path = out_dir / f"{model_label}_predictions.json"
        with open(out_path, "w") as f:
            json.dump(records, f, indent=2)
        print(f"[Evaluator] Predictions saved to {out_path}")

    def _print_summary(self, metrics: dict):
        print(f"\n{'='*55}")
        print(f"  Results for: {metrics['model_label']}")
        print(f"{'='*55}")
        print(f"  Exact Match         : {metrics['exact_match']:.4f}")
        print(f"  ROUGE-L             : {metrics['rougeL']:.4f}")
        print(f"  Semantic Similarity : {metrics['semantic_similarity']:.4f}")
        print(f"  Latency (mean)      : {metrics['latency_mean_s']:.4f}s")
        print(f"  Latency (p95)       : {metrics['latency_p95_s']:.4f}s")
        print(f"{'='*55}")
        if "per_task" in metrics:
            print("  Per-task breakdown:")
            for task, vals in metrics["per_task"].items():
                print(
                    f"    {task:12s} | EM={vals['exact_match']:.3f} "
                    f"| RL={vals['rougeL']:.3f} | lat={vals['latency_mean_s']:.3f}s"
                )
        print()
