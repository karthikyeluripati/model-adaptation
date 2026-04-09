"""
ComparisonReport — renders a before-vs-after table and saves a JSON summary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


DISPLAY_METRICS = [
    ("exact_match", "Exact Match", ".4f"),
    ("rougeL", "ROUGE-L", ".4f"),
    ("semantic_similarity", "Semantic Sim", ".4f"),
    ("latency_mean_s", "Latency (s)", ".4f"),
]


class ComparisonReport:
    """
    Collects evaluation dicts from multiple model runs and renders a
    comparison table.

    Usage
    -----
    report = ComparisonReport()
    report.add("base", base_metrics)
    report.add("sft", sft_metrics)
    report.add("distilled", distill_metrics)
    report.print_table()
    report.save("experiments/comparison.json")
    """

    def __init__(self):
        self._results: Dict[str, dict] = {}
        self._order: List[str] = []

    def add(self, label: str, metrics: dict):
        self._results[label] = metrics
        if label not in self._order:
            self._order.append(label)

    # ------------------------------------------------------------------

    def print_table(self):
        if not self._results:
            print("No results to compare.")
            return

        col_w = 16
        labels = self._order
        header = f"{'Metric':<22}" + "".join(f"{lbl:>{col_w}}" for lbl in labels)
        sep = "-" * len(header)

        print(f"\n{'='*len(header)}")
        print("  MODEL COMPARISON REPORT")
        print(f"{'='*len(header)}")
        print(header)
        print(sep)

        # Reference model is the first one added (base)
        ref_label = labels[0] if labels else None

        for metric_key, metric_name, fmt in DISPLAY_METRICS:
            row = f"{metric_name:<22}"
            ref_val = self._results.get(ref_label, {}).get(metric_key, None)
            for lbl in labels:
                val = self._results[lbl].get(metric_key, None)
                if val is None:
                    row += f"{'N/A':>{col_w}}"
                else:
                    cell = format(val, fmt[1:])  # strip leading '.'
                    # Add improvement delta vs reference
                    if lbl != ref_label and ref_val is not None:
                        delta = val - ref_val
                        sign = "+" if delta >= 0 else ""
                        # For latency, lower is better
                        if "latency" in metric_key:
                            sign = "+" if delta <= 0 else "-"
                        cell += f" ({sign}{delta:+.3f})"
                    row += f"{cell:>{col_w}}"
            print(row)

        print(sep)

        # Improvement % summary
        if len(labels) > 1:
            print("\n  Improvement over base (EM):")
            base_em = self._results.get(ref_label, {}).get("exact_match", 0.0)
            for lbl in labels[1:]:
                lbl_em = self._results[lbl].get("exact_match", 0.0)
                if base_em > 0:
                    pct = (lbl_em - base_em) / base_em * 100
                    print(f"    {lbl}: {pct:+.1f}%")
                else:
                    abs_gain = lbl_em - base_em
                    print(f"    {lbl}: +{abs_gain:.4f} (absolute, base=0)")

        print()

    # ------------------------------------------------------------------

    def save(self, path: str):
        out = {
            "models": self._order,
            "results": self._results,
            "comparison": self._build_comparison_dict(),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[ComparisonReport] Saved to {path}")

    def _build_comparison_dict(self) -> dict:
        if len(self._order) < 2:
            return {}
        ref_label = self._order[0]
        ref = self._results[ref_label]
        comp = {}
        for lbl in self._order[1:]:
            res = self._results[lbl]
            entry = {}
            for key, _, _ in DISPLAY_METRICS:
                ref_val = ref.get(key)
                cur_val = res.get(key)
                if ref_val is not None and cur_val is not None:
                    delta = cur_val - ref_val
                    entry[key] = {
                        "base": ref_val,
                        "model": cur_val,
                        "delta": round(delta, 6),
                        "pct_change": round(delta / ref_val * 100, 2) if ref_val != 0 else None,
                    }
            comp[f"{ref_label}_vs_{lbl}"] = entry
        return comp
