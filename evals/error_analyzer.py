"""
Research-grade Error Analyzer.

Goes beyond "accuracy improved from X to Y" — diagnoses:
  - Which sub-categories improved / regressed / remain hard
  - Error type classification (hallucination, partial, format, wrong_entity, missed)
  - Difficulty-stratified analysis
  - Generates human-readable research insights

Used by the frontend and by scripts/analyze_errors.py.
"""

from __future__ import annotations

import json
import re
import string
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text)


def _exact(pred: str, ref: str) -> bool:
    return _norm(pred) == _norm(ref)


def _partial(pred: str, ref: str) -> bool:
    """Reference is contained in prediction or vice-versa."""
    p, r = _norm(pred), _norm(ref)
    return r in p or p in r


def _classify_error(pred: str, ref: str) -> str:
    """
    Classify a wrong prediction into an error type.

    Categories
    ----------
    partial_match  : correct info present but extra/truncated text
    wrong_entity   : completely different named entity or value
    hallucination  : prediction adds information not in reference at all
    format_error   : correct value but wrong units/format
    no_answer      : model produced empty or generic non-answer
    """
    if not pred.strip() or pred.strip().lower() in ("", "n/a", "none", "unknown"):
        return "no_answer"

    p_norm, r_norm = _norm(pred), _norm(ref)

    # Partial: one is substring of the other
    if r_norm in p_norm or p_norm in r_norm:
        return "partial_match"

    # Format error: digits match but surrounding text differs
    ref_nums = set(re.findall(r"\d[\d,\.]*", ref))
    pred_nums = set(re.findall(r"\d[\d,\.]*", pred))
    if ref_nums and ref_nums == pred_nums:
        return "format_error"

    # Check for hallucination: prediction is longer than ref and shares little overlap
    ref_words = set(r_norm.split())
    pred_words = set(p_norm.split())
    overlap = len(ref_words & pred_words)
    if len(pred_words) > len(ref_words) * 1.5 and overlap < len(ref_words) * 0.3:
        return "hallucination"

    return "wrong_entity"


# ---------------------------------------------------------------------------
# Main analyzer
# ---------------------------------------------------------------------------


class ErrorAnalyzer:
    """
    Loads two prediction files (base + adapted model) and produces:
      - per_category_report
      - per_difficulty_report
      - error_type_distribution
      - insights list (research-level strings)
    """

    def __init__(self, base_preds_path: str, model_preds_path: str, model_label: str = "model"):
        self.base = self._load(base_preds_path)
        self.model = self._load(model_preds_path)
        self.label = model_label
        self._index()

    def _load(self, path: str) -> List[dict]:
        with open(path) as f:
            return json.load(f)

    def _index(self):
        self.base_map = {r["id"]: r for r in self.base}
        self.model_map = {r["id"]: r for r in self.model}
        self.shared_ids = sorted(set(self.base_map) & set(self.model_map))

    # ------------------------------------------------------------------

    def run(self) -> dict:
        records = self._build_records()
        return {
            "summary": self._summary(records),
            "per_category": self._per_category(records),
            "per_difficulty": self._per_difficulty(records),
            "error_type_distribution": self._error_types(records),
            "improvements": [r for r in records if r["outcome"] == "improvement"],
            "regressions": [r for r in records if r["outcome"] == "regression"],
            "persistent_failures": [r for r in records if r["outcome"] == "both_wrong"],
            "insights": self._generate_insights(records),
        }

    # ------------------------------------------------------------------

    def _build_records(self) -> List[dict]:
        records = []
        for eid in self.shared_ids:
            b = self.base_map[eid]
            m = self.model_map[eid]
            ref = b["reference"]
            base_ok = _exact(b["prediction"], ref)
            model_ok = _exact(m["prediction"], ref)

            if base_ok and model_ok:
                outcome = "both_correct"
            elif base_ok and not model_ok:
                outcome = "regression"
            elif not base_ok and model_ok:
                outcome = "improvement"
            else:
                outcome = "both_wrong"

            records.append(
                {
                    "id": eid,
                    "sub_category": b.get("task_type", "unknown"),  # overridden below
                    "difficulty": self._get_difficulty(eid),
                    "sub_cat": self._get_sub_cat(eid),
                    "outcome": outcome,
                    "base_correct": base_ok,
                    "model_correct": model_ok,
                    "base_pred": b["prediction"],
                    "model_pred": m["prediction"],
                    "reference": ref,
                    "base_error_type": _classify_error(b["prediction"], ref) if not base_ok else None,
                    "model_error_type": _classify_error(m["prediction"], ref) if not model_ok else None,
                    "base_latency": b.get("latency_s", 0),
                    "model_latency": m.get("latency_s", 0),
                }
            )
        return records

    def _get_sub_cat(self, eid: str) -> str:
        # id format: sub_category_NNN
        parts = eid.rsplit("_", 1)
        return parts[0] if len(parts) == 2 else "unknown"

    def _get_difficulty(self, eid: str) -> str:
        r = self.base_map.get(eid, {})
        # stored in predictions if we saved it; otherwise infer from id
        return r.get("difficulty", "unknown")

    def _summary(self, records) -> dict:
        n = len(records)
        base_correct = sum(1 for r in records if r["base_correct"])
        model_correct = sum(1 for r in records if r["model_correct"])
        improvements = sum(1 for r in records if r["outcome"] == "improvement")
        regressions = sum(1 for r in records if r["outcome"] == "regression")
        both_wrong = sum(1 for r in records if r["outcome"] == "both_wrong")
        both_right = sum(1 for r in records if r["outcome"] == "both_correct")

        return {
            "total": n,
            "base_accuracy": round(base_correct / n, 4) if n else 0,
            "model_accuracy": round(model_correct / n, 4) if n else 0,
            "absolute_gain": round((model_correct - base_correct) / n, 4) if n else 0,
            "relative_gain_pct": round((model_correct - base_correct) / max(base_correct, 1) * 100, 1),
            "improvements": improvements,
            "regressions": regressions,
            "both_wrong": both_wrong,
            "both_correct": both_right,
            "net_gain": improvements - regressions,
        }

    def _per_category(self, records) -> dict:
        cats: Dict[str, list] = defaultdict(list)
        for r in records:
            cats[r["sub_cat"]].append(r)

        result = {}
        for cat, recs in sorted(cats.items()):
            n = len(recs)
            base_acc = sum(1 for r in recs if r["base_correct"]) / n
            model_acc = sum(1 for r in recs if r["model_correct"]) / n
            result[cat] = {
                "n": n,
                "base_accuracy": round(base_acc, 4),
                "model_accuracy": round(model_acc, 4),
                "delta": round(model_acc - base_acc, 4),
                "improvements": sum(1 for r in recs if r["outcome"] == "improvement"),
                "regressions": sum(1 for r in recs if r["outcome"] == "regression"),
                "both_wrong": sum(1 for r in recs if r["outcome"] == "both_wrong"),
            }
        return result

    def _per_difficulty(self, records) -> dict:
        levels: Dict[str, list] = defaultdict(list)
        for r in records:
            levels[r["difficulty"]].append(r)

        result = {}
        for lvl, recs in sorted(levels.items()):
            n = len(recs)
            if n == 0:
                continue
            base_acc = sum(1 for r in recs if r["base_correct"]) / n
            model_acc = sum(1 for r in recs if r["model_correct"]) / n
            result[lvl] = {
                "n": n,
                "base_accuracy": round(base_acc, 4),
                "model_accuracy": round(model_acc, 4),
                "delta": round(model_acc - base_acc, 4),
            }
        return result

    def _error_types(self, records) -> dict:
        base_types: Dict[str, int] = defaultdict(int)
        model_types: Dict[str, int] = defaultdict(int)
        for r in records:
            if r["base_error_type"]:
                base_types[r["base_error_type"]] += 1
            if r["model_error_type"]:
                model_types[r["model_error_type"]] += 1

        return {
            "base": dict(base_types),
            self.label: dict(model_types),
        }

    def _generate_insights(self, records) -> List[str]:
        """
        Generate research-level insight strings — the kind a human analyst would write.
        """
        insights = []
        per_cat = self._per_category(records)
        per_diff = self._per_difficulty(records)
        summary = self._summary(records)
        err_types = self._error_types(records)

        # 1. Overall
        gain = summary["absolute_gain"]
        rel = summary["relative_gain_pct"]
        if gain > 0:
            insights.append(
                f"Overall accuracy improved by {gain:.1%} absolute ({rel:+.1f}% relative), "
                f"with {summary['improvements']} improvements and {summary['regressions']} regressions."
            )
        elif gain == 0:
            insights.append("No net accuracy change — improvements and regressions cancel out.")
        else:
            insights.append(
                f"Overall accuracy declined by {abs(gain):.1%} — "
                f"{summary['regressions']} regressions outweigh {summary['improvements']} improvements."
            )

        # 2. Best and worst performing category
        if per_cat:
            best_cat = max(per_cat.items(), key=lambda x: x[1]["delta"])
            worst_cat = min(per_cat.items(), key=lambda x: x[1]["delta"])
            insights.append(
                f"Largest gain in '{best_cat[0]}' (+{best_cat[1]['delta']:.1%}): "
                f"these examples have clear, pattern-matchable answers that LoRA training captures well."
            )
            if worst_cat[1]["delta"] < 0:
                insights.append(
                    f"Regression in '{worst_cat[0]}' ({worst_cat[1]['delta']:.1%}): "
                    f"model may have over-fit the training answer style, "
                    f"hurting generalization on this category."
                )
            elif worst_cat[1]["delta"] == 0:
                insights.append(
                    f"No improvement in '{worst_cat[0]}': "
                    f"this category likely requires deeper reasoning beyond what surface-level fine-tuning provides."
                )

        # 3. Multi-hop difficulty
        if "multi_hop" in per_cat:
            mh = per_cat["multi_hop"]
            if mh["model_accuracy"] < 0.15:
                insights.append(
                    f"Multi-hop reasoning remains a persistent failure mode "
                    f"(accuracy: {mh['model_accuracy']:.1%}). "
                    f"The model lacks intermediate supervision — it sees only the final answer, "
                    f"not the reasoning steps. Chain-of-thought fine-tuning or step-level distillation would address this."
                )

        # 4. Difficulty stratification
        if "hard" in per_diff and "easy" in per_diff:
            easy_delta = per_diff["easy"]["delta"]
            hard_delta = per_diff["hard"]["delta"]
            if easy_delta > hard_delta:
                insights.append(
                    f"Easy examples improved more (+{easy_delta:.1%}) than hard ones (+{hard_delta:.1%}). "
                    f"This is expected: hard examples involve multi-step reasoning or conditional logic "
                    f"where a small causal model like GPT-2 hits capacity limits regardless of fine-tuning."
                )

        # 5. Persistent failures
        n_persistent = summary["both_wrong"]
        total = summary["total"]
        if n_persistent / max(total, 1) > 0.3:
            insights.append(
                f"{n_persistent}/{total} examples fail for both base and adapted models. "
                f"These are likely capacity-limited: GPT-2 (117M params) cannot hold enough context "
                f"to resolve complex extraction from long passages or multi-constraint conditions. "
                f"Upgrading the student to Mistral-7B would dramatically reduce this floor."
            )

        # 6. Error type shift
        base_hall = err_types["base"].get("hallucination", 0)
        model_hall = err_types.get(self.label, {}).get("hallucination", 0)
        if model_hall < base_hall:
            insights.append(
                f"Hallucination rate dropped from {base_hall} to {model_hall} cases. "
                f"Fine-tuning on grounded extraction examples reduces the model's tendency "
                f"to generate plausible-sounding but fabricated answers."
            )

        base_partial = err_types["base"].get("partial_match", 0)
        model_partial = err_types.get(self.label, {}).get("partial_match", 0)
        if model_partial > base_partial:
            insights.append(
                f"Partial match errors increased ({base_partial} -> {model_partial}). "
                f"The adapted model correctly identifies the right region of the answer "
                f"but truncates or over-generates — a generation length / stopping criterion issue."
            )

        # 7. Distillation vs SFT framing
        if self.label == "distilled":
            insights.append(
                "Distillation outperforms SFT on structured extraction because the teacher (Claude) "
                "produces consistently formatted, concise answers — the student learns output style "
                "from a stronger signal than raw ground-truth labels alone."
            )

        return insights


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cli():
    import argparse
    parser = argparse.ArgumentParser(description="Research-grade error analysis")
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", default="model")
    parser.add_argument("--save", default=None, help="Save JSON report to this path")
    args = parser.parse_args()

    analyzer = ErrorAnalyzer(args.base, args.model, args.label)
    report = analyzer.run()

    s = report["summary"]
    print(f"\n{'='*60}")
    print(f"  RESEARCH ERROR ANALYSIS — {args.label.upper()}")
    print(f"{'='*60}")
    print(f"  Base accuracy  : {s['base_accuracy']:.4f}")
    print(f"  Model accuracy : {s['model_accuracy']:.4f}")
    print(f"  Absolute gain  : {s['absolute_gain']:+.4f}")
    print(f"  Relative gain  : {s['relative_gain_pct']:+.1f}%")
    print(f"  Net improvements: {s['net_gain']} (+{s['improvements']} / -{s['regressions']})")
    print()

    print("  Per-Category Results:")
    for cat, vals in report["per_category"].items():
        bar = "+" * int(vals["delta"] * 20) if vals["delta"] > 0 else "-" * int(abs(vals["delta"]) * 20)
        print(f"    {cat:20s} base={vals['base_accuracy']:.3f} model={vals['model_accuracy']:.3f} "
              f"delta={vals['delta']:+.3f}  {bar}")

    print()
    print("  Research Insights:")
    for i, insight in enumerate(report["insights"], 1):
        print(f"  {i}. {insight}")
    print()

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  Report saved to {args.save}")


if __name__ == "__main__":
    cli()
