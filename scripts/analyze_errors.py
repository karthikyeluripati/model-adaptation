"""
Error Analysis — compares two prediction files and surfaces failure patterns.

Usage:
    python scripts/analyze_errors.py \
        --base experiments/base_predictions.json \
        --model experiments/sft_predictions.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def analyse(base_preds: list[dict], model_preds: list[dict]):
    # Index by id
    base_map = {r["id"]: r for r in base_preds}
    model_map = {r["id"]: r for r in model_preds}
    ids = sorted(set(base_map) & set(model_map))

    regressions, improvements, both_wrong, both_right = [], [], [], []
    task_failures: dict[str, list] = defaultdict(list)

    def _match(pred: str, ref: str) -> bool:
        import re, string
        def norm(t):
            t = t.lower().strip()
            t = t.translate(str.maketrans("", "", string.punctuation))
            return re.sub(r"\s+", " ", t)
        return norm(pred) == norm(ref)

    for eid in ids:
        base = base_map[eid]
        model = model_map[eid]
        ref = base["reference"]
        base_ok = _match(base["prediction"], ref)
        model_ok = _match(model["prediction"], ref)
        task = base.get("task_type", "unknown")

        if base_ok and not model_ok:
            regressions.append(eid)
            task_failures[task].append(("regression", eid, base["prediction"], model["prediction"], ref))
        elif not base_ok and model_ok:
            improvements.append(eid)
        elif not base_ok and not model_ok:
            both_wrong.append(eid)
            task_failures[task].append(("both_wrong", eid, base["prediction"], model["prediction"], ref))
        else:
            both_right.append(eid)

    print(f"\n{'='*60}")
    print("  ERROR ANALYSIS REPORT")
    print(f"{'='*60}")
    print(f"  Total evaluated         : {len(ids)}")
    print(f"  Both correct            : {len(both_right)}")
    print(f"  Improved (base wrong)   : {len(improvements)}")
    print(f"  Regressed (model wrong) : {len(regressions)}")
    print(f"  Both wrong              : {len(both_wrong)}")
    print(f"{'='*60}")

    print("\n  Per-task failure summary:")
    for task, failures in sorted(task_failures.items()):
        rcount = sum(1 for f in failures if f[0] == "regression")
        bcount = sum(1 for f in failures if f[0] == "both_wrong")
        print(f"    {task:14s} | regressions={rcount} | both_wrong={bcount}")

    if regressions:
        print(f"\n  Sample regressions (first 5):")
        for eid in regressions[:5]:
            b, m = base_map[eid], model_map[eid]
            print(f"    [{eid}]")
            print(f"      Input     : {b['id']}")
            print(f"      Reference : {b['reference'][:80]}")
            print(f"      Base pred : {b['prediction'][:80]}")
            print(f"      Model pred: {m['prediction'][:80]}")

    if both_wrong:
        print(f"\n  Sample persistent failures (first 5):")
        for eid in both_wrong[:5]:
            b = base_map[eid]
            m = model_map[eid]
            print(f"    [{eid}]")
            print(f"      Reference : {b['reference'][:80]}")
            print(f"      Base pred : {b['prediction'][:80]}")
            print(f"      Model pred: {m['prediction'][:80]}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Path to base model predictions JSON")
    parser.add_argument("--model", required=True, help="Path to fine-tuned model predictions JSON")
    args = parser.parse_args()

    base_preds = load(args.base)
    model_preds = load(args.model)
    analyse(base_preds, model_preds)
