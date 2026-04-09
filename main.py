"""
Model Adaptation System — CLI entry point.

Usage
-----
# Evaluate base model (no training)
python main.py --mode eval --config configs/config.yaml

# Supervised fine-tuning + eval
python main.py --mode train --method sft --config configs/config.yaml

# Distillation: generate teacher data then train student
python main.py --mode train --method distill --config configs/config.yaml

# Distillation: skip teacher call (use existing data/distilled/)
python main.py --mode train --method distill --skip-teacher

# Full pipeline: base eval + SFT + distill + compare
python main.py --mode full --config configs/config.yaml

# Compare previously saved model against base
python main.py --mode compare --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so local imports resolve when run from
# any working directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env before anything else so ANTHROPIC_API_KEY is available
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass  # python-dotenv not installed; rely on shell env

from configs.config_loader import load_config
from models.base_model import BaseModel
from evals.evaluator import Evaluator
from evals.comparison import ComparisonReport
from experiments.tracker import ExperimentTracker


# ---------------------------------------------------------------------------
# Mode handlers
# ---------------------------------------------------------------------------


def run_base_eval(cfg, tracker: ExperimentTracker) -> dict:
    """Evaluate the unmodified base model."""
    print("\n[Main] === BASE MODEL EVALUATION ===")
    model = BaseModel(cfg.model)
    evaluator = Evaluator(model, cfg)
    metrics = evaluator.run(model_label="base")
    tracker.log_run(mode="base_eval", model_label="base", metrics=metrics)
    return metrics


def run_sft(cfg, tracker: ExperimentTracker) -> tuple[dict, dict]:
    """Fine-tune with LoRA + evaluate."""
    from training.sft import SFTTrainer

    print("\n[Main] === SUPERVISED FINE-TUNING (LoRA) ===")
    trainer = SFTTrainer(cfg)
    summary = trainer.train()
    tracker.log_run(mode="sft", model_label="sft", training_summary=summary)

    print("\n[Main] === SFT MODEL EVALUATION ===")
    sft_model = BaseModel(cfg.model, checkpoint_path=summary["output_dir"])
    evaluator = Evaluator(sft_model, cfg)
    metrics = evaluator.run(model_label="sft")
    tracker.log_run(mode="eval", model_label="sft", metrics=metrics, training_summary=summary)
    return summary, metrics


def run_distillation(cfg, tracker: ExperimentTracker, api_key=None, skip_teacher=False, force_regen=False, local_teacher=False) -> tuple[dict, dict]:
    """Run teacher data generation + student training + evaluate."""
    from training.distillation import DistillationTrainer

    teacher_label = "GPT-2 Medium (local)" if local_teacher else cfg.teacher.model_id
    print(f"\n[Main] === KNOWLEDGE DISTILLATION (teacher: {teacher_label}) ===")
    trainer = DistillationTrainer(cfg)

    if not skip_teacher:
        distilled = trainer.generate_teacher_data(
            api_key=api_key,
            force_regen=force_regen,
            use_local_teacher=local_teacher,
        )
    else:
        distilled = None  # DistillationTrainer.train() loads from disk

    summary = trainer.train(distilled_examples=distilled)
    tracker.log_run(mode="distillation", model_label="distilled", training_summary=summary)

    print("\n[Main] === DISTILLED MODEL EVALUATION ===")
    dist_model = BaseModel(cfg.model, checkpoint_path=summary["output_dir"])
    evaluator = Evaluator(dist_model, cfg)
    metrics = evaluator.run(model_label="distilled")
    tracker.log_run(mode="eval", model_label="distilled", metrics=metrics, training_summary=summary)
    return summary, metrics


def run_compare(cfg, tracker: ExperimentTracker, results: dict):
    """Print + save before-vs-after comparison report."""
    print("\n[Main] === COMPARISON REPORT ===")
    report = ComparisonReport()
    for label, metrics in results.items():
        if metrics:
            report.add(label, metrics)

    report.print_table()
    out_path = cfg.resolve(cfg.experiment.results_dir) / "comparison.json"
    report.save(str(out_path))
    tracker.print_history()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description="Model Adaptation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["eval", "train", "full", "compare"],
        default="full",
        help="Execution mode (default: full)",
    )
    parser.add_argument(
        "--method",
        choices=["sft", "distill", "both"],
        default="both",
        help="Training method when mode=train (default: both)",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to config YAML (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Anthropic API key (overrides ANTHROPIC_API_KEY env var)",
    )
    parser.add_argument(
        "--skip-teacher",
        action="store_true",
        help="Skip teacher generation; use existing data/distilled/ data",
    )
    parser.add_argument(
        "--force-regen",
        action="store_true",
        help="Force regenerate teacher data even if distilled file already exists",
    )
    parser.add_argument(
        "--local-teacher",
        action="store_true",
        help="Use GPT-2 Medium (local) as teacher instead of Claude API (no credits needed)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a model checkpoint to evaluate (used with --mode eval)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    tracker = ExperimentTracker(cfg)

    collected: dict[str, dict] = {}

    # ---------------------------------------------------------------
    if args.mode == "eval":
        if args.checkpoint:
            print(f"[Main] Evaluating checkpoint: {args.checkpoint}")
            model = BaseModel(cfg.model, checkpoint_path=args.checkpoint)
            evaluator = Evaluator(model, cfg)
            label = Path(args.checkpoint).name
            metrics = evaluator.run(model_label=label)
            tracker.log_run(mode="eval", model_label=label, metrics=metrics)
        else:
            metrics = run_base_eval(cfg, tracker)
            collected["base"] = metrics

    # ---------------------------------------------------------------
    elif args.mode == "train":
        if args.method in ("sft", "both"):
            _, sft_metrics = run_sft(cfg, tracker)
            collected["sft"] = sft_metrics

        if args.method in ("distill", "both"):
            _, dist_metrics = run_distillation(
                cfg, tracker,
                api_key=args.api_key,
                skip_teacher=args.skip_teacher,
                force_regen=args.force_regen,
                local_teacher=args.local_teacher,
            )
            collected["distilled"] = dist_metrics

    # ---------------------------------------------------------------
    elif args.mode == "full":
        # 1. Base eval
        base_metrics = run_base_eval(cfg, tracker)
        collected["base"] = base_metrics

        # 2. SFT
        _, sft_metrics = run_sft(cfg, tracker)
        collected["sft"] = sft_metrics

        # 3. Distillation (only if API key available)
        import os
        if args.api_key or os.environ.get("ANTHROPIC_API_KEY"):
            _, dist_metrics = run_distillation(
                cfg, tracker,
                api_key=args.api_key,
                skip_teacher=args.skip_teacher,
                force_regen=args.force_regen,
                local_teacher=args.local_teacher,
            )
            collected["distilled"] = dist_metrics
        else:
            print(
                "\n[Main] Skipping distillation: ANTHROPIC_API_KEY not set. "
                "Set the env var or pass --api-key to enable distillation."
            )

        # 4. Comparison
        run_compare(cfg, tracker, collected)

    # ---------------------------------------------------------------
    elif args.mode == "compare":
        # Load previously saved results from experiments dir
        exp_dir = cfg.resolve(cfg.experiment.results_dir)
        for label in ["base", "sft", "distilled"]:
            pred_file = exp_dir / f"{label}_predictions.json"
            if not pred_file.exists():
                continue
            # Re-run eval from saved predictions (no model loading needed)
            import json
            from evals.metrics import compute_all_metrics
            with open(pred_file) as f:
                preds = json.load(f)
            predictions = [p["prediction"] for p in preds]
            references = [p["reference"] for p in preds]
            latencies = [p["latency_s"] for p in preds]
            m = compute_all_metrics(predictions, references, latencies)
            m["model_label"] = label
            collected[label] = m

        if not collected:
            print("[Main] No prediction files found in experiments/. Run --mode full first.")
            return

        run_compare(cfg, tracker, collected)

    print("\n[Main] Done.")


if __name__ == "__main__":
    main()
