"""
Hyperparameter Search — random search over LoRA + training hyperparameters.

Runs N trials, each with a different config sampled from the search space.
Records results to experiments/hp_search.json.

Usage:
    python scripts/hyperparameter_search.py --config configs/config.yaml --trials 5
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

from configs.config_loader import load_config


def sample_config(base_config, search_space: dict, seed: int):
    """Return a mutated copy of base_config with sampled hyperparameters."""
    random.seed(seed)
    cfg = copy.deepcopy(base_config)

    if "learning_rate" in search_space:
        lo, hi = search_space["learning_rate"]
        # Log-uniform sample
        import math
        lr = math.exp(random.uniform(math.log(lo), math.log(hi)))
        cfg.sft.learning_rate = lr
        cfg.distillation.learning_rate = lr

    if "lora_r" in search_space:
        cfg.lora.r = random.choice(search_space["lora_r"])

    if "batch_size" in search_space:
        bs = random.choice(search_space["batch_size"])
        cfg.sft.batch_size = bs
        cfg.distillation.batch_size = bs

    return cfg


def run_trial(cfg, trial_id: int) -> dict:
    """Run one SFT training trial and return val loss."""
    import torch
    from training.sft import SFTTrainer

    # Redirect outputs so trials don't conflict
    cfg.sft.output_dir = f"models/hp_search/trial_{trial_id}"
    cfg.experiment.log_file = f"experiments/hp_search_trial_{trial_id}.json"

    trainer = SFTTrainer(cfg)
    summary = trainer.train()
    return {
        "trial_id": trial_id,
        "learning_rate": cfg.sft.learning_rate,
        "lora_r": cfg.lora.r,
        "batch_size": cfg.sft.batch_size,
        "best_val_loss": summary["best_val_loss"],
        "training_time_s": summary["training_time_s"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()

    base_cfg = load_config(args.config)

    if not base_cfg.hyperparameter_search.enabled:
        print("[HP Search] hyperparameter_search.enabled=false in config. "
              "Set it to true or pass --trials to override.")

    search_space = base_cfg.hyperparameter_search.search_space or {
        "learning_rate": [1e-5, 5e-4],
        "lora_r": [4, 8, 16],
        "batch_size": [2, 4],
    }

    results = []
    for trial in range(1, args.trials + 1):
        print(f"\n[HP Search] Trial {trial}/{args.trials}")
        trial_cfg = sample_config(base_cfg, search_space, seed=trial * 42)
        print(f"  lr={trial_cfg.sft.learning_rate:.2e} | r={trial_cfg.lora.r} | bs={trial_cfg.sft.batch_size}")
        try:
            result = run_trial(trial_cfg, trial)
            results.append(result)
            print(f"  => val_loss={result['best_val_loss']:.4f}")
        except Exception as e:
            print(f"  Trial {trial} failed: {e}")

    if results:
        best = min(results, key=lambda x: x["best_val_loss"])
        print(f"\n[HP Search] Best trial: {best}")

    out_path = Path("experiments/hp_search.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"trials": results}, f, indent=2)
    print(f"[HP Search] Results saved to {out_path}")


if __name__ == "__main__":
    main()
