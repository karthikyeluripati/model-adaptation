"""
Config loader — reads config.yaml and exposes typed dataclasses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


# ---------------------------------------------------------------------------
# Nested config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    raw_path: str = "data/raw/dataset.json"
    train_path: str = "data/processed/train.json"
    val_path: str = "data/processed/val.json"
    distilled_path: str = "data/distilled/distilled_dataset.json"


@dataclass
class ModelConfig:
    name: str = "gpt2"
    max_new_tokens: int = 128
    temperature: float = 0.0
    device: str = "cpu"


@dataclass
class TeacherConfig:
    provider: str = "anthropic"
    model_id: str = "claude-haiku-4-5-20251001"
    max_tokens: int = 256
    temperature: float = 0.2


@dataclass
class LoRAConfig:
    r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: List[str] = field(default_factory=lambda: ["c_attn"])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    output_dir: str = "models/sft"
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_steps: int = 50
    max_length: int = 256
    save_steps: int = 100
    logging_steps: int = 20
    weight_decay: float = 0.01
    fp16: bool = False
    # distillation-only fields
    temperature: float = 4.0
    alpha: float = 0.7


@dataclass
class EvalConfig:
    batch_size: int = 8
    max_new_tokens: int = 128
    metrics: List[str] = field(
        default_factory=lambda: [
            "exact_match",
            "rouge",
            "semantic_similarity",
            "latency",
        ]
    )


@dataclass
class ExperimentConfig:
    results_dir: str = "experiments"
    log_file: str = "experiments/results.json"


@dataclass
class HyperparamSearchConfig:
    enabled: bool = False
    trials: int = 10
    search_space: dict = field(default_factory=dict)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    sft: TrainingConfig = field(default_factory=TrainingConfig)
    distillation: TrainingConfig = field(default_factory=lambda: TrainingConfig(output_dir="models/distilled"))
    eval: EvalConfig = field(default_factory=EvalConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    hyperparameter_search: HyperparamSearchConfig = field(default_factory=HyperparamSearchConfig)

    # Convenience: project root so relative paths resolve correctly
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent)

    def resolve(self, relative_path: str) -> Path:
        """Resolve a config path relative to the project root."""
        return self.project_root / relative_path


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def _merge(dataclass_instance, raw: dict):
    """Shallow-merge raw dict keys into an existing dataclass instance."""
    for key, value in raw.items():
        if hasattr(dataclass_instance, key):
            setattr(dataclass_instance, key, value)
    return dataclass_instance


def load_config(config_path: Optional[str] = None) -> Config:
    """Load config from a YAML file. Falls back to defaults if file not found."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    else:
        config_path = Path(config_path)

    cfg = Config()

    if not config_path.exists():
        print(f"[Config] {config_path} not found — using defaults.")
        return cfg

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f) or {}

    # Override from environment variables (e.g. ANTHROPIC_API_KEY handled by SDK)
    if "data" in raw:
        _merge(cfg.data, raw["data"])
    if "model" in raw:
        _merge(cfg.model, raw["model"])
    if "teacher" in raw:
        _merge(cfg.teacher, raw["teacher"])
    if "lora" in raw:
        _merge(cfg.lora, raw["lora"])
    if "sft" in raw:
        _merge(cfg.sft, raw["sft"])
        cfg.sft.output_dir = raw["sft"].get("output_dir", cfg.sft.output_dir)
    if "distillation" in raw:
        _merge(cfg.distillation, raw["distillation"])
        cfg.distillation.output_dir = raw["distillation"].get("output_dir", cfg.distillation.output_dir)
    if "eval" in raw:
        _merge(cfg.eval, raw["eval"])
    if "experiment" in raw:
        _merge(cfg.experiment, raw["experiment"])
    if "hyperparameter_search" in raw:
        _merge(cfg.hyperparameter_search, raw["hyperparameter_search"])

    return cfg
