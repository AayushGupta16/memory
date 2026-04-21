"""Experiment configuration for SGN pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class ModelConfig:
    name: str = "google/gemma-2-2b"
    dtype: str = "bfloat16"
    max_seq_len: int = 1024


@dataclass
class SAEConfig:
    release: str = "gemma-scope-2b-pt-res-canonical"
    sae_id: str = "layer_20/width_16k/canonical"
    device: str = "cuda"


@dataclass
class PlasticityConfig:
    """Thresholds for contrastive feature classification."""

    plastic_percentile: float = 90.0
    crystallized_percentile: float = 10.0
    lr_plastic: float = 1.0
    lr_crystallized: float = 0.05
    lr_shared: float = 0.3
    lr_base: float = 2e-5


@dataclass
class StageConfig:
    name: str = ""
    dataset: str = ""
    dataset_subset: str | None = None
    num_train_samples: int = 5000
    num_eval_samples: int = 500
    num_reference_samples: int = 2000
    epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4


@dataclass
class TrainingConfig:
    method: Literal["sgn", "vanilla", "lora", "ewc", "kl_penalty"] = "sgn"
    seed: int = 42
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    save_every_stage: bool = True
    output_dir: str = "outputs"

    # Per-method LRs (fair sweep at lr=2e-5, fixed eval, 2-stage 1K)
    vanilla_lr: float = 2e-5

    # LoRA: r32 lr=5e-5 (best learning-forgetting tradeoff)
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_lr: float = 5e-5

    # EWC: λ=1e7 (sweet spot: zero forgetting + 98% learning)
    ewc_lambda: float = 1e7
    ewc_lr: float = 2e-5

    # KL-specific
    kl_coeff: float = 0.1


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    sae: SAEConfig = field(default_factory=SAEConfig)
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    stages: list[StageConfig] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)

        stages = [StageConfig(**s) for s in raw.pop("stages", [])]
        model = ModelConfig(**raw.pop("model", {}))
        sae = SAEConfig(**raw.pop("sae", {}))
        plasticity = PlasticityConfig(**raw.pop("plasticity", {}))
        training = TrainingConfig(**raw.pop("training", {}))

        return cls(
            model=model,
            sae=sae,
            plasticity=plasticity,
            training=training,
            stages=stages,
        )

    def to_yaml(self, path: str | Path) -> None:
        from dataclasses import asdict

        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False, sort_keys=False)
