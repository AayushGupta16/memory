"""Full SGN pipeline orchestration on Modal.

Runs the complete multi-stage post-training pipeline:
  For each stage:
    1. Load domain data
    2. Contrastive SAE feature classification
    3. Build LR mask
    4. Fine-tune with masked LRs
    5. Evaluate on all prior domains
    6. Update persistent plasticity map
"""

from __future__ import annotations

import modal

app = modal.App("sgn-pipeline")

sgn_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.45",
        "accelerate>=0.34",
        "datasets>=3.0",
        "peft>=0.13",
        "sae-lens>=4.0",
        "safetensors>=0.4",
        "pyyaml>=6.0",
        "numpy>=1.26",
        "scipy>=1.12",
        "scikit-learn>=1.4",
        "tqdm>=4.66",
        "wandb>=0.16",
    )
)

model_volume = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("sgn-outputs", create_if_missing=True)

VOLUME_CONFIG = {
    "/cache/models": model_volume,
    "/outputs": output_volume,
}


@app.function(
    image=sgn_image,
    gpu="A100",
    timeout=3600 * 4,
    volumes=VOLUME_CONFIG,
)
def run_single_stage(
    config_yaml: str,
    stage_idx: int,
    plasticity_map_json: str | None = None,
    model_path: str | None = None,
) -> dict:
    """Run one post-training stage on a GPU.

    Args:
        config_yaml: Serialized experiment config
        stage_idx: Which stage to run (0-indexed)
        plasticity_map_json: Serialized plasticity map from prior stages
        model_path: Path to model checkpoint from prior stage (or None for base)

    Returns:
        Dict with updated plasticity map, eval results, and model checkpoint path.
    """
    import json
    import os

    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/cache/models"
    os.environ["TRANSFORMERS_CACHE"] = "/cache/models"

    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain
    from sgn.sae_analysis import classify_features, collect_sae_activations

    raw_config = yaml.safe_load(config_yaml)
    config = ExperimentConfig.from_yaml_dict(raw_config) if hasattr(ExperimentConfig, 'from_yaml_dict') else None
    stage_config = StageConfig(**raw_config["stages"][stage_idx])

    # TODO: Phase 1 — implement full stage execution
    # This is a skeleton that will be filled in as we build each component
    return {
        "stage_idx": stage_idx,
        "stage_name": stage_config.name,
        "status": "skeleton — not yet implemented",
    }


@app.function(
    image=sgn_image,
    gpu="A100",
    timeout=3600 * 8,
    volumes=VOLUME_CONFIG,
)
def run_full_pipeline(config_yaml: str) -> dict:
    """Run the complete multi-stage pipeline sequentially."""
    import yaml

    config = yaml.safe_load(config_yaml)
    stages = config.get("stages", [])
    results = []

    plasticity_map_json = None
    model_path = None

    for stage_idx in range(len(stages)):
        result = run_single_stage.remote(
            config_yaml=config_yaml,
            stage_idx=stage_idx,
            plasticity_map_json=plasticity_map_json,
            model_path=model_path,
        )
        results.append(result)

        plasticity_map_json = result.get("plasticity_map_json")
        model_path = result.get("model_path")

    return {"results": results}


@app.local_entrypoint()
def main(config_path: str = "configs/gemma2b_6stage.yaml"):
    """Local entrypoint: reads config and launches pipeline on Modal."""
    from pathlib import Path

    config_text = Path(config_path).read_text()
    print(f"Launching SGN pipeline with config: {config_path}")
    result = run_full_pipeline.remote(config_yaml=config_text)
    print(f"Pipeline complete. Results: {result}")
