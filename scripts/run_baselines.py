"""Run baseline methods through the same pipeline for comparison.

Runs: vanilla FT, LoRA, EWC, KL penalty — all through the same
6-stage pipeline to produce comparable retention matrices.

Usage:
    uv run modal run scripts/run_baselines.py
    uv run modal run scripts/run_baselines.py --methods vanilla,lora
"""

from __future__ import annotations

import modal

app = modal.App("sgn-baselines")

from scripts.run_pipeline import sgn_image, VOLUME_CONFIG


@app.function(
    image=sgn_image,
    gpu="A100",
    timeout=3600 * 8,
    volumes=VOLUME_CONFIG,
)
def run_baseline(config_yaml: str, method: str, seed: int = 42) -> dict:
    """Run a full pipeline with a specific baseline method."""
    import yaml

    config = yaml.safe_load(config_yaml)
    config["training"]["method"] = method
    config["training"]["seed"] = seed

    # TODO: implement baseline pipeline execution
    return {
        "method": method,
        "seed": seed,
        "status": "skeleton — not yet implemented",
    }


@app.local_entrypoint()
def main(
    config_path: str = "configs/gemma2b_6stage.yaml",
    methods: str = "vanilla,lora,ewc,kl_penalty",
    seeds: str = "42,123,456",
):
    from pathlib import Path

    config_text = Path(config_path).read_text()
    method_list = methods.split(",")
    seed_list = [int(s) for s in seeds.split(",")]

    print(f"Running baselines: {method_list}")
    print(f"Seeds: {seed_list}")

    all_results = []
    for method in method_list:
        for seed in seed_list:
            print(f"  Launching {method} (seed={seed})...")
            result = run_baseline.remote(
                config_yaml=config_text,
                method=method,
                seed=seed,
            )
            all_results.append(result)

    print(f"All baselines complete. {len(all_results)} runs finished.")
