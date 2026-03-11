"""Run a single post-training stage locally or on Modal (for debugging).

Usage:
    uv run python scripts/run_single_stage.py --stage medical --method sgn
    uv run python scripts/run_single_stage.py --stage medical --method sgn --modal
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run a single SGN post-training stage")
    parser.add_argument("--stage", type=str, required=True, help="Stage name (e.g., medical)")
    parser.add_argument("--method", type=str, default="sgn", choices=["sgn", "vanilla", "lora", "ewc", "kl_penalty"])
    parser.add_argument("--config", type=str, default="configs/gemma2b_6stage.yaml")
    parser.add_argument("--modal", action="store_true", help="Run on Modal GPU instead of locally")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    from sgn.config import ExperimentConfig

    config = ExperimentConfig.from_yaml(args.config)
    config.training.method = args.method

    stage_idx = None
    for i, stage in enumerate(config.stages):
        if stage.name == args.stage:
            stage_idx = i
            break

    if stage_idx is None:
        available = [s.name for s in config.stages]
        raise ValueError(f"Stage '{args.stage}' not found. Available: {available}")

    print(f"Running stage '{args.stage}' (idx={stage_idx}) with method '{args.method}'")
    print(f"Config: {args.config}")

    if args.modal:
        from scripts.run_pipeline import run_single_stage

        config_text = Path(args.config).read_text()
        result = run_single_stage.remote(config_yaml=config_text, stage_idx=stage_idx)
        print(f"Result: {result}")
    else:
        print("Local execution — TODO: implement in Phase 4")


if __name__ == "__main__":
    main()
