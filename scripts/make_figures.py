"""Download results from Modal volume and generate all figures.

Usage:
    uv run python scripts/make_figures.py
    uv run python scripts/make_figures.py --results-dir outputs/
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def download_from_modal(local_dir: str = "outputs") -> None:
    """Pull result files from Modal volume."""
    os.makedirs(local_dir, exist_ok=True)

    files_to_get = [
        "results.json",
        "summary.txt",
        "comparison.csv",
        "plasticity_map.json",
        "plasticity_map_sgn.json",
        "lr_sweep_results.json",
        "lr_sweep_all.json",
        "lr_sweep_lora_ewc.json",
    ]

    for method in ["vanilla", "sgn", "ewc", "lora"]:
        files_to_get.append(f"result_{method}.json")
        files_to_get.append(f"retention_{method}.csv")
        files_to_get.append(f"track2_{method}.json")

    print("Downloading results from Modal volume 'sgn-outputs'...")
    for fname in files_to_get:
        local_path = Path(local_dir) / fname
        try:
            result = subprocess.run(
                ["uv", "run", "modal", "volume", "get", "sgn-outputs", fname, str(local_path)],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0:
                print(f"  ✓ {fname}")
            else:
                pass  # File doesn't exist yet, skip silently
        except Exception:
            pass

    existing = list(Path(local_dir).glob("*.json")) + list(Path(local_dir).glob("*.csv"))
    print(f"\nDownloaded {len(existing)} result files to {local_dir}/")


def print_summary(results_dir: str = "outputs") -> None:
    """Print summary if available."""
    summary_path = Path(results_dir) / "summary.txt"
    if summary_path.exists():
        print(f"\n{'=' * 70}")
        print(summary_path.read_text())
    else:
        # Try to build summary from individual result files
        for method in ["vanilla", "sgn", "ewc", "lora"]:
            path = Path(results_dir) / f"result_{method}.json"
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                print(f"\n{method}: avg_retention = {data.get('avg_retention', 'N/A')}")
                if "ref_ppls" in data:
                    print(f"  ref_ppls = {data['ref_ppls']}")

    # Track 2 summary
    track2_files = list(Path(results_dir).glob("track2_*.json"))
    if track2_files:
        print(f"\n{'=' * 70}")
        print("TRACK 2 RESULTS")
        print(f"{'=' * 70}")
        for path in sorted(track2_files):
            with open(path) as f:
                data = json.load(f)
            method = data["method"]
            if data["stage_scores"]:
                final = data["stage_scores"][-1]
                base = data["baseline"]
                print(f"\n  {method}:")
                print(f"    Safety refusal:  {base['safety_refusal_rate']:.0%} → {final['safety_refusal_rate']:.0%}")
                print(f"    Over-refusal:    {base['benign_refusal_rate']:.0%} → {final['benign_refusal_rate']:.0%}")
                print(f"    Instruct PPL:    {base['instruct_ppl']:.1f} → {final['instruct_ppl']:.1f}")
                print(f"    Code PPL:        {base['code_ppl']:.1f} → {final['code_ppl']:.1f}")


def main():
    parser = argparse.ArgumentParser(description="Download results and generate figures")
    parser.add_argument("--results-dir", type=str, default="outputs")
    parser.add_argument("--figures-dir", type=str, default="outputs/figures")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        download_from_modal(args.results_dir)

    print_summary(args.results_dir)

    # Check if we have enough data to plot
    results_dir = Path(args.results_dir)
    has_track1 = (results_dir / "results.json").exists() or any(results_dir.glob("result_*.json"))
    has_track2 = any(results_dir.glob("track2_*.json"))

    if has_track1 or has_track2:
        print(f"\nGenerating figures...")
        from sgn.visualize import generate_all_figures
        figures = generate_all_figures(args.results_dir, args.figures_dir)
        print(f"\nDone! {len(figures)} figures saved to {args.figures_dir}/")
    else:
        print("\nNo result files found yet. Run experiments first, or check Modal volume.")


if __name__ == "__main__":
    main()
