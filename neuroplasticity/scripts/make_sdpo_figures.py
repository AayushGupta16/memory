"""Generate SDPO-style publication figures from experiment results.

Usage:
    cd "/Users/aayush/coding/Neuroplasticity " && python scripts/make_sdpo_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sgn.visualize import (
    plot_continual_learning, plot_continual_learning_dual,
    plot_domain_retention_panels, plot_avg_retention_comparison,
    plot_combined_retention,
)

RESULTS_DIR = Path("outputs/definitive")
FIGURES_DIR = Path("outputs/figures")


def load_t1(prefix: str, methods: list[str], results_dir: Path | None = None) -> dict:
    """Load Track 1 results for a model prefix ('' for 2B, 'g3_4b_' for 4B)."""
    rdir = results_dir or RESULTS_DIR
    data = {}
    for method in methods:
        path = rdir / f"{prefix}t1_{method}.json"
        if not path.exists():
            path = rdir / f"g3_4b_t1_{method}.json"
        if path.exists():
            with open(path) as f:
                data[method] = json.load(f)
    return data


def extract_trajectories(data: dict) -> tuple[dict, dict, list[str], float | None, float | None]:
    """Extract ref PPLs, avg domain PPLs, stage names, and baselines."""
    ref_trajs = {}
    dom_trajs = {}
    stage_names = None
    ref_bl = None
    dom_bl = None

    for method, result in data.items():
        ref_trajs[method] = result["ref_ppls"]

        stages = result["stage_results"]
        if stage_names is None:
            stage_names = [s["domain"] for s in stages]

        avgs = []
        for s in stages:
            ppls = list(s["ppls"].values())
            avgs.append(sum(ppls) / len(ppls) if ppls else 0)
        dom_trajs[method] = avgs

        if ref_bl is None:
            ref_bl = result.get("ref_baseline_ppl")
            baseline_ppls = result.get("baseline_ppls", {})
            if baseline_ppls:
                dom_bl = sum(baseline_ppls.values()) / len(baseline_ppls)

    return ref_trajs, dom_trajs, stage_names or [], ref_bl, dom_bl


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (FIGURES_DIR / "gemma2_2b").mkdir(exist_ok=True)
    (FIGURES_DIR / "gemma3_4b").mkdir(exist_ok=True)
    (FIGURES_DIR / "scaling").mkdir(exist_ok=True)

    # ── Gemma 2 2B ──────────────────────────────────────────────────
    data_2b = load_t1("", ["vanilla", "sgn", "ewc", "lora"])
    if data_2b:
        ref_2b, dom_2b, stages_2b, ref_bl_2b, dom_bl_2b = extract_trajectories(data_2b)
        print(f"Gemma 2 2B: {list(ref_2b.keys())}, {len(stages_2b)} stages")

        plot_continual_learning(
            ref_2b, stages_2b,
            baseline=ref_bl_2b,
            metric_name="Reference Perplexity (WikiText)",
            title="Gemma 2 2B: General Knowledge Retention Across 8 Post-Training Stages",
            subtitle="SGN preserves general knowledge while learning new domains",
            save_path=FIGURES_DIR / "gemma2_2b" / "sdpo_ref_trajectory.png",
        )
        print("  -> gemma2_2b/sdpo_ref_trajectory.png")

        plot_continual_learning(
            dom_2b, stages_2b,
            baseline=dom_bl_2b,
            metric_name="Avg Domain Perplexity",
            title="Gemma 2 2B: Domain Learning Quality Across 8 Stages",
            subtitle="Average perplexity on all domains seen so far (lower = better retention + learning)",
            save_path=FIGURES_DIR / "gemma2_2b" / "sdpo_domain_quality.png",
        )
        print("  -> gemma2_2b/sdpo_domain_quality.png")

        plot_continual_learning_dual(
            ref_2b, dom_2b, stages_2b,
            ref_baseline=ref_bl_2b, domain_baseline=dom_bl_2b,
            title="Gemma 2 2B: Continual Post-Training — Retention vs Learning",
            save_path=FIGURES_DIR / "gemma2_2b" / "sdpo_dual.png",
        )
        print("  -> gemma2_2b/sdpo_dual.png")

        plot_domain_retention_panels(
            data_2b,
            title="Gemma 2 2B: Domain Perplexity Across 8 Stages",
            mode="ppl",
            save_path=FIGURES_DIR / "gemma2_2b" / "domain_ppl_panels.png",
        )
        print("  -> gemma2_2b/domain_ppl_panels.png")

        plot_domain_retention_panels(
            data_2b,
            title="Gemma 2 2B: Domain Accuracy Across 8 Stages",
            relative_to="baseline",
            save_path=FIGURES_DIR / "gemma2_2b" / "domain_retention_panels.png",
        )
        print("  -> gemma2_2b/domain_retention_panels.png")

        plot_avg_retention_comparison(
            data_2b,
            title="Gemma 2 2B: Average Domain Accuracy",
            subtitle="100% = pretrained baseline — above = learned, below = catastrophic forgetting",
            relative_to="baseline",
            save_path=FIGURES_DIR / "gemma2_2b" / "avg_retention_comparison.png",
        )
        print("  -> gemma2_2b/avg_retention_comparison.png")

        plot_combined_retention(
            data_2b,
            title="Gemma 2 2B: Knowledge Retention After Training",
            subtitle="Shaded bands = min/max across domains, solid line = average",
            relative_to="peak",
            save_path=FIGURES_DIR / "gemma2_2b" / "combined_retention.png",
        )
        print("  -> gemma2_2b/combined_retention.png")

    # ── Gemma 3 4B v2 (best-learning LRs) ─────────────────────────
    data_4b_v2 = load_t1("", ["vanilla", "sgn", "ewc"], results_dir=RESULTS_DIR.parent / "definitive_v2")
    if data_4b_v2:
        print(f"Gemma 3 4B v2: {list(data_4b_v2.keys())}")
        v2_dir = FIGURES_DIR / "gemma3_4b_v2"
        v2_dir.mkdir(exist_ok=True)

        plot_domain_retention_panels(
            data_4b_v2,
            title="Gemma 3 4B (Best-Learning LRs): Domain Perplexity",
            mode="ppl",
            ppl_range=(1, 20),
            save_path=v2_dir / "domain_ppl_panels.png",
        )
        print("  -> gemma3_4b_v2/domain_ppl_panels.png")

        plot_domain_retention_panels(
            data_4b_v2,
            title="Gemma 3 4B (Best-Learning LRs): Knowledge Retention",
            relative_to="peak",
            save_path=v2_dir / "domain_retention_panels.png",
        )
        print("  -> gemma3_4b_v2/domain_retention_panels.png")

        plot_combined_retention(
            data_4b_v2,
            title="Gemma 3 4B: Knowledge Retention — SGN (5e-5) vs Vanilla (2e-5)",
            subtitle="Shaded bands = min/max across domains, solid line = average",
            relative_to="peak",
            save_path=v2_dir / "combined_retention.png",
        )
        print("  -> gemma3_4b_v2/combined_retention.png")

        plot_combined_retention(
            data_4b_v2,
            title="Gemma 3 4B: Absolute Domain Performance — SGN (5e-5) vs Vanilla (2e-5)",
            subtitle="Average PPL across all trained domains (lower = better model)",
            mode="ppl",
            save_path=v2_dir / "combined_ppl.png",
        )
        print("  -> gemma3_4b_v2/combined_ppl.png")

    # ── Gemma 3 4B (old LRs) ─────────────────────────────────────
    data_4b = load_t1("g3_4b_", ["vanilla", "sgn", "ewc"])
    if data_4b:
        ref_4b, dom_4b, stages_4b, ref_bl_4b, dom_bl_4b = extract_trajectories(data_4b)
        print(f"Gemma 3 4B: {list(ref_4b.keys())}, {len(stages_4b)} stages")

        plot_continual_learning(
            ref_4b, stages_4b,
            baseline=ref_bl_4b,
            metric_name="Reference Perplexity (WikiText)",
            title="Gemma 3 4B: General Knowledge Retention Across 8 Post-Training Stages",
            subtitle="Scaling SGN to 4B parameters with Gemma Scope 2 SAEs",
            save_path=FIGURES_DIR / "gemma3_4b" / "sdpo_ref_trajectory.png",
        )
        print("  -> gemma3_4b/sdpo_ref_trajectory.png")

        plot_continual_learning(
            dom_4b, stages_4b,
            baseline=dom_bl_4b,
            metric_name="Avg Domain Perplexity",
            title="Gemma 3 4B: Domain Learning Quality Across 8 Stages",
            subtitle="Average perplexity on all domains seen so far",
            save_path=FIGURES_DIR / "gemma3_4b" / "sdpo_domain_quality.png",
        )
        print("  -> gemma3_4b/sdpo_domain_quality.png")

        plot_continual_learning_dual(
            ref_4b, dom_4b, stages_4b,
            ref_baseline=ref_bl_4b, domain_baseline=dom_bl_4b,
            title="Gemma 3 4B: Continual Post-Training — Retention vs Learning",
            save_path=FIGURES_DIR / "gemma3_4b" / "sdpo_dual.png",
        )
        print("  -> gemma3_4b/sdpo_dual.png")

        plot_domain_retention_panels(
            data_4b,
            title="Gemma 3 4B: Domain Perplexity Across 8 Stages",
            mode="ppl",
            save_path=FIGURES_DIR / "gemma3_4b" / "domain_ppl_panels.png",
        )
        print("  -> gemma3_4b/domain_ppl_panels.png")

        plot_domain_retention_panels(
            data_4b,
            title="Gemma 3 4B: Domain Accuracy Across 8 Stages",
            relative_to="baseline",
            save_path=FIGURES_DIR / "gemma3_4b" / "domain_retention_panels.png",
        )
        print("  -> gemma3_4b/domain_retention_panels.png")

        plot_avg_retention_comparison(
            data_4b,
            title="Gemma 3 4B: Average Domain Accuracy",
            subtitle="100% = pretrained baseline — above = learned, below = catastrophic forgetting",
            relative_to="baseline",
            save_path=FIGURES_DIR / "gemma3_4b" / "avg_retention_comparison.png",
        )
        print("  -> gemma3_4b/avg_retention_comparison.png")

    # ── Scaling comparison: 4B only (normalized to baseline) ─────────
    if data_4b:
        import sgn.visualize as viz
        old_order = viz.METHOD_ORDER[:]

        bl = ref_bl_4b or 1
        scaling_ref = {}
        scaling_colors = {"sgn": "#3674B8", "vanilla": "#D4654A", "ewc": "#E8A54D"}
        scaling_labels = {"sgn": "SGN (Ours)", "vanilla": "Vanilla FT", "ewc": "EWC"}

        for method in ["sgn", "vanilla", "ewc"]:
            if method in ref_4b:
                scaling_ref[method] = [v / bl for v in ref_4b[method]]

        viz.METHOD_ORDER = ["sgn", "vanilla", "ewc"]

        plot_continual_learning(
            scaling_ref, stages_4b,
            baseline=1.0,
            metric_name="Reference PPL / Baseline  (lower = better)",
            title="Gemma 3 4B: Normalized Knowledge Retention",
            subtitle="Ratio to pretrained baseline — lower means better general knowledge",
            annotation_decimals=2,
            custom_colors=scaling_colors,
            custom_labels=scaling_labels,
            save_path=FIGURES_DIR / "scaling" / "sdpo_scaling_comparison.png",
        )
        print("  -> scaling/sdpo_scaling_comparison.png")

        viz.METHOD_ORDER = old_order

    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
