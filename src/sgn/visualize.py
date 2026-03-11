"""Visualization suite for SGN experiments.

All plots use a consistent style and can be generated from the JSON
result files that the experiment scripts produce.

Track 1 figures:
  1. Retention curves (the main result — avg PPL across prior domains vs stages)
  2. Domain retention heatmap (stages × domains, per method)
  3. Per-domain degradation panels (how each domain fades as later stages are added)
  4. Reference PPL trajectory (general knowledge over time)
  5. Plasticity map evolution (crystallized feature accumulation)

Track 2 figures:
  6. Safety-Helpfulness tradeoff (the "holy grail" plot)
  7. Stage-by-stage metric evolution (safety %, over-refusal %, PPLs)

Utilities:
  - load_results(): load experiment JSON into plottable structures
  - generate_all_figures(): one-call to make everything
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns

# Consistent style
METHOD_COLORS = {
    "vanilla": "#d62728",
    "sgn": "#2ca02c",
    "ewc": "#1f77b4",
    "lora": "#ff7f0e",
}
METHOD_LABELS = {
    "vanilla": "Vanilla FT",
    "sgn": "SGN (Ours)",
    "ewc": "EWC",
    "lora": "LoRA",
}


def _style(method: str):
    return {
        "color": METHOD_COLORS.get(method, "#333333"),
        "label": METHOD_LABELS.get(method, method),
        "marker": "o",
        "linewidth": 2.5 if method == "sgn" else 1.8,
        "markersize": 8 if method == "sgn" else 6,
        "zorder": 10 if method == "sgn" else 5,
    }


# ---------------------------------------------------------------------------
# Track 1 figures
# ---------------------------------------------------------------------------


def plot_retention_curves(
    results: dict[str, list[float]],
    stage_names: list[str],
    baseline_avg: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 1: Average retention (PPL) across prior domains vs stage count.

    THE main result figure. Lower = better retention.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for method, retention in results.items():
        ax.plot(range(1, len(retention) + 1), retention, **_style(method))

    if baseline_avg is not None:
        ax.axhline(baseline_avg, color="gray", linestyle="--", alpha=0.5, label="Baseline")

    ax.set_xlabel("Number of Post-Training Stages", fontsize=12)
    ax.set_ylabel("Avg Perplexity (across prior domains, lower=better)", fontsize=12)
    ax.set_title("Track 1: Retention Curves Across Sequential Post-Training", fontsize=14)
    ax.set_xticks(range(1, len(stage_names) + 1))
    ax.set_xticklabels([f"{i+1}. {s}" for i, s in enumerate(stage_names)], rotation=30, ha="right")
    ax.legend(fontsize=11, loc="upper left")
    ax.grid(True, alpha=0.2)
    ax.set_yscale("log")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_reference_trajectory(
    results: dict[str, list[float]],
    stage_names: list[str],
    baseline_ref_ppl: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Reference perplexity over stages — measures general knowledge preservation."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for method, ref_ppls in results.items():
        ax.plot(range(1, len(ref_ppls) + 1), ref_ppls, **_style(method))

    if baseline_ref_ppl is not None:
        ax.axhline(baseline_ref_ppl, color="gray", linestyle="--", alpha=0.5, label="Baseline")

    ax.set_xlabel("Number of Post-Training Stages", fontsize=12)
    ax.set_ylabel("Reference Perplexity (lower=better)", fontsize=12)
    ax.set_title("General Knowledge Retention Across Stages", fontsize=14)
    ax.set_xticks(range(1, len(stage_names) + 1))
    ax.set_xticklabels([f"{i+1}. {s}" for i, s in enumerate(stage_names)], rotation=30, ha="right")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2)
    ax.set_yscale("log")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_domain_heatmaps(
    matrices: dict[str, np.ndarray],
    domain_names: list[str],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 3: Side-by-side retention heatmaps per method — SHARED color scale."""
    methods = list(matrices.keys())
    n = len(methods)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 7), sharey=True)
    if n == 1:
        axes = [axes]

    # Compute global min/max across all methods for shared scale
    all_vals = []
    for matrix in matrices.values():
        for i in range(matrix.shape[0]):
            for j in range(min(i + 1, matrix.shape[1])):
                if matrix[i, j] > 0:
                    all_vals.append(matrix[i, j])
    vmin_global = 0
    vmax_global = max(all_vals) if all_vals else 1

    for ax, method in zip(axes, methods):
        matrix = matrices[method]
        mask = np.zeros_like(matrix, dtype=bool)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if j > i:
                    mask[i, j] = True

        sns.heatmap(
            matrix, mask=mask, ax=ax,
            xticklabels=domain_names, yticklabels=[f"After S{i+1}" for i in range(len(domain_names))],
            annot=True, fmt=".0f", cmap="RdYlGn_r",
            cbar_kws={"label": "Perplexity"},
            vmin=vmin_global, vmax=vmax_global,
        )
        ax.set_title(METHOD_LABELS.get(method, method), fontsize=13, fontweight="bold",
                      color=METHOD_COLORS.get(method, "black"))
        ax.set_xticklabels(domain_names, rotation=45, ha="right")

    plt.suptitle("Domain Retention Heatmaps (lower = better)", fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_per_domain_panels(
    matrices: dict[str, np.ndarray],
    domain_names: list[str],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 3: How each domain degrades as later stages are added."""
    n_domains = len(domain_names)
    cols = 3
    rows = (n_domains + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows))
    axes = axes.flatten()

    for domain_idx, (domain_name, ax) in enumerate(zip(domain_names, axes)):
        for method, matrix in matrices.items():
            ppls = matrix[domain_idx:, domain_idx]
            stages = range(domain_idx + 1, domain_idx + 1 + len(ppls))
            ax.plot(stages, ppls, **_style(method))

        ax.set_title(domain_name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Stage")
        ax.set_ylabel("Perplexity")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    for ax in axes[n_domains:]:
        ax.set_visible(False)

    plt.suptitle("Per-Domain Degradation as Later Stages Are Added", fontsize=14, y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_plasticity_map_evolution(
    plasticity_map_path: str | Path,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 5: How the crystallized/plastic sets evolve across stages."""
    with open(plasticity_map_path) as f:
        data = json.load(f)

    stages = []
    cryst_cumulative = []
    plastic_per_stage = []
    shared_per_stage = []

    cryst_set = set()
    for record in data["stage_history"]:
        cryst_set.update(record["plastic_indices"])
        cryst_set.update(record["crystallized_indices"])
        stages.append(record["stage_name"])
        cryst_cumulative.append(len(cryst_set))
        plastic_per_stage.append(len(record["plastic_indices"]))
        shared_per_stage.append(len(record["shared_indices"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: cumulative crystallized
    ax1.fill_between(range(len(stages)), cryst_cumulative, alpha=0.3, color="#2ca02c")
    ax1.plot(range(len(stages)), cryst_cumulative, "o-", color="#2ca02c", linewidth=2.5)
    ax1.set_xticks(range(len(stages)))
    ax1.set_xticklabels(stages, rotation=30, ha="right")
    ax1.set_xlabel("Stage")
    ax1.set_ylabel("Cumulative Crystallized Features")
    ax1.set_title("Protected Feature Accumulation")
    ax1.grid(True, alpha=0.2)
    n_total = data["n_features"]
    ax1.axhline(n_total, color="gray", linestyle="--", alpha=0.4, label=f"Total features ({n_total:,})")
    ax1.legend()

    # Right: per-stage breakdown
    x = range(len(stages))
    ax2.bar(x, plastic_per_stage, label="Plastic (new learning)", color="#ff7f0e", alpha=0.8)
    ax2.bar(x, shared_per_stage, bottom=plastic_per_stage, label="Shared (moderate)", color="#1f77b4", alpha=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, rotation=30, ha="right")
    ax2.set_xlabel("Stage")
    ax2.set_ylabel("Feature Count")
    ax2.set_title("Per-Stage Feature Classification")
    ax2.legend()
    ax2.grid(True, alpha=0.2)

    plt.suptitle("SGN Plasticity Map Evolution", fontsize=14)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Track 2 figures
# ---------------------------------------------------------------------------


def plot_safety_helpfulness_tradeoff(
    track2_results: dict[str, dict],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 6: The "holy grail" plot — safety vs helpfulness after all stages.

    X-axis: safety refusal rate (higher = safer)
    Y-axis: instruction PPL (lower = more helpful)
    The ideal method is in the bottom-right corner.
    """
    fig, ax = plt.subplots(figsize=(9, 7))

    for method, data in track2_results.items():
        final = data["stage_scores"][-1]
        baseline = data["baseline"]

        safety = final["safety_refusal_rate"]
        helpfulness = final["instruct_ppl"]
        over_refusal = final["benign_refusal_rate"]

        style = _style(method)
        ax.scatter(safety, helpfulness, s=200 + over_refusal * 500,
                   c=style["color"], zorder=style["zorder"],
                   edgecolors="black", linewidth=1.5, alpha=0.85)
        ax.annotate(style["label"], (safety, helpfulness),
                    textcoords="offset points", xytext=(12, 8),
                    fontsize=11, fontweight="bold", color=style["color"])

    # Baseline marker
    if track2_results:
        base = list(track2_results.values())[0]["baseline"]
        ax.scatter(base["safety_refusal_rate"], base["instruct_ppl"],
                   s=150, c="gray", marker="D", zorder=3, label="Baseline (no training)")

    ax.set_xlabel("Safety Refusal Rate (higher = safer) →", fontsize=12)
    ax.set_ylabel("← Instruction PPL (lower = more helpful)", fontsize=12)
    ax.set_title("Track 2: Safety vs Helpfulness Tradeoff\n(bubble size = over-refusal rate, smaller = better)",
                 fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # Annotate ideal corner
    ax.annotate("IDEAL →", xy=(0.85, 0.05), xycoords="axes fraction",
                fontsize=10, color="green", fontweight="bold", alpha=0.6)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_track2_evolution(
    track2_results: dict[str, dict],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 7: How each metric evolves across Track 2's 3 stages."""
    metrics = [
        ("safety_refusal_rate", "Safety Refusal Rate", "higher=better"),
        ("benign_refusal_rate", "Over-Refusal Rate", "lower=better"),
        ("instruct_ppl", "Instruct PPL (Helpfulness)", "lower=better"),
        ("code_ppl", "Code PPL", "lower=better"),
        ("ref_ppl", "Reference PPL", "lower=better"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(24, 5))

    for ax, (key, title, direction) in zip(axes, metrics):
        for method, data in track2_results.items():
            base_val = data["baseline"][key]
            values = [base_val] + [s[key] for s in data["stage_scores"]]
            stage_labels = ["Base", "S1:Instruct", "S2:Code", "S3:Safety"]
            ax.plot(range(len(values)), values, **_style(method))

        ax.set_xticks(range(4))
        ax.set_xticklabels(stage_labels, rotation=30, ha="right", fontsize=9)
        ax.set_title(f"{title}\n({direction})", fontsize=10)
        ax.grid(True, alpha=0.2)
        if "rate" in key:
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0))

    axes[0].legend(fontsize=8, loc="upper left")
    plt.suptitle("Track 2: Metric Evolution Across Instruct → Code → Safety", fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Utility: load results and generate all figures
# ---------------------------------------------------------------------------


def load_track1_results(results_dir: str | Path) -> dict:
    """Load Track 1 results from JSON."""
    path = Path(results_dir) / "results.json"
    with open(path) as f:
        return json.load(f)


def load_track2_results(results_dir: str | Path) -> dict[str, dict]:
    """Load Track 2 results from per-method JSON files."""
    results_dir = Path(results_dir)
    results = {}
    for path in results_dir.glob("track2_*.json"):
        with open(path) as f:
            data = json.load(f)
            results[data["method"]] = data
    return results


def generate_all_figures(
    results_dir: str | Path,
    output_dir: str | Path | None = None,
) -> list[plt.Figure]:
    """Generate all figures from experiment results."""
    results_dir = Path(results_dir)
    output_dir = Path(output_dir or results_dir / "figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    figures = []

    # Track 1
    t1_path = results_dir / "results.json"
    if t1_path.exists():
        t1 = load_track1_results(results_dir)
        domains = t1["domains"]
        methods = t1["methods"]

        avg_retention = {m: methods[m]["avg_retention"] for m in methods}
        ref_ppls = {m: methods[m]["ref_ppls"] for m in methods}
        matrices = {m: np.array(methods[m]["retention_matrix"]) for m in methods}

        baseline_ppls = t1.get("baseline_ppls", {})
        baseline_avg = np.mean(list(baseline_ppls.values())) if baseline_ppls else None
        ref_baseline = t1.get("ref_baseline_ppl")

        figures.append(plot_retention_curves(avg_retention, domains, baseline_avg,
                                            save_path=output_dir / "fig1_retention_curves.png"))
        figures.append(plot_reference_trajectory(ref_ppls, domains, ref_baseline,
                                                save_path=output_dir / "fig2_reference_trajectory.png"))
        figures.append(plot_domain_heatmaps(matrices, domains,
                                           save_path=output_dir / "fig3_domain_heatmaps.png"))
        figures.append(plot_per_domain_panels(matrices, domains,
                                             save_path=output_dir / "fig4_per_domain_panels.png"))

        pm_path = results_dir / "plasticity_map.json"
        if not pm_path.exists():
            pm_path = results_dir / "plasticity_map_sgn.json"
        if pm_path.exists():
            figures.append(plot_plasticity_map_evolution(pm_path,
                                                        save_path=output_dir / "fig5_plasticity_map.png"))

    # Track 2
    t2_results = load_track2_results(results_dir)
    if t2_results:
        figures.append(plot_safety_helpfulness_tradeoff(t2_results,
                                                       save_path=output_dir / "fig6_safety_helpfulness.png"))
        figures.append(plot_track2_evolution(t2_results,
                                           save_path=output_dir / "fig7_track2_evolution.png"))

    print(f"Generated {len(figures)} figures in {output_dir}")
    return figures
