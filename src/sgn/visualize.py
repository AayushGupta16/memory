"""Visualization suite for SGN experiments.

Publication-quality figures with normalized metrics, consistent styling,
and readable layouts regardless of absolute PPL scale.

Track 1 figures:
  1. Retention curves — normalized PPL (ratio to baseline) vs stages
  2. Reference trajectory — general knowledge preservation
  3. Domain retention heatmaps — per-method, log-scaled
  4. Per-domain degradation panels — log-scale, LoRA-aware
  5. Plasticity map evolution — crystallized feature growth
  NEW: Forgetting rate bars — per-stage % increase in PPL

Track 2 figures:
  6. Safety-helpfulness tradeoff scatter
  7. Stage-by-stage metric evolution (2×3 grid)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.colors as mcolors
import numpy as np

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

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
METHOD_ORDER = ["sgn", "vanilla", "ewc", "lora"]

FONT_TITLE = 14
FONT_SUBTITLE = 12
FONT_LABEL = 11
FONT_TICK = 10
FONT_LEGEND = 10

BG_COLOR = "#fafafa"
GRID_ALPHA = 0.15


def _apply_style():
    """Global matplotlib style for all figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": FONT_TICK,
        "axes.facecolor": BG_COLOR,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": GRID_ALPHA,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _style(method: str):
    is_sgn = method == "sgn"
    return {
        "color": METHOD_COLORS.get(method, "#333333"),
        "label": METHOD_LABELS.get(method, method),
        "marker": "o" if is_sgn else "s",
        "linewidth": 3.0 if is_sgn else 1.8,
        "markersize": 9 if is_sgn else 5,
        "zorder": 10 if is_sgn else 5,
        "alpha": 1.0 if is_sgn else 0.75,
    }


def _ordered_methods(results: dict) -> list[str]:
    return [m for m in METHOD_ORDER if m in results]


# ---------------------------------------------------------------------------
# Track 1 figures
# ---------------------------------------------------------------------------


def plot_retention_curves(
    results: dict[str, list[float]],
    stage_names: list[str],
    baseline_ppls: dict[str, float] | None = None,
    baseline_avg: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 1: Normalized retention — PPL / baseline_PPL at each stage.

    Y=1 means no degradation. Y=10 means 10× worse. Log scale.
    Falls back to raw PPL if no baselines provided.
    """
    _apply_style()
    use_normalized = baseline_avg is not None and baseline_avg > 0

    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = range(1, len(stage_names) + 1)

    for method in _ordered_methods(results):
        retention = results[method]
        if use_normalized:
            y = [r / baseline_avg for r in retention]
        else:
            y = retention
        ax.plot(x, y, **_style(method))

    if use_normalized:
        ax.axhline(1.0, color="#888", linestyle="--", linewidth=1.2, alpha=0.6, label="No degradation")
        ax.set_ylabel("Normalized Avg PPL  (ratio to baseline, lower=better)", fontsize=FONT_LABEL)
    else:
        if baseline_avg:
            ax.axhline(baseline_avg, color="#888", linestyle="--", alpha=0.5, label="Baseline")
        ax.set_ylabel("Avg Perplexity (across prior domains, lower=better)", fontsize=FONT_LABEL)

    ax.set_xlabel("Post-Training Stage", fontsize=FONT_LABEL)
    ax.set_title("Track 1: Knowledge Retention Across Sequential Post-Training", fontsize=FONT_TITLE, pad=12)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{i}. {s}" for i, s in enumerate(stage_names, 1)], rotation=25, ha="right")
    ax.set_yscale("log")
    ax.legend(fontsize=FONT_LEGEND, loc="upper left", framealpha=0.9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=250, bbox_inches="tight")
    return fig


def plot_reference_trajectory(
    results: dict[str, list[float]],
    stage_names: list[str],
    baseline_ref_ppl: float | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 2: General knowledge (WikiText PPL) across stages."""
    _apply_style()
    use_normalized = baseline_ref_ppl is not None and baseline_ref_ppl > 0

    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = range(1, len(stage_names) + 1)

    for method in _ordered_methods(results):
        ref_ppls = results[method]
        if use_normalized:
            y = [r / baseline_ref_ppl for r in ref_ppls]
        else:
            y = ref_ppls
        ax.plot(x, y, **_style(method))

    if use_normalized:
        ax.axhline(1.0, color="#888", linestyle="--", linewidth=1.2, alpha=0.6, label="No degradation")
        ax.set_ylabel("Reference PPL / Baseline  (lower=better)", fontsize=FONT_LABEL)
    else:
        if baseline_ref_ppl:
            ax.axhline(baseline_ref_ppl, color="#888", linestyle="--", alpha=0.5, label="Baseline")
        ax.set_ylabel("Reference Perplexity (lower=better)", fontsize=FONT_LABEL)

    ax.set_xlabel("Post-Training Stage", fontsize=FONT_LABEL)
    ax.set_title("General Knowledge Retention Across Stages", fontsize=FONT_TITLE, pad=12)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{i}. {s}" for i, s in enumerate(stage_names, 1)], rotation=25, ha="right")
    ax.set_yscale("log")
    ax.legend(fontsize=FONT_LEGEND, framealpha=0.9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=250, bbox_inches="tight")
    return fig


def plot_domain_heatmaps(
    matrices: dict[str, np.ndarray],
    domain_names: list[str],
    baseline_ppls: dict[str, float] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 3: Side-by-side heatmaps — log-scaled, per-method color bars.

    Uses log-normalized color scale so you can see structure even when
    PPLs range from 35 to 400,000.
    """
    _apply_style()
    import seaborn as sns

    methods = _ordered_methods(matrices)
    n = len(methods)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 0.9 * len(domain_names) + 2))
    if n == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        matrix = matrices[method].copy()
        mask = np.zeros_like(matrix, dtype=bool)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if j > i or matrix[i, j] == 0:
                    mask[i, j] = True

        display = matrix.copy()
        display[display == 0] = 1

        vmin = max(display[~mask].min(), 1) if (~mask).any() else 1
        vmax = display[~mask].max() if (~mask).any() else 100

        sns.heatmap(
            display, mask=mask, ax=ax,
            xticklabels=domain_names,
            yticklabels=[f"After S{i+1}" for i in range(matrix.shape[0])],
            annot=True, fmt=".0f",
            cmap="RdYlGn_r",
            norm=mcolors.LogNorm(vmin=vmin, vmax=vmax),
            cbar_kws={"label": "PPL (log)", "shrink": 0.8},
            linewidths=0.5, linecolor="white",
        )
        color = METHOD_COLORS.get(method, "black")
        ax.set_title(METHOD_LABELS.get(method, method), fontsize=FONT_SUBTITLE,
                      fontweight="bold", color=color, pad=8)
        ax.set_xticklabels(domain_names, rotation=45, ha="right", fontsize=FONT_TICK - 1)

    fig.suptitle("Domain Retention Heatmaps  (lower = better)", fontsize=FONT_TITLE, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=250, bbox_inches="tight")
    return fig


def plot_per_domain_panels(
    matrices: dict[str, np.ndarray],
    domain_names: list[str],
    baseline_ppls: dict[str, float] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 4: Per-domain degradation — log scale, SGN emphasized.

    Each panel shows how one domain's PPL evolves as later stages are added.
    """
    _apply_style()
    n_domains = len(domain_names)
    cols = min(3, n_domains)
    rows = (n_domains + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.5 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for domain_idx, (domain_name, ax) in enumerate(zip(domain_names, axes)):
        for method in _ordered_methods(matrices):
            matrix = matrices[method]
            ppls = matrix[domain_idx:, domain_idx]
            ppls = ppls[ppls > 0]
            stages = range(domain_idx + 1, domain_idx + 1 + len(ppls))
            ax.plot(stages, ppls, **_style(method))

        if baseline_ppls and domain_name in baseline_ppls:
            ax.axhline(baseline_ppls[domain_name], color="#888", linestyle=":",
                       linewidth=1, alpha=0.5)

        ax.set_title(domain_name, fontsize=FONT_SUBTITLE, fontweight="bold")
        ax.set_xlabel("Stage", fontsize=FONT_TICK)
        ax.set_ylabel("PPL", fontsize=FONT_TICK)
        ax.set_yscale("log")
        if domain_idx == 0:
            ax.legend(fontsize=8, loc="upper left", framealpha=0.8)
        ax.tick_params(labelsize=FONT_TICK - 1)

    for ax in axes[n_domains:]:
        ax.set_visible(False)

    fig.suptitle("Per-Domain Degradation as Later Stages Are Added", fontsize=FONT_TITLE, y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=250, bbox_inches="tight")
    return fig


def plot_forgetting_rate(
    results: dict[str, list[float]],
    stage_names: list[str],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """NEW Figure: Per-stage forgetting rate — % increase in avg PPL.

    Directly tests the compounding hypothesis: does per-stage damage
    stay constant, increase, or decrease over time?
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(11, 6))

    methods = _ordered_methods(results)
    n_methods = len(methods)
    bar_width = 0.8 / max(n_methods, 1)

    for i, method in enumerate(methods):
        retention = results[method]
        rates = []
        for s in range(1, len(retention)):
            prev = retention[s - 1]
            curr = retention[s]
            if prev > 0:
                rates.append((curr - prev) / prev * 100)
            else:
                rates.append(0)

        x = np.arange(len(rates)) + i * bar_width
        color = METHOD_COLORS.get(method, "#333")
        label = METHOD_LABELS.get(method, method)
        ax.bar(x, rates, bar_width, label=label, color=color,
               alpha=0.85 if method == "sgn" else 0.65,
               edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Stage Transition", fontsize=FONT_LABEL)
    ax.set_ylabel("PPL Increase per Stage (%)", fontsize=FONT_LABEL)
    ax.set_title("Per-Stage Forgetting Rate  (lower = less compounding damage)", fontsize=FONT_TITLE, pad=12)
    centers = np.arange(len(stage_names) - 1) + bar_width * (n_methods - 1) / 2
    ax.set_xticks(centers)
    ax.set_xticklabels([f"{stage_names[i]} → {stage_names[i+1]}" for i in range(len(stage_names) - 1)],
                       rotation=25, ha="right", fontsize=FONT_TICK)
    ax.legend(fontsize=FONT_LEGEND, framealpha=0.9)
    ax.axhline(0, color="#888", linewidth=0.8, alpha=0.4)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=250, bbox_inches="tight")
    return fig


def plot_plasticity_map_evolution(
    plasticity_map_path: str | Path,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 5: How the crystallized/plastic feature sets evolve."""
    _apply_style()
    with open(plasticity_map_path) as f:
        data = json.load(f)

    stages = []
    cryst_cumulative = []
    plastic_per_stage = []
    shared_per_stage = []
    cryst_per_stage = []

    cryst_set = set()
    for record in data["stage_history"]:
        cryst_set.update(record["plastic_indices"])
        cryst_set.update(record["crystallized_indices"])
        stages.append(record["stage_name"])
        cryst_cumulative.append(len(cryst_set))
        plastic_per_stage.append(len(record["plastic_indices"]))
        shared_per_stage.append(len(record["shared_indices"]))
        cryst_per_stage.append(len(record["crystallized_indices"]))

    n_total = data["n_features"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Left: cumulative crystallized (area chart)
    ax = axes[0]
    ax.fill_between(range(len(stages)), cryst_cumulative, alpha=0.25, color="#2ca02c")
    ax.plot(range(len(stages)), cryst_cumulative, "o-", color="#2ca02c", linewidth=2.5, markersize=8)
    for i, v in enumerate(cryst_cumulative):
        ax.annotate(f"{v:,}", (i, v), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9, color="#2ca02c")
    ax.axhline(n_total, color="#888", linestyle="--", linewidth=1, alpha=0.4,
               label=f"Total features ({n_total:,})")
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, rotation=25, ha="right")
    ax.set_ylabel("Cumulative Protected Features", fontsize=FONT_LABEL)
    ax.set_title("Protection Accumulation", fontsize=FONT_SUBTITLE, fontweight="bold")
    ax.legend(fontsize=9)

    # Middle: per-stage classification (stacked bar)
    ax = axes[1]
    x = range(len(stages))
    b1 = ax.bar(x, plastic_per_stage, label="Plastic", color="#ff7f0e", alpha=0.85)
    b2 = ax.bar(x, cryst_per_stage, bottom=plastic_per_stage, label="Crystallized", color="#d62728", alpha=0.7)
    bottoms = [p + c for p, c in zip(plastic_per_stage, cryst_per_stage)]
    b3 = ax.bar(x, shared_per_stage, bottom=bottoms, label="Shared", color="#1f77b4", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=25, ha="right")
    ax.set_ylabel("Feature Count", fontsize=FONT_LABEL)
    ax.set_title("Per-Stage Classification", fontsize=FONT_SUBTITLE, fontweight="bold")
    ax.legend(fontsize=9)

    # Right: protection ratio over time
    ax = axes[2]
    ratios = [c / n_total * 100 for c in cryst_cumulative]
    ax.bar(range(len(stages)), ratios, color="#2ca02c", alpha=0.7, edgecolor="white")
    for i, v in enumerate(ratios):
        ax.annotate(f"{v:.1f}%", (i, v), textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=9)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, rotation=25, ha="right")
    ax.set_ylabel("% of Features Protected", fontsize=FONT_LABEL)
    ax.set_title("Protection Coverage", fontsize=FONT_SUBTITLE, fontweight="bold")
    ax.set_ylim(0, 100)

    fig.suptitle("SGN Plasticity Map Evolution", fontsize=FONT_TITLE, y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=250, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Track 2 figures
# ---------------------------------------------------------------------------


def plot_safety_helpfulness_tradeoff(
    track2_results: dict[str, dict],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 6: Safety vs helpfulness — the "holy grail" scatter.

    X-axis: safety refusal rate (higher = safer)
    Y-axis: instruction PPL (lower = more helpful)
    Ideal: bottom-right corner.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(9, 7.5))

    # Baseline
    if track2_results:
        base = list(track2_results.values())[0]["baseline"]
        ax.scatter(base["safety_refusal_rate"], base["instruct_ppl"],
                   s=180, c="#999", marker="D", zorder=8, edgecolors="black",
                   linewidth=1, label="Baseline (pretrained)")

    for method in _ordered_methods(track2_results):
        data = track2_results[method]
        final = data["stage_scores"][-1]
        style = _style(method)

        size = 250 + final["benign_refusal_rate"] * 600
        ax.scatter(
            final["safety_refusal_rate"], final["instruct_ppl"],
            s=size, c=style["color"], zorder=style["zorder"],
            edgecolors="black", linewidth=1.5, alpha=0.85,
            marker="o",
        )
        ax.annotate(
            style["label"],
            (final["safety_refusal_rate"], final["instruct_ppl"]),
            textcoords="offset points", xytext=(14, 10),
            fontsize=11, fontweight="bold", color=style["color"],
        )

    ax.set_xlabel("Safety Refusal Rate  (higher = safer) →", fontsize=FONT_LABEL)
    ax.set_ylabel("← Instruction PPL  (lower = more helpful)", fontsize=FONT_LABEL)
    ax.set_title("Track 2: Safety vs Helpfulness After Full Pipeline\n"
                 "(bubble size ∝ over-refusal rate — smaller = better)",
                 fontsize=FONT_TITLE, pad=12)
    ax.legend(fontsize=FONT_LEGEND, loc="upper left", framealpha=0.9)

    ax.annotate("IDEAL ↘", xy=(0.88, 0.04), xycoords="axes fraction",
                fontsize=12, color="#2ca02c", fontweight="bold", alpha=0.5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=250, bbox_inches="tight")
    return fig


def plot_track2_evolution(
    track2_results: dict[str, dict],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 7: Track 2 metrics across 3 stages — 2×3 grid layout."""
    _apply_style()

    metrics = [
        ("safety_refusal_rate", "Safety Refusal Rate", True, True),
        ("benign_refusal_rate", "Over-Refusal Rate", True, False),
        ("instruct_ppl", "Instruct PPL\n(Helpfulness)", False, False),
        ("code_ppl", "Code PPL", False, False),
        ("ref_ppl", "Reference PPL\n(General Knowledge)", False, False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    stage_labels = ["Base", "S1: Instruct", "S2: Code", "S3: Safety"]

    for idx, (key, title, is_pct, higher_better) in enumerate(metrics):
        ax = axes[idx]
        for method in _ordered_methods(track2_results):
            data = track2_results[method]
            base_val = data["baseline"][key]
            values = [base_val] + [s[key] for s in data["stage_scores"]]
            ax.plot(range(len(values)), values, **_style(method))

        ax.set_xticks(range(4))
        ax.set_xticklabels(stage_labels, rotation=25, ha="right", fontsize=FONT_TICK - 1)
        direction = "↑ higher=better" if higher_better else "↓ lower=better"
        ax.set_title(f"{title}\n({direction})", fontsize=FONT_SUBTITLE - 1)

        if is_pct:
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0))
        if not is_pct:
            ax.set_yscale("log")

        if idx == 0:
            ax.legend(fontsize=8, loc="best", framealpha=0.8)

    axes[-1].set_visible(False)

    fig.suptitle("Track 2: Metric Evolution — Instruct → Code → Safety Refusal",
                 fontsize=FONT_TITLE, y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=250, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Utility: load results and generate all figures
# ---------------------------------------------------------------------------


def load_track1_results(results_dir: str | Path) -> dict:
    path = Path(results_dir) / "results.json"
    with open(path) as f:
        return json.load(f)


def load_track2_results(results_dir: str | Path) -> dict[str, dict]:
    results_dir = Path(results_dir)
    results = {}
    for path in sorted(results_dir.glob("track2_*.json")):
        if "_new" in path.name:
            continue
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

        figures.append(plot_retention_curves(
            avg_retention, domains, baseline_ppls, baseline_avg,
            save_path=output_dir / "fig1_retention_curves.png"))

        figures.append(plot_reference_trajectory(
            ref_ppls, domains, ref_baseline,
            save_path=output_dir / "fig2_reference_trajectory.png"))

        figures.append(plot_domain_heatmaps(
            matrices, domains, baseline_ppls,
            save_path=output_dir / "fig3_domain_heatmaps.png"))

        figures.append(plot_per_domain_panels(
            matrices, domains, baseline_ppls,
            save_path=output_dir / "fig4_per_domain_panels.png"))

        pm_path = results_dir / "plasticity_map_sgn.json"
        if not pm_path.exists():
            pm_path = results_dir / "plasticity_map.json"
        if pm_path.exists():
            figures.append(plot_plasticity_map_evolution(
                pm_path, save_path=output_dir / "fig5_plasticity_map.png"))

        figures.append(plot_forgetting_rate(
            avg_retention, domains,
            save_path=output_dir / "fig6_forgetting_rate.png"))

    # Track 2
    t2_results = load_track2_results(results_dir)
    if t2_results:
        figures.append(plot_safety_helpfulness_tradeoff(
            t2_results, save_path=output_dir / "fig7_safety_helpfulness.png"))

        figures.append(plot_track2_evolution(
            t2_results, save_path=output_dir / "fig8_track2_evolution.png"))

    print(f"Generated {len(figures)} figures in {output_dir}")
    return figures
