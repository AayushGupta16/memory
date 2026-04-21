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
# SDPO-style continual learning figure
# ---------------------------------------------------------------------------


def plot_continual_learning(
    method_trajectories: dict[str, list[float]],
    stage_names: list[str],
    baseline: float | None = None,
    metric_name: str = "Reference PPL",
    lower_is_better: bool = True,
    title: str = "Continual Post-Training: Knowledge Retention Across Domains",
    subtitle: str | None = None,
    annotate_values: bool = True,
    annotation_decimals: int = 1,
    custom_colors: dict[str, str] | None = None,
    custom_labels: dict[str, str] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Publication-quality figure inspired by SDPO's continual personalization chart.

    Features:
      - Vertical dashed phase separators between stages
      - Phase/domain labels at the top of each region
      - Per-datapoint value annotations
      - Clean white background with subtle grid
      - Distinct line colors with markers, SGN emphasized
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.12,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })

    n_stages = len(stage_names)
    fig, ax = plt.subplots(figsize=(max(12, n_stages * 1.4), 7))

    colors = custom_colors or {
        "sgn": "#3674B8",
        "vanilla": "#D4654A",
        "ewc": "#E8A54D",
        "lora": "#7BB573",
    }
    labels = custom_labels or {
        "sgn": "SGN (Ours)",
        "vanilla": "Vanilla FT",
        "ewc": "EWC",
        "lora": "LoRA",
    }
    markers = {"sgn": "o", "vanilla": "s", "ewc": "D", "lora": "^"}

    x = list(range(n_stages))
    methods_present = [m for m in METHOD_ORDER if m in method_trajectories]
    n_methods = len(methods_present)

    for mi, method in enumerate(methods_present):
        y = method_trajectories[method]
        is_main = method == "sgn" or (n_methods <= 2 and mi == 0)
        c = colors.get(method, "#888")
        lbl = labels.get(method, method)
        mkr = markers.get(method, ["o", "s", "D", "^"][mi % 4])

        ax.plot(
            x[:len(y)], y,
            color=c, marker=mkr, label=lbl,
            linewidth=2.8 if is_main else 1.8,
            markersize=8 if is_main else 5,
            zorder=10 if is_main else 5,
            alpha=1.0 if is_main else 0.8,
        )

        if is_main:
            fill_target = min(y) * 0.98 if lower_is_better else max(y) * 1.02
            ax.fill_between(
                x[:len(y)], y, [fill_target] * len(y),
                color=c, alpha=0.06,
            )

        if annotate_values:
            offsets = [-14, 10, -14, 10]
            base_off = offsets[mi % 4]
            fmt = f"{{:.{annotation_decimals}f}}"
            for i, val in enumerate(y):
                ax.annotate(
                    fmt.format(val),
                    (i, val),
                    textcoords="offset points",
                    xytext=(0, base_off),
                    ha="center",
                    fontsize=8 if is_main else 7,
                    fontweight="bold" if is_main else "normal",
                    color=c,
                    alpha=0.9,
                )

    if baseline is not None:
        bl_fmt = f"{{:.{annotation_decimals}f}}"
        ax.axhline(
            baseline, color="#999", linestyle="--", linewidth=1.0,
            alpha=0.5, label=f"Baseline ({bl_fmt.format(baseline)})", zorder=1,
        )

    for i in range(1, n_stages):
        ax.axvline(i - 0.5, color="#ccc", linestyle="--", linewidth=0.8, alpha=0.6, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Stage {i+1}" for i in x], fontsize=10)
    direction = "lower = better" if lower_is_better else "higher = better"
    ax.set_ylabel(f"{metric_name}  ({direction})", fontsize=12, labelpad=8)
    ax.set_xlabel("Post-Training Stage", fontsize=12, labelpad=8)

    domain_labels = []
    for name in stage_names:
        display = name.replace("_", " ").title()
        if len(display) > 14:
            display = display[:13] + "."
        domain_labels.append(display)

    title_parts = [title]
    if subtitle:
        title_parts.append(subtitle)
    full_title = "\n".join(title_parts)
    ax.set_title(full_title, fontsize=13, fontweight="bold", pad=22, linespacing=1.4)

    ymin, ymax = ax.get_ylim()
    for i, label in enumerate(domain_labels):
        ax.text(
            i, ymax + (ymax - ymin) * 0.01, label,
            ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color="#555",
        )

    ax.legend(
        fontsize=10, loc="upper right" if not lower_is_better else "best",
        framealpha=0.9, edgecolor="#ddd", fancybox=True,
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


def plot_continual_learning_dual(
    ref_trajectories: dict[str, list[float]],
    domain_trajectories: dict[str, list[float]],
    stage_names: list[str],
    ref_baseline: float | None = None,
    domain_baseline: float | None = None,
    title: str = "Continual Post-Training: Knowledge Retention vs Domain Learning",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Two-panel SDPO-style figure: left = reference PPL, right = avg domain PPL."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.12,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })

    n_stages = len(stage_names)
    fig, (ax_ref, ax_dom) = plt.subplots(1, 2, figsize=(max(20, n_stages * 2.4), 7.5))

    colors = {
        "sgn": "#3674B8",
        "vanilla": "#D4654A",
        "ewc": "#E8A54D",
        "lora": "#7BB573",
    }
    labels_map = {
        "sgn": "SGN (Ours)",
        "vanilla": "Vanilla FT",
        "ewc": "EWC",
        "lora": "LoRA",
    }
    markers = {"sgn": "o", "vanilla": "s", "ewc": "D", "lora": "^"}
    x = list(range(n_stages))

    domain_labels = []
    for name in stage_names:
        display = name.replace("_", " ").title()
        if len(display) > 12:
            display = display[:11] + "."
        domain_labels.append(display)

    def _draw_panel(ax, trajectories, baseline, ylabel, panel_title):
        methods_here = [m for m in METHOD_ORDER if m in trajectories]
        for mi, method in enumerate(methods_here):
            y = trajectories[method]
            is_main = method == "sgn"
            c = colors.get(method, "#888")

            ax.plot(
                x[:len(y)], y,
                color=c, marker=markers.get(method, "o"),
                label=labels_map.get(method, method),
                linewidth=2.8 if is_main else 1.8,
                markersize=8 if is_main else 5,
                zorder=10 if is_main else 5,
                alpha=1.0 if is_main else 0.8,
            )

            if is_main:
                ax.fill_between(x[:len(y)], y, [min(y)*0.98]*len(y), color=c, alpha=0.06)

            offsets = [-13, 10, -13, 10]
            base_off = offsets[mi % 4]
            for i, val in enumerate(y):
                ax.annotate(
                    f"{val:.1f}", (i, val),
                    textcoords="offset points", xytext=(0, base_off),
                    ha="center", fontsize=7.5 if is_main else 6.5,
                    fontweight="bold" if is_main else "normal", color=c, alpha=0.9,
                )

        if baseline is not None:
            ax.axhline(baseline, color="#999", linestyle="--", linewidth=1.0, alpha=0.5,
                        label=f"Baseline ({baseline:.1f})")

        for i in range(1, n_stages):
            ax.axvline(i - 0.5, color="#ccc", linestyle="--", linewidth=0.8, alpha=0.6, zorder=0)

        ax.set_xticks(x)
        ax.set_xticklabels([f"S{i+1}" for i in x], fontsize=9)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=20)
        ax.legend(fontsize=9, framealpha=0.9, edgecolor="#ddd")

        ymin, ymax = ax.get_ylim()
        for i, label in enumerate(domain_labels):
            ax.text(
                i, ymax + (ymax - ymin) * 0.01, label,
                ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color="#555",
            )

    _draw_panel(ax_ref, ref_trajectories, ref_baseline,
                "Reference PPL  (lower = better)", "General Knowledge Retention")
    _draw_panel(ax_dom, domain_trajectories, domain_baseline,
                "Avg Domain PPL  (lower = better)", "Domain Learning Quality")

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


# ---------------------------------------------------------------------------
# SDPO-style per-domain retention tracking
# ---------------------------------------------------------------------------

DOMAIN_COLORS = [
    "#2563EB", "#DC2626", "#059669", "#D97706",
    "#7C3AED", "#DB2777", "#0891B2", "#65A30D",
]
DOMAIN_SHORT = {
    "medical": "Medical",
    "legal": "Legal",
    "code": "Code",
    "creative_writing": "Creative",
    "math": "Math",
    "safety": "Safety",
    "finance": "Finance",
    "science": "Science",
}


def _extract_retention_matrix(result: dict, relative_to: str = "peak") -> tuple[list[str], np.ndarray]:
    """Extract per-domain retention % from a Track 1 result.

    Args:
        relative_to: "peak" = 100% is right after training (shows forgetting only).
                     "baseline" = 100% is pretrained model (shows learning + forgetting).

    Returns (domain_names, score_pct) where score_pct[d][s] is the score
    of domain d at stage s (NaN if domain hasn't been trained yet).
    """
    stages = result["stage_results"]
    domains = [s["domain"] for s in stages]
    baseline_ppls = result.get("baseline_ppls", {})
    n = len(domains)
    matrix = np.full((n, n), np.nan)

    for si, stage in enumerate(stages):
        for di, domain in enumerate(domains):
            if domain in stage["ppls"] and di <= si:
                matrix[di, si] = stage["ppls"][domain]

    scores = np.full_like(matrix, np.nan)
    for di in range(n):
        domain = domains[di]
        if relative_to == "baseline":
            ref_ppl = baseline_ppls.get(domain, np.nan)
        else:
            ref_ppl = matrix[di, di]
        if np.isnan(ref_ppl) or ref_ppl <= 0:
            continue
        for si in range(di, n):
            if not np.isnan(matrix[di, si]) and matrix[di, si] > 0:
                scores[di, si] = 100.0 * ref_ppl / matrix[di, si]

    return domains, scores


def plot_combined_retention(
    results: dict[str, dict],
    title: str = "Knowledge Retention Across Sequential Post-Training",
    subtitle: str | None = None,
    relative_to: str = "peak",
    mode: str = "score",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Single clean figure: one shaded band per method.

    mode="score": retention or baseline percentage (higher = better).
    mode="ppl": average raw PPL across trained domains (lower = better).
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.12,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })

    colors = {"sgn": "#3674B8", "vanilla": "#D4654A", "ewc": "#E8A54D", "lora": "#7BB573"}
    labels = {"sgn": "SGN (Ours)", "vanilla": "Vanilla FT", "ewc": "EWC", "lora": "LoRA"}
    methods = [m for m in ["sgn", "vanilla", "ewc", "lora"] if m in results]

    use_ppl = mode == "ppl"
    all_domains = None
    method_stats = {}
    baseline_avg_ppl = None

    for method in methods:
        if use_ppl:
            stages = results[method]["stage_results"]
            doms = [s["domain"] for s in stages]
            baselines = results[method].get("baseline_ppls", {})
            if all_domains is None:
                all_domains = doms
                baseline_avg_ppl = np.mean(list(baselines.values())) if baselines else None
            n = len(doms)
            avgs, mins, maxs = [], [], []
            for si in range(n):
                vals = [stages[si]["ppls"].get(doms[di]) for di in range(si + 1)
                        if doms[di] in stages[si]["ppls"]]
                vals = [v for v in vals if v is not None]
                if vals:
                    avgs.append(np.mean(vals))
                    mins.append(np.min(vals))
                    maxs.append(np.max(vals))
                else:
                    avgs.append(np.nan)
                    mins.append(np.nan)
                    maxs.append(np.nan)
            method_stats[method] = (avgs, mins, maxs)
        else:
            domains, scores = _extract_retention_matrix(results[method], relative_to=relative_to)
            if all_domains is None:
                all_domains = domains
            n = len(domains)
            avgs, mins, maxs = [], [], []
            for si in range(n):
                vals = [scores[di, si] for di in range(si + 1)
                        if not np.isnan(scores[di, si])]
                if vals:
                    avgs.append(np.mean(vals))
                    mins.append(np.min(vals))
                    maxs.append(np.max(vals))
                else:
                    avgs.append(np.nan)
                    mins.append(np.nan)
                    maxs.append(np.nan)
            method_stats[method] = (avgs, mins, maxs)

    n_stages = len(all_domains)
    fig, ax = plt.subplots(figsize=(max(12, n_stages * 1.5), 7))
    x = list(range(n_stages))

    for method in methods:
        avgs, mins, maxs = method_stats[method]
        c = colors.get(method, "#888")
        lbl = labels.get(method, method)
        is_main = method == "sgn"
        n_pts = len(avgs)
        mx = x[:n_pts]

        ax.fill_between(mx, mins, maxs, color=c,
                         alpha=0.15 if is_main else 0.10, zorder=4 if is_main else 2)
        ax.plot(mx, avgs, color=c,
                linewidth=3.0 if is_main else 2.0,
                marker="o", markersize=7 if is_main else 5,
                label=lbl, zorder=10 if is_main else 6,
                alpha=1.0 if is_main else 0.85)

        fmt = "{:.1f}" if use_ppl else "{:.1f}%"
        for i, val in enumerate(avgs):
            if np.isnan(val):
                continue
            off = 12 if (use_ppl and is_main) else (-15 if is_main else 12)
            ax.annotate(fmt.format(val), (i, val),
                        textcoords="offset points", xytext=(0, off),
                        ha="center", fontsize=8.5 if is_main else 7,
                        fontweight="bold" if is_main else "normal",
                        color=c, alpha=0.9)

    if use_ppl:
        if baseline_avg_ppl:
            ax.axhline(baseline_avg_ppl, color="#999", linestyle="--", linewidth=1, alpha=0.4,
                        label=f"Pretrained avg ({baseline_avg_ppl:.1f})")
        ax.invert_yaxis()
        ax.set_ylabel("Avg Perplexity on Trained Domains\n(lower = better, y-axis inverted)", fontsize=12, labelpad=8)
    else:
        bl_label = "No forgetting (100%)" if relative_to == "peak" else "Pretrained baseline (100%)"
        ax.axhline(100, color="#999", linestyle="--", linewidth=1, alpha=0.4, label=bl_label)
        ax.set_ylabel("Knowledge Retention %  (higher = better)" if relative_to == "peak"
                       else "Domain Accuracy vs Pretrained %  (higher = better)", fontsize=12, labelpad=8)

    for i in range(1, n_stages):
        ax.axvline(i - 0.5, color="#eee", linestyle="-", linewidth=0.6, alpha=0.5)

    stage_labels = [DOMAIN_SHORT.get(d, d) for d in all_domains]
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, rotation=30, ha="right", fontsize=10.5)
    ax.set_xlabel("Post-Training Stage", fontsize=12, labelpad=8)

    title_parts = [title]
    if subtitle:
        title_parts.append(subtitle)
    ax.set_title("\n".join(title_parts), fontsize=14, fontweight="bold", pad=14, linespacing=1.4)

    ax.legend(fontsize=10, loc="best", framealpha=0.92, edgecolor="#ddd", fancybox=True)

    if not use_ppl:
        ymin = min(v[1][i] for v in method_stats.values() for i in range(len(v[1])) if not np.isnan(v[1][i]))
        ax.set_ylim(bottom=max(0, ymin - 5), top=105)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


def plot_domain_retention_panels(
    results: dict[str, dict],
    title: str = "Domain Knowledge Across Sequential Post-Training",
    relative_to: str = "baseline",
    mode: str = "score",
    ppl_range: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Waterfall figure with side-by-side panels per method.

    mode="score" uses percentage scores (baseline or peak relative).
    mode="ppl" shows raw perplexity values (lower = better, log scale).
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.12,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })

    method_colors = {
        "sgn": "#3674B8", "vanilla": "#D4654A",
        "ewc": "#E8A54D", "lora": "#7BB573",
    }
    method_labels = {
        "sgn": "SGN (Ours)", "vanilla": "Vanilla FT",
        "ewc": "EWC", "lora": "LoRA",
    }

    methods = [m for m in ["sgn", "vanilla", "ewc", "lora"] if m in results]
    n_methods = len(methods)
    all_domains = None
    use_ppl = mode == "ppl"

    if use_ppl:
        ppl_data = {}
        for method in methods:
            stages = results[method]["stage_results"]
            doms = [s["domain"] for s in stages]
            baselines = results[method].get("baseline_ppls", {})
            n_s = len(doms)
            matrix = np.full((n_s, n_s), np.nan)
            for si, stage in enumerate(stages):
                for di, domain in enumerate(doms):
                    if domain in stage["ppls"] and di <= si:
                        matrix[di, si] = stage["ppls"][domain]
            ppl_data[method] = (doms, matrix, baselines)
            if all_domains is None:
                all_domains = doms
    else:
        retention_data = {}
        for method in methods:
            domains, scores = _extract_retention_matrix(results[method], relative_to=relative_to)
            retention_data[method] = (domains, scores)
            if all_domains is None:
                all_domains = domains

    n = len(all_domains)
    fig, axes = plt.subplots(
        1, n_methods,
        figsize=(5.5 * n_methods + 1, 6.5),
        sharey=True,
    )
    if n_methods == 1:
        axes = [axes]

    stage_labels = [DOMAIN_SHORT.get(d, d) for d in all_domains]

    domain_line_colors = [
        "#2563EB", "#DC2626", "#059669", "#D97706",
        "#7C3AED", "#DB2777", "#0891B2", "#65A30D",
    ]

    for mi, method in enumerate(methods):
        ax = axes[mi]
        c = method_colors.get(method, "#888")

        if use_ppl:
            domains, matrix, baselines = ppl_data[method]

            for di in range(len(domains)):
                domain = domains[di]
                lc = domain_line_colors[di % len(domain_line_colors)]
                bl = baselines.get(domain, np.nan)
                short = DOMAIN_SHORT.get(domain, domain)

                if not np.isnan(bl):
                    ax.plot(
                        range(0, di + 1), [bl] * (di + 1),
                        color=lc, linestyle=":", linewidth=1.2, alpha=0.4,
                    )

                trained_x = list(range(di, len(domains)))
                trained_y = matrix[di, di:].tolist()
                valid = [(x, y) for x, y in zip(trained_x, trained_y) if not np.isnan(y)]
                if not valid:
                    continue
                xs, ys = zip(*valid)

                if not np.isnan(bl) and len(xs) > 0:
                    ax.plot([di, di], [bl, ys[0]], color=lc,
                            linestyle="-", linewidth=1.5, alpha=0.5)

                ax.plot(xs, ys, color=lc, linewidth=2.0, alpha=0.85,
                        marker="o", markersize=4, zorder=6)

                ax.annotate(
                    f"{short} {ys[-1]:.1f}",
                    (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(5, 0),
                    fontsize=6.5, color=lc, alpha=0.85, va="center",
                    fontweight="bold",
                )

            if ppl_range:
                ax.set_ylim(ppl_range[1], ppl_range[0])
                step = max(1, round((ppl_range[1] - ppl_range[0]) / 10))
                ticks = list(range(int(ppl_range[0]), int(ppl_range[1]) + 1, step))
                ax.set_yticks(ticks)
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
            else:
                ax.set_yscale("log")
                ax.invert_yaxis()
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
                ax.yaxis.set_minor_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
                ax.yaxis.set_major_locator(ticker.FixedLocator([1, 2, 3, 5, 10, 15, 20, 30, 50]))
                ax.yaxis.set_minor_locator(ticker.NullLocator())
            ax.tick_params(axis="y", which="major", labelsize=9)
            ax.tick_params(axis="y", which="minor", labelsize=7)
        else:
            domains, scores = retention_data[method]
            for di in range(len(domains)):
                lc = domain_line_colors[di % len(domain_line_colors)]
                short = DOMAIN_SHORT.get(domains[di], domains[di])

                ax.plot(range(0, di + 1), [100] * (di + 1),
                        color=lc, linestyle=":", linewidth=1.2, alpha=0.4)

                trained_x = list(range(di, len(domains)))
                trained_y = scores[di, di:].tolist()
                valid = [(x, y) for x, y in zip(trained_x, trained_y) if not np.isnan(y)]
                if not valid:
                    continue
                xs, ys = zip(*valid)

                ax.plot(xs, ys, color=lc, linewidth=2.0, alpha=0.85,
                        marker="o", markersize=4, zorder=6)
                ax.annotate(
                    f"{short} {ys[-1]:.0f}%",
                    (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(5, 0),
                    fontsize=6.5, color=lc, alpha=0.85, va="center",
                    fontweight="bold",
                )

        for i in range(1, n):
            ax.axvline(i - 0.5, color="#eee", linestyle="-", linewidth=0.5, alpha=0.6)

        ax.set_xticks(range(n))
        ax.set_xticklabels(stage_labels, rotation=40, ha="right", fontsize=9)

        label = method_labels.get(method, method)
        ax.set_title(label, fontsize=13, fontweight="bold", color=c, pad=10)

        if mi == 0:
            if use_ppl:
                ax.set_ylabel("Perplexity  (lower = better)\n← dotted = baseline, solid = after training",
                              fontsize=10, labelpad=6)
            else:
                ax.set_ylabel("Domain Score %\n← dotted = baseline, solid = after training",
                              fontsize=10, labelpad=6)

        ax.tick_params(axis="y", labelsize=9)

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


def plot_avg_retention_comparison(
    results: dict[str, dict],
    title: str = "Average Domain Accuracy Across Sequential Post-Training",
    subtitle: str | None = None,
    relative_to: str = "baseline",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """SDPO-style single plot: one line per method showing average score %
    across all domains trained so far.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.12,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })

    methods = [m for m in ["sgn", "vanilla", "ewc", "lora"] if m in results]

    all_domains = None
    method_avg_retention = {}
    for method in methods:
        domains, scores = _extract_retention_matrix(results[method], relative_to=relative_to)
        if all_domains is None:
            all_domains = domains
        n = len(domains)

        avg_ret = []
        for si in range(n):
            vals = [scores[di, si] for di in range(si + 1)
                    if not np.isnan(scores[di, si])]
            if vals:
                avg_ret.append(np.mean(vals))
            else:
                avg_ret.append(np.nan)
        method_avg_retention[method] = avg_ret

    n_stages = len(all_domains)
    fig, ax = plt.subplots(figsize=(max(12, n_stages * 1.4), 7))
    x = list(range(n_stages))

    colors = {"sgn": "#3674B8", "vanilla": "#D4654A", "ewc": "#E8A54D", "lora": "#7BB573"}
    labels = {"sgn": "SGN (Ours)", "vanilla": "Vanilla FT", "ewc": "EWC", "lora": "LoRA"}
    markers = {"sgn": "o", "vanilla": "s", "ewc": "D", "lora": "^"}

    for method in methods:
        y = method_avg_retention[method]
        is_main = method == "sgn"
        c = colors.get(method, "#888")

        ax.plot(
            x[:len(y)], y,
            color=c, marker=markers.get(method, "o"),
            label=labels.get(method, method),
            linewidth=2.8 if is_main else 1.8,
            markersize=8 if is_main else 5,
            zorder=10 if is_main else 5,
            alpha=1.0 if is_main else 0.8,
        )

        if is_main:
            ax.fill_between(x[:len(y)], y, [min(y) * 0.98] * len(y), color=c, alpha=0.06)

        for i, val in enumerate(y):
            if np.isnan(val):
                continue
            off = -14 if is_main else 10
            ax.annotate(
                f"{val:.1f}%", (i, val),
                textcoords="offset points", xytext=(0, off),
                ha="center", fontsize=8 if is_main else 7,
                fontweight="bold" if is_main else "normal",
                color=c, alpha=0.9,
            )

    is_baseline = relative_to == "baseline"
    bl_label = "Pretrained baseline (100%)" if is_baseline else "No forgetting (100%)"
    ax.axhline(100, color="#999", linestyle="--", linewidth=1, alpha=0.4, label=bl_label)

    for i in range(1, n_stages):
        ax.axvline(i - 0.5, color="#ddd", linestyle="--", linewidth=0.6, alpha=0.5)

    stage_labels = [DOMAIN_SHORT.get(d, d) for d in all_domains]
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, rotation=35, ha="right", fontsize=10)

    ylabel = "Avg Domain Accuracy vs Pretrained %" if relative_to == "baseline" else "Avg Knowledge Retention %"
    ax.set_ylabel(f"{ylabel}  (higher = better)", fontsize=12, labelpad=8)
    ax.set_xlabel("Post-Training Stage", fontsize=12, labelpad=8)

    title_parts = [title]
    if subtitle:
        title_parts.append(subtitle)
    ax.set_title("\n".join(title_parts), fontsize=14, fontweight="bold", pad=14, linespacing=1.4)

    ax.legend(fontsize=10, loc="lower left", framealpha=0.9, edgecolor="#ddd", fancybox=True)
    ax.set_ylim(bottom=max(0, ax.get_ylim()[0] - 5))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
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
