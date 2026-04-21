"""Generate publication-quality figures for the Gemma 3 27B LoRA comparison.

Compares all continual learning methods across 8 sequential domain fine-tuning stages.

Usage:
    cd "/Users/aayush/coding/Neuroplasticity " && python scripts/make_lora_27b_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

RESULTS_DIR = Path("outputs/lora_27b")
FIGURES_DIR = Path("outputs/figures/lora_27b")

DOMAIN_SHORT = {
    "medical": "Med", "legal": "Legal", "code": "Code",
    "creative_writing": "Creative", "math": "Math",
    "safety": "Safety", "finance": "Finance", "science": "Science",
}

METHOD_META = {
    "lora_merge_sgn":  {"label": "SGN+LoRA (merge)",   "color": "#2ca02c", "ls": "-",  "zorder": 12, "lw": 3.0, "ms": 8},
    "lora_sgn":        {"label": "SGN+LoRA",            "color": "#98df8a", "ls": "--", "zorder": 11, "lw": 2.2, "ms": 6},
    "olora":           {"label": "O-LoRA",              "color": "#9467bd", "ls": "-",  "zorder": 8,  "lw": 2.0, "ms": 5},
    "olora_merge":     {"label": "O-LoRA (merge)",      "color": "#c5b0d5", "ls": "--", "zorder": 7,  "lw": 2.0, "ms": 5},
    "oplora":          {"label": "OPLoRA",              "color": "#17becf", "ls": "-",  "zorder": 8,  "lw": 2.0, "ms": 5},
    "oplora_merge":    {"label": "OPLoRA (merge)",      "color": "#9edae5", "ls": "--", "zorder": 7,  "lw": 2.0, "ms": 5},
    "inflora_merge":   {"label": "InfLoRA (merge)",     "color": "#e377c2", "ls": "-",  "zorder": 8,  "lw": 2.0, "ms": 5},
    "lora_ewc":        {"label": "EWC+LoRA",            "color": "#1f77b4", "ls": "-",  "zorder": 6,  "lw": 1.8, "ms": 5},
    "lora_merge_ewc":  {"label": "EWC+LoRA (merge)",    "color": "#aec7e8", "ls": "--", "zorder": 5,  "lw": 1.8, "ms": 5},
    "lora_vanilla":    {"label": "LoRA (vanilla)",      "color": "#d62728", "ls": "-",  "zorder": 4,  "lw": 1.8, "ms": 5},
    "lora_merge":      {"label": "LoRA (merge)",        "color": "#ff9896", "ls": "--", "zorder": 3,  "lw": 1.8, "ms": 5},
}

DISPLAY_ORDER = [
    "lora_merge_sgn", "lora_sgn",
    "oplora", "oplora_merge",
    "inflora_merge",
    "olora", "olora_merge",
    "lora_ewc", "lora_merge_ewc",
    "lora_vanilla", "lora_merge",
]


def _setup_style():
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


def load_all_results() -> dict[str, dict]:
    results = {}
    for f in sorted(RESULTS_DIR.glob("*.json")):
        method = f.stem
        with open(f) as fp:
            results[method] = json.load(fp)
    return results


def _get_stages_and_baselines(results: dict) -> tuple[list[str], dict[str, float], float]:
    """Extract common domain list, baseline PPLs, and ref baseline from any result."""
    for r in results.values():
        stages = [s["domain"] for s in r["stage_results"]]
        baselines = r.get("baseline_ppls", {})
        ref_bl = r.get("ref_baseline_ppl", 0)
        return stages, baselines, ref_bl
    return [], {}, 0


def _compute_avg_domain_ppl(result: dict, domains: list[str]) -> tuple[list[float], list[float], list[float]]:
    """Compute avg/min/max PPL across trained domains at each stage."""
    stages = result["stage_results"]
    avgs, mins, maxs = [], [], []
    for si, s in enumerate(stages):
        trained_doms = domains[:si+1]
        vals = [s["ppls"][d] for d in trained_doms if d in s["ppls"]]
        if vals:
            avgs.append(np.mean(vals))
            mins.append(np.min(vals))
            maxs.append(np.max(vals))
        else:
            avgs.append(np.nan); mins.append(np.nan); maxs.append(np.nan)
    return avgs, mins, maxs


def _compute_retention(result: dict, domains: list[str]) -> tuple[list[float], list[float], list[float]]:
    """Compute avg/min/max retention % (relative to peak) across trained domains."""
    stages = result["stage_results"]
    baselines = result.get("baseline_ppls", {})
    peak_ppls = {}

    avgs, mins, maxs = [], [], []
    for si, s in enumerate(stages):
        dom = domains[si]
        if dom in s["ppls"]:
            peak_ppls[dom] = s["ppls"][dom]

        vals = []
        for di in range(si + 1):
            d = domains[di]
            if d in s["ppls"] and d in peak_ppls:
                peak = peak_ppls[d]
                bl = baselines.get(d, peak * 2)
                improvement_peak = bl - peak
                improvement_now = bl - s["ppls"][d]
                if improvement_peak > 0:
                    vals.append(100.0 * improvement_now / improvement_peak)
                else:
                    vals.append(100.0)

        if vals:
            avgs.append(np.mean(vals))
            mins.append(np.min(vals))
            maxs.append(np.max(vals))
        else:
            avgs.append(np.nan); mins.append(np.nan); maxs.append(np.nan)

    return avgs, mins, maxs


# ───────────────────────────────────────────────────────────────
# Figure 1: Combined avg PPL (shaded bands)
# ───────────────────────────────────────────────────────────────

def plot_combined_ppl(results: dict, domains: list[str], baselines: dict,
                      save_path: Path | None = None) -> plt.Figure:
    _setup_style()
    fig, ax = plt.subplots(figsize=(14, 7.5))
    x_full = list(range(len(domains)))

    baseline_avg = np.mean(list(baselines.values())) if baselines else None

    for method in DISPLAY_ORDER:
        if method not in results:
            continue
        meta = METHOD_META[method]
        avgs, mins, maxs = _compute_avg_domain_ppl(results[method], domains)
        n = len(avgs)
        mx = x_full[:n]

        ax.fill_between(mx, mins, maxs, color=meta["color"], alpha=0.08, zorder=meta["zorder"]-1)
        ax.plot(mx, avgs, color=meta["color"], linewidth=meta["lw"], linestyle=meta["ls"],
                marker="o", markersize=meta["ms"], label=meta["label"],
                zorder=meta["zorder"], alpha=0.95)

        ax.annotate(f'{avgs[-1]:.1f}', (mx[-1], avgs[-1]),
                    textcoords="offset points", xytext=(8, 0),
                    ha="left", fontsize=8, color=meta["color"], fontweight="bold")

    if baseline_avg:
        ax.axhline(baseline_avg, color="#999", linestyle="--", linewidth=1, alpha=0.4,
                   label=f"Pretrained avg ({baseline_avg:.1f})")

    ax.invert_yaxis()
    stage_labels = [DOMAIN_SHORT.get(d, d) for d in domains]
    ax.set_xticks(x_full)
    ax.set_xticklabels(stage_labels, rotation=30, ha="right", fontsize=10.5)
    ax.set_xlabel("Post-Training Stage", fontsize=12, labelpad=8)
    ax.set_ylabel("Avg Perplexity on Trained Domains\n(lower = better, y-axis inverted)", fontsize=12, labelpad=8)

    ax.set_title("Gemma 3 27B LoRA: Average Domain PPL Across 8 Stages\n"
                 "Shaded bands = min/max across domains, lines = average",
                 fontsize=14, fontweight="bold", pad=14, linespacing=1.4)

    ax.legend(fontsize=9, loc="best", framealpha=0.92, edgecolor="#ddd",
              fancybox=True, ncol=2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


# ───────────────────────────────────────────────────────────────
# Figure 2: Combined retention % (shaded bands)
# ───────────────────────────────────────────────────────────────

def plot_combined_retention(results: dict, domains: list[str],
                            save_path: Path | None = None) -> plt.Figure:
    _setup_style()
    fig, ax = plt.subplots(figsize=(14, 7.5))
    x_full = list(range(len(domains)))

    for method in DISPLAY_ORDER:
        if method not in results:
            continue
        meta = METHOD_META[method]
        avgs, mins, maxs = _compute_retention(results[method], domains)
        n = len(avgs)
        mx = x_full[:n]

        ax.fill_between(mx, mins, maxs, color=meta["color"], alpha=0.08, zorder=meta["zorder"]-1)
        ax.plot(mx, avgs, color=meta["color"], linewidth=meta["lw"], linestyle=meta["ls"],
                marker="o", markersize=meta["ms"], label=meta["label"],
                zorder=meta["zorder"], alpha=0.95)

        ax.annotate(f'{avgs[-1]:.1f}%', (mx[-1], avgs[-1]),
                    textcoords="offset points", xytext=(8, 0),
                    ha="left", fontsize=8, color=meta["color"], fontweight="bold")

    ax.axhline(100, color="#999", linestyle="--", linewidth=1, alpha=0.4, label="No forgetting (100%)")

    stage_labels = [DOMAIN_SHORT.get(d, d) for d in domains]
    ax.set_xticks(x_full)
    ax.set_xticklabels(stage_labels, rotation=30, ha="right", fontsize=10.5)
    ax.set_xlabel("Post-Training Stage", fontsize=12, labelpad=8)
    ax.set_ylabel("Knowledge Retention %  (higher = better)", fontsize=12, labelpad=8)

    all_mins = []
    for method in DISPLAY_ORDER:
        if method not in results:
            continue
        _, mins, _ = _compute_retention(results[method], domains)
        all_mins.extend([m for m in mins if not np.isnan(m)])
    ybot = max(0, min(all_mins) - 10) if all_mins else 0
    ax.set_ylim(bottom=ybot, top=115)

    ax.set_title("Gemma 3 27B LoRA: Knowledge Retention Across 8 Stages\n"
                 "100% = performance right after training each domain (higher = less forgetting)",
                 fontsize=14, fontweight="bold", pad=14, linespacing=1.4)

    ax.legend(fontsize=9, loc="best", framealpha=0.92, edgecolor="#ddd",
              fancybox=True, ncol=2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


# ───────────────────────────────────────────────────────────────
# Figure 3: Reference PPL trajectory
# ───────────────────────────────────────────────────────────────

def plot_ref_ppl_trajectory(results: dict, domains: list[str], ref_baseline: float,
                            save_path: Path | None = None) -> plt.Figure:
    _setup_style()
    fig, ax = plt.subplots(figsize=(14, 7))
    x_full = list(range(len(domains)))

    for method in DISPLAY_ORDER:
        if method not in results:
            continue
        meta = METHOD_META[method]
        rppl = results[method].get("ref_ppls", [])
        n = len(rppl)
        mx = x_full[:n]

        ax.plot(mx, rppl, color=meta["color"], linewidth=meta["lw"], linestyle=meta["ls"],
                marker="o", markersize=meta["ms"], label=meta["label"],
                zorder=meta["zorder"], alpha=0.95)

        ax.annotate(f'{rppl[-1]:.2f}', (mx[-1], rppl[-1]),
                    textcoords="offset points", xytext=(8, 0),
                    ha="left", fontsize=8, color=meta["color"], fontweight="bold")

    if ref_baseline:
        ax.axhline(ref_baseline, color="#999", linestyle="--", linewidth=1, alpha=0.5,
                   label=f"Pretrained ({ref_baseline:.2f})")

    stage_labels = [DOMAIN_SHORT.get(d, d) for d in domains]
    ax.set_xticks(x_full)
    ax.set_xticklabels(stage_labels, rotation=30, ha="right", fontsize=10.5)
    ax.set_xlabel("Post-Training Stage", fontsize=12, labelpad=8)
    ax.set_ylabel("Reference Perplexity (lower = better general knowledge)", fontsize=12, labelpad=8)

    ax.set_title("Gemma 3 27B LoRA: General Knowledge (Reference PPL) Across 8 Stages\n"
                 "Lower = better retention of pretrained capabilities",
                 fontsize=14, fontweight="bold", pad=14, linespacing=1.4)

    ax.legend(fontsize=9, loc="best", framealpha=0.92, edgecolor="#ddd",
              fancybox=True, ncol=2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


# ───────────────────────────────────────────────────────────────
# Figure 4: Final summary bar chart
# ───────────────────────────────────────────────────────────────

def plot_summary_bars(results: dict, domains: list[str], ref_baseline: float,
                      save_path: Path | None = None) -> plt.Figure:
    _setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    methods_present = [m for m in DISPLAY_ORDER if m in results]

    # Panel 1: Final avg domain PPL
    ax = axes[0]
    final_ppls = []
    for method in methods_present:
        avgs, _, _ = _compute_avg_domain_ppl(results[method], domains)
        final_ppls.append(avgs[-1])

    colors = [METHOD_META[m]["color"] for m in methods_present]
    labels = [METHOD_META[m]["label"] for m in methods_present]
    y_pos = range(len(methods_present))

    ax.barh(y_pos, final_ppls, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Avg Domain PPL (lower = better)", fontsize=10)
    ax.set_title("Final Avg Domain PPL", fontsize=12, fontweight="bold")
    for i, v in enumerate(final_ppls):
        ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=8, fontweight="bold")
    ax.invert_yaxis()

    # Panel 2: Final avg retention %
    ax = axes[1]
    final_rets = []
    for method in methods_present:
        avgs, _, _ = _compute_retention(results[method], domains)
        final_rets.append(avgs[-1])

    ax.barh(y_pos, final_rets, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Avg Retention % (higher = less forgetting)", fontsize=10)
    ax.set_title("Final Avg Retention %", fontsize=12, fontweight="bold")
    ax.axvline(100, color="#999", linestyle="--", linewidth=1, alpha=0.4)
    for i, v in enumerate(final_rets):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold")
    ax.invert_yaxis()

    # Panel 3: Final ref PPL
    ax = axes[2]
    final_refs = []
    for method in methods_present:
        rppl = results[method].get("ref_ppls", [0])
        final_refs.append(rppl[-1])

    ax.barh(y_pos, final_refs, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Reference PPL (lower = better general knowledge)", fontsize=10)
    ax.set_title("Final Reference PPL", fontsize=12, fontweight="bold")
    if ref_baseline:
        ax.axvline(ref_baseline, color="#999", linestyle="--", linewidth=1, alpha=0.4,
                   label=f"Pretrained ({ref_baseline:.1f})")
        ax.legend(fontsize=8)
    for i, v in enumerate(final_refs):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8, fontweight="bold")
    ax.invert_yaxis()

    fig.suptitle("Gemma 3 27B LoRA: Final Performance Summary",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


# ───────────────────────────────────────────────────────────────
# Figure 5: Domain PPL panels (one per method, waterfall)
# ───────────────────────────────────────────────────────────────

def plot_domain_panels(results: dict, domains: list[str], baselines: dict,
                       save_path: Path | None = None) -> plt.Figure:
    _setup_style()
    methods_present = [m for m in DISPLAY_ORDER if m in results]
    n_methods = len(methods_present)
    ncols = min(4, n_methods)
    nrows = (n_methods + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), squeeze=False)

    domain_cmap = plt.cm.Set2(np.linspace(0, 1, len(domains)))

    for idx, method in enumerate(methods_present):
        row, col = idx // ncols, idx % ncols
        ax = axes[row][col]
        meta = METHOD_META[method]
        stages = results[method]["stage_results"]
        n_stages = len(stages)

        for di, dom in enumerate(domains[:n_stages]):
            bl = baselines.get(dom, None)
            ppls_at_stages = []
            stage_xs = []

            for si in range(di, n_stages):
                if dom in stages[si]["ppls"]:
                    ppls_at_stages.append(stages[si]["ppls"][dom])
                    stage_xs.append(si)

            if not ppls_at_stages:
                continue

            c = domain_cmap[di]
            if di < n_stages:
                if bl is not None:
                    ax.plot([di, di], [bl, ppls_at_stages[0]], color=c, linewidth=1, alpha=0.4)
                    ax.plot(di, bl, "x", color=c, markersize=4, alpha=0.4)

            ax.plot(stage_xs, ppls_at_stages, color=c, linewidth=1.5,
                    marker=".", markersize=4, alpha=0.8)

            ax.annotate(f'{DOMAIN_SHORT.get(dom, dom)} {ppls_at_stages[-1]:.1f}',
                        (stage_xs[-1], ppls_at_stages[-1]),
                        textcoords="offset points", xytext=(4, 0),
                        fontsize=6, color=c, alpha=0.9)

        ax.set_title(meta["label"], fontsize=11, fontweight="bold", color=meta["color"])
        ax.set_xticks(range(len(domains)))
        ax.set_xticklabels([DOMAIN_SHORT.get(d, d) for d in domains], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("PPL", fontsize=9)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_yticks([2, 3, 5, 8, 12, 20, 30])
        ax.get_yaxis().set_major_formatter(ticker.ScalarFormatter())

    for idx in range(n_methods, nrows * ncols):
        row, col = idx // ncols, idx % ncols
        axes[row][col].set_visible(False)

    fig.suptitle("Gemma 3 27B LoRA: Per-Domain PPL Waterfall\n"
                 "Each line = one domain, starting when trained (× = pretrained baseline)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig


# ───────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────

def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results = load_all_results()
    if not results:
        print("No results found in", RESULTS_DIR)
        return

    domains, baselines, ref_baseline = _get_stages_and_baselines(results)

    print(f"Loaded {len(results)} methods: {list(results.keys())}")
    for method, r in results.items():
        n = len(r.get("stage_results", []))
        print(f"  {method:20s}: {n}/8 stages")
    print(f"Domains: {domains}")
    print(f"Ref baseline: {ref_baseline:.2f}")

    print("\nGenerating figures...")

    plot_combined_ppl(results, domains, baselines,
                      save_path=FIGURES_DIR / "combined_ppl.png")
    print("  -> combined_ppl.png")

    plot_combined_retention(results, domains,
                            save_path=FIGURES_DIR / "combined_retention.png")
    print("  -> combined_retention.png")

    plot_ref_ppl_trajectory(results, domains, ref_baseline,
                            save_path=FIGURES_DIR / "ref_ppl_trajectory.png")
    print("  -> ref_ppl_trajectory.png")

    plot_summary_bars(results, domains, ref_baseline,
                      save_path=FIGURES_DIR / "summary_bars.png")
    print("  -> summary_bars.png")

    plot_domain_panels(results, domains, baselines,
                       save_path=FIGURES_DIR / "domain_ppl_panels.png")
    print("  -> domain_ppl_panels.png")

    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
