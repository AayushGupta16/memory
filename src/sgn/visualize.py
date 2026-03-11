"""Visualization for SGN experiments.

Generates the key figures from the research brief:
  1. Retention curves (main result)
  2. Domain retention heatmap
  3. Per-domain retention panels
  4. Feature classification validation
  5. Plasticity map evolution
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

if TYPE_CHECKING:
    from .evaluate import RetentionMatrix
    from .plasticity_map import PlasticityMap


def plot_retention_curves(
    results: dict[str, list[float]],
    stage_names: list[str],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 1: Retention curves — avg accuracy vs. number of stages.

    Args:
        results: method_name → list of avg retention scores per stage
        stage_names: names of each stage
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    for method_name, retention_scores in results.items():
        ax.plot(range(1, len(retention_scores) + 1), retention_scores, marker="o", label=method_name)

    ax.set_xlabel("Number of Post-Training Stages")
    ax.set_ylabel("Average Retention (across prior domains)")
    ax.set_title("Retention Curves Across Sequential Post-Training")
    ax.set_xticks(range(1, len(stage_names) + 1))
    ax.set_xticklabels(stage_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_domain_heatmap(
    matrix: np.ndarray,
    domain_names: list[str],
    stage_names: list[str],
    title: str = "Domain Retention Heatmap",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 2: Domain retention heatmap — domains × stages."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    sns.heatmap(
        matrix.T,
        xticklabels=stage_names,
        yticklabels=domain_names,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn_r",
        ax=ax,
    )
    ax.set_xlabel("After Stage")
    ax.set_ylabel("Domain Evaluated")
    ax.set_title(title)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_per_domain_panels(
    results: dict[str, np.ndarray],
    domain_names: list[str],
    stage_names: list[str],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 3: Per-domain panels showing how each domain evolves."""
    n_domains = len(domain_names)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for domain_idx, (domain_name, ax) in enumerate(zip(domain_names, axes)):
        for method_name, matrix in results.items():
            scores = matrix[domain_idx:, domain_idx]
            stages = range(domain_idx + 1, domain_idx + 1 + len(scores))
            ax.plot(stages, scores, marker="o", label=method_name)

        ax.set_title(domain_name)
        ax.set_xlabel("Stage")
        ax.set_ylabel("Score")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for ax in axes[n_domains:]:
        ax.set_visible(False)

    plt.suptitle("Per-Domain Retention Across Stages")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_plasticity_map_evolution(
    plasticity_map: PlasticityMap,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Figure 5: How the crystallized set grows across stages."""
    stages = []
    crystallized_counts = []
    plastic_counts = []
    shared_counts = []

    cumulative_crystallized = set()
    for record in plasticity_map.stage_history:
        cumulative_crystallized.update(record.plastic_indices)
        cumulative_crystallized.update(record.crystallized_indices)

        stages.append(record.stage_name)
        crystallized_counts.append(len(cumulative_crystallized))
        plastic_counts.append(len(record.plastic_indices))
        shared_counts.append(len(record.shared_indices))

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    x = range(len(stages))
    ax.bar(x, crystallized_counts, label="Cumulative Crystallized", alpha=0.7)
    ax.bar(x, plastic_counts, bottom=crystallized_counts, label="Stage Plastic", alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=45, ha="right")
    ax.set_xlabel("Stage")
    ax.set_ylabel("Number of SAE Features")
    ax.set_title("Plasticity Map Evolution")
    ax.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
