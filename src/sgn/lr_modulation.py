"""Feature-to-weight learning rate mask construction.

Translates SAE feature classifications into per-parameter learning rate
multipliers. Uses the SAE decoder matrix to define feature directions in
activation space, then computes alignment between model weights and these
directions.

The result is a static dict of per-parameter LR multipliers, precomputed
once per stage with no per-step overhead.

Approach:
  1. Assign each SAE feature an LR multiplier based on its classification
  2. Compute a per-dimension importance vector via the SAE decoder: for each
     dimension in the residual stream, aggregate the importance of features
     that write to it (weighted by decoder magnitude)
  3. For each model weight, determine its LR mask:
     - Weights at/near the SAE layer: align with the per-dimension importance
     - Weights far from the SAE layer: smooth falloff toward lr_shared
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from sae_lens import SAE
    from transformers import PreTrainedModel

    from .config import PlasticityConfig
    from .sae_analysis import FeatureClassification


ALIGNMENT_WINDOW = 4


@dataclass
class LRMaskStats:
    """Summary statistics for a generated LR mask."""

    n_params: int
    n_elements: int
    mean_multiplier: float
    min_multiplier: float
    max_multiplier: float
    layer_means: dict[int, float]


def compute_feature_importance(
    classification: FeatureClassification,
    config: PlasticityConfig,
) -> np.ndarray:
    """Assign per-feature LR multiplier based on classification."""
    n_features = len(classification.contrastive_scores)
    importance = np.full(n_features, config.lr_shared, dtype=np.float32)
    importance[classification.plastic_indices] = config.lr_plastic
    importance[classification.crystallized_indices] = config.lr_crystallized
    return importance


def compute_dimension_importance(
    sae: SAE,
    feature_importance: np.ndarray,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute per-residual-stream-dimension importance from SAE decoder.

    Each SAE feature writes to the residual stream via its decoder direction.
    We aggregate: for each dimension d, sum |W_dec[f, d]| * importance[f].
    Then normalize to the [lr_crystallized, lr_plastic] range.

    Returns: (d_model,) tensor of per-dimension LR multipliers.
    """
    W_dec = sae.W_dec.detach().to(device).float()  # (n_features, d_model)
    imp = torch.tensor(feature_importance, device=device, dtype=torch.float32)

    # Weighted sum of decoder magnitudes per dimension
    dim_importance = (imp[:, None] * W_dec.abs()).sum(dim=0)  # (d_model,)

    # Normalize to [0, 1] then scale to LR range
    d_min, d_max = dim_importance.min(), dim_importance.max()
    if d_max - d_min > 1e-8:
        dim_importance = (dim_importance - d_min) / (d_max - d_min)
    else:
        dim_importance = torch.full_like(dim_importance, 0.5)

    lr_min = min(feature_importance)
    lr_max = max(feature_importance)
    dim_importance = lr_min + dim_importance * (lr_max - lr_min)

    return dim_importance


def build_lr_mask(
    model: PreTrainedModel,
    sae: SAE,
    classification: FeatureClassification,
    config: PlasticityConfig,
    sae_layer_idx: int,
    device: str = "cuda",
    alignment_window: int = ALIGNMENT_WINDOW,
) -> dict[str, torch.Tensor]:
    """Build per-parameter learning rate multipliers.

    Strategy:
      - Layers within `alignment_window` of the SAE layer get alignment-based
        masks (scaled by distance from SAE layer)
      - Layers outside the window get uniform lr_shared with distance falloff
      - Non-layer params (embeddings, final norm) get lr_shared

    Returns dict mapping param names to multiplier tensors (same shape as param).
    All tensors are on CPU for storage efficiency.
    """
    feature_importance = compute_feature_importance(classification, config)
    dim_importance = compute_dimension_importance(sae, feature_importance, device=device)

    model_layers = _get_layer_indices(model)
    n_layers = len(model_layers) if model_layers else 1

    lr_masks = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        layer_idx = _extract_layer_idx(name)

        if layer_idx is not None:
            distance = abs(layer_idx - sae_layer_idx)

            if distance <= alignment_window:
                # Blend between full alignment mask and uniform lr_shared
                blend = 1.0 - (distance / (alignment_window + 1))
                aligned = _compute_aligned_mask(param, dim_importance, config.lr_shared)
                uniform = torch.full_like(aligned, config.lr_shared)
                mask = blend * aligned + (1.0 - blend) * uniform
            else:
                # Far from SAE layer: use lr_shared with gentle distance falloff
                falloff = max(0.5, 1.0 - (distance / n_layers) * 0.3)
                mask = torch.full(param.shape, config.lr_shared * falloff, dtype=torch.float32)
        else:
            mask = torch.full(param.shape, config.lr_shared, dtype=torch.float32)

        lr_masks[name] = mask.cpu()

    return lr_masks


def summarize_lr_mask(lr_masks: dict[str, torch.Tensor]) -> LRMaskStats:
    """Compute summary statistics for an LR mask."""
    all_values = []
    layer_values: dict[int, list[float]] = {}

    for name, mask in lr_masks.items():
        flat = mask.flatten().tolist()
        all_values.extend(flat)
        layer_idx = _extract_layer_idx(name)
        if layer_idx is not None:
            layer_values.setdefault(layer_idx, []).extend(flat)

    all_arr = np.array(all_values)
    layer_means = {k: float(np.mean(v)) for k, v in sorted(layer_values.items())}

    return LRMaskStats(
        n_params=len(lr_masks),
        n_elements=len(all_values),
        mean_multiplier=float(all_arr.mean()),
        min_multiplier=float(all_arr.min()),
        max_multiplier=float(all_arr.max()),
        layer_means=layer_means,
    )


def _compute_aligned_mask(
    param: torch.Tensor,
    dim_importance: torch.Tensor,
    default_lr: float,
) -> torch.Tensor:
    """Compute LR mask for a parameter aligned with residual stream dimensions.

    Weight matrices that read from or write to the residual stream get
    per-column or per-row importance from dim_importance. Other params
    get the mean importance.
    """
    d_model = dim_importance.shape[0]
    device = dim_importance.device

    if param.dim() == 2:
        out_dim, in_dim = param.shape
        if in_dim == d_model:
            mask = dim_importance.unsqueeze(0).expand(out_dim, -1)
        elif out_dim == d_model:
            mask = dim_importance.unsqueeze(1).expand(-1, in_dim)
        else:
            mask = torch.full((out_dim, in_dim), dim_importance.mean().item(),
                              device=device, dtype=torch.float32)
    elif param.dim() == 1:
        if param.shape[0] == d_model:
            mask = dim_importance.clone()
        else:
            mask = torch.full(param.shape, dim_importance.mean().item(),
                              device=device, dtype=torch.float32)
    else:
        mask = torch.full(param.shape, dim_importance.mean().item(),
                          device=device, dtype=torch.float32)

    return mask


def _get_layer_indices(model) -> list[int]:
    indices = set()
    for name in dict(model.named_parameters()):
        idx = _extract_layer_idx(name)
        if idx is not None:
            indices.add(idx)
    return sorted(indices)


def _extract_layer_idx(param_name: str) -> int | None:
    """Extract layer index from parameter name like 'model.layers.20.mlp.gate_proj.weight'."""
    parts = param_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                pass
    return None
