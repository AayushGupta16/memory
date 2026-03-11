"""Feature-to-weight learning rate mask construction.

Translates SAE feature classifications into per-parameter learning rate
multipliers. Uses the SAE decoder matrix to define feature directions in
activation space, then computes alignment between model weights and these
directions.

The result is a static dict of per-parameter LR multipliers, precomputed
once per stage with no per-step overhead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import numpy as np
from tqdm import tqdm

if TYPE_CHECKING:
    from sae_lens import SAE
    from transformers import PreTrainedModel

    from .config import PlasticityConfig
    from .sae_analysis import FeatureClassification


def compute_feature_importance(
    classification: FeatureClassification,
    config: PlasticityConfig,
) -> np.ndarray:
    """Compute per-feature LR multiplier based on classification.

    Returns array of shape (n_features,) with values:
      - plastic features:      config.lr_plastic      (default 1.0)
      - crystallized features:  config.lr_crystallized  (default 0.01)
      - shared features:        config.lr_shared        (default 0.1)
    """
    n_features = len(classification.contrastive_scores)
    importance = np.full(n_features, config.lr_shared)
    importance[classification.plastic_indices] = config.lr_plastic
    importance[classification.crystallized_indices] = config.lr_crystallized
    return importance


def build_lr_mask(
    model: PreTrainedModel,
    sae: SAE,
    classification: FeatureClassification,
    config: PlasticityConfig,
    sae_layer_idx: int,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Build per-parameter learning rate multipliers from SAE feature classifications.

    For weight matrices at the SAE layer: compute alignment with SAE decoder
    directions weighted by feature importance.

    For weights at other layers: apply a distance-based falloff from the SAE
    layer, blending toward a uniform moderate LR.

    Returns a dict mapping parameter names to LR multiplier tensors (same shape
    as each parameter).
    """
    feature_importance = compute_feature_importance(classification, config)
    feature_importance_t = torch.tensor(feature_importance, device=device, dtype=torch.float32)

    W_dec = sae.W_dec.detach().to(device)  # (n_features, d_model)

    importance_weighted_directions = feature_importance_t[:, None] * W_dec  # (n_features, d_model)
    direction_importance = importance_weighted_directions.abs().mean(dim=0)  # (d_model,)

    direction_importance = direction_importance / (direction_importance.max() + 1e-8)

    lr_masks = {}
    model_layers = _get_layer_indices(model)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        layer_idx = _extract_layer_idx(name)

        if layer_idx is not None and layer_idx == sae_layer_idx:
            mask = _compute_aligned_mask(param, direction_importance)
        elif layer_idx is not None:
            distance = abs(layer_idx - sae_layer_idx)
            max_distance = max(len(model_layers), 1)
            falloff = 1.0 - (distance / max_distance) * 0.5
            base_mask = torch.full_like(param, config.lr_shared, dtype=torch.float32)
            mask = base_mask * falloff
        else:
            mask = torch.full_like(param, config.lr_shared, dtype=torch.float32)

        lr_masks[name] = mask.cpu()

    return lr_masks


def _compute_aligned_mask(
    param: torch.Tensor,
    direction_importance: torch.Tensor,
) -> torch.Tensor:
    """Compute LR mask for a parameter based on alignment with feature directions.

    For a weight matrix of shape (out, in), compute how much each row/column
    aligns with the importance-weighted directions.
    """
    if param.dim() == 2:
        out_dim, in_dim = param.shape
        d_model = direction_importance.shape[0]

        if in_dim == d_model:
            mask = direction_importance.unsqueeze(0).expand(out_dim, -1)
        elif out_dim == d_model:
            mask = direction_importance.unsqueeze(1).expand(-1, in_dim)
        else:
            mask = torch.full_like(param, direction_importance.mean().item(), dtype=torch.float32)
    elif param.dim() == 1:
        d_model = direction_importance.shape[0]
        if param.shape[0] == d_model:
            mask = direction_importance
        else:
            mask = torch.full_like(param, direction_importance.mean().item(), dtype=torch.float32)
    else:
        mask = torch.full_like(param, direction_importance.mean().item(), dtype=torch.float32)

    return mask


def _get_layer_indices(model: PreTrainedModel) -> list[int]:
    """Extract all transformer layer indices from model."""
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
