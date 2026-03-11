"""Feature-to-weight learning rate mask construction.

Translates SAE feature classifications into per-parameter learning rate
multipliers using a compact representation:
  - dim_importance: (d_model,) vector of per-dimension multipliers from SAE decoder
  - layer_blend: per-layer float controlling how much alignment modulation to apply
  - layer_uniform: per-layer float for the uniform (non-aligned) component

The full per-element mask is computed lazily during training, never materialized
all at once. This is mathematically equivalent to the old approach because the
full-element tensors were always just broadcasts of the dim_importance vector —
no unique per-element information existed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
class LayerMaskConfig:
    """How to compute the mask for one transformer layer."""

    blend: float  # 0.0 = fully uniform, 1.0 = fully aligned with dim_importance
    uniform_scale: float  # the scalar used for the uniform component


@dataclass
class LRMask:
    """Compact LR mask representation.

    Stores:
      - dim_importance: (d_model,) per-dimension multipliers from SAE decoder
      - layers: per-layer config (blend factor + uniform scale)
      - default_scale: for non-layer params (embeddings, final norm)
      - d_model: model hidden dimension (for matching weight shapes)

    get_mask_for_param() produces the exact same tensor as the old
    full-materialization approach, but computes it lazily.
    """

    dim_importance: torch.Tensor  # (d_model,)
    layers: dict[int, LayerMaskConfig] = field(default_factory=dict)
    default_scale: float = 0.3
    d_model: int = 0

    def get_mask_for_param(self, name: str, param: torch.Tensor) -> torch.Tensor:
        """Compute the mask for a single parameter on-the-fly.

        Mathematically identical to the old full-materialization approach.
        """
        layer_idx = _extract_layer_idx(name)

        if layer_idx is not None and layer_idx in self.layers:
            cfg = self.layers[layer_idx]
            if cfg.blend > 0:
                aligned = self._expand_dim_importance(param)
                uniform = torch.full(param.shape, cfg.uniform_scale,
                                     device=param.device, dtype=param.dtype)
                return cfg.blend * aligned + (1.0 - cfg.blend) * uniform
            else:
                return torch.full(param.shape, cfg.uniform_scale,
                                  device=param.device, dtype=param.dtype)

        return torch.full(param.shape, self.default_scale,
                          device=param.device, dtype=param.dtype)

    def _expand_dim_importance(self, param: torch.Tensor) -> torch.Tensor:
        """Broadcast dim_importance to match a parameter's shape.

        This replicates the old _compute_aligned_mask logic exactly.
        """
        dim_imp = self.dim_importance.to(param.device, dtype=param.dtype)
        d_model = self.d_model

        if param.dim() == 2:
            out_dim, in_dim = param.shape
            if in_dim == d_model:
                return dim_imp.unsqueeze(0).expand(out_dim, -1)
            elif out_dim == d_model:
                return dim_imp.unsqueeze(1).expand(-1, in_dim)
            else:
                return torch.full(param.shape, dim_imp.mean().item(),
                                  device=param.device, dtype=param.dtype)
        elif param.dim() == 1 and param.shape[0] == d_model:
            return dim_imp
        else:
            return torch.full(param.shape, dim_imp.mean().item(),
                              device=param.device, dtype=param.dtype)


@dataclass
class LRMaskStats:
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
    """Compute per-residual-stream-dimension importance from SAE decoder."""
    W_dec = sae.W_dec.detach().to(device).float()
    imp = torch.tensor(feature_importance, device=device, dtype=torch.float32)

    dim_importance = (imp[:, None] * W_dec.abs()).sum(dim=0)

    d_min, d_max = dim_importance.min(), dim_importance.max()
    if d_max - d_min > 1e-8:
        dim_importance = (dim_importance - d_min) / (d_max - d_min)
    else:
        dim_importance = torch.full_like(dim_importance, 0.5)

    lr_min = min(feature_importance)
    lr_max = max(feature_importance)
    dim_importance = lr_min + dim_importance * (lr_max - lr_min)

    return dim_importance.cpu()


def build_lr_mask(
    model: PreTrainedModel,
    sae: SAE,
    classification: FeatureClassification,
    config: PlasticityConfig,
    sae_layer_idx: int,
    device: str = "cuda",
    alignment_window: int = ALIGNMENT_WINDOW,
) -> LRMask:
    """Build compact LR mask — instant, no per-element allocation.

    Matches the old full-materialization logic exactly:
      - Layers within alignment_window: blend between aligned and uniform
      - Layers outside: pure uniform with distance falloff
      - Non-layer params: default_scale
    """
    feature_importance = compute_feature_importance(classification, config)
    dim_importance = compute_dimension_importance(sae, feature_importance, device=device)

    model_layers = _get_layer_indices(model)
    n_layers = len(model_layers) if model_layers else 1

    layers = {}
    for layer_idx in model_layers:
        distance = abs(layer_idx - sae_layer_idx)
        if distance <= alignment_window:
            blend = 1.0 - (distance / (alignment_window + 1))
            layers[layer_idx] = LayerMaskConfig(blend=blend, uniform_scale=config.lr_shared)
        else:
            falloff = max(0.5, 1.0 - (distance / n_layers) * 0.3)
            layers[layer_idx] = LayerMaskConfig(blend=0.0, uniform_scale=config.lr_shared * falloff)

    return LRMask(
        dim_importance=dim_importance,
        layers=layers,
        default_scale=config.lr_shared,
        d_model=sae.cfg.d_in,
    )


def summarize_lr_mask(lr_mask: LRMask, model: PreTrainedModel | None = None) -> LRMaskStats:
    """Compute summary statistics. Samples a few params if model provided."""
    layer_means: dict[int, list[float]] = {}
    all_values = []

    if model is not None:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            layer_idx = _extract_layer_idx(name)
            with torch.no_grad():
                mask = lr_mask.get_mask_for_param(name, param)
                mean_val = mask.mean().item()
            if layer_idx is not None:
                layer_means.setdefault(layer_idx, []).append(mean_val)
            all_values.append(mean_val)

        final_layer_means = {k: float(np.mean(v)) for k, v in sorted(layer_means.items())}
    else:
        dim_vals = lr_mask.dim_importance.numpy()
        all_values = list(dim_vals)
        final_layer_means = {k: cfg.uniform_scale if cfg.blend == 0 else float(np.mean(dim_vals) * cfg.blend + cfg.uniform_scale * (1 - cfg.blend))
                            for k, cfg in sorted(lr_mask.layers.items())}

    arr = np.array(all_values) if all_values else np.array([lr_mask.default_scale])
    return LRMaskStats(
        n_params=len(all_values),
        n_elements=0,
        mean_multiplier=float(arr.mean()),
        min_multiplier=float(arr.min()),
        max_multiplier=float(arr.max()),
        layer_means=final_layer_means,
    )


def _get_layer_indices(model) -> list[int]:
    indices = set()
    for name in dict(model.named_parameters()):
        idx = _extract_layer_idx(name)
        if idx is not None:
            indices.add(idx)
    return sorted(indices)


def _extract_layer_idx(param_name: str) -> int | None:
    parts = param_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                pass
    return None
