"""Contrastive SAE feature classification.

Core of the SGN method — directly adapted from CRISP but inverted.
Instead of identifying features to suppress (unlearning), we identify
features that should be plastic (boosted LR) vs crystallized (protected).

Pipeline:
  1. Collect activations on stage data + reference data
  2. Decompose via pre-trained SAE
  3. Compute contrastive scores per feature
  4. Classify: plastic / crystallized / shared
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm import tqdm

if TYPE_CHECKING:
    from sae_lens import SAE
    from transformers import PreTrainedModel, PreTrainedTokenizer

    from .config import PlasticityConfig


class FeatureClass(Enum):
    PLASTIC = "plastic"
    CRYSTALLIZED = "crystallized"
    SHARED = "shared"


@dataclass
class FeatureClassification:
    """Result of contrastive feature classification for one stage."""

    feature_classes: np.ndarray
    contrastive_scores: np.ndarray
    stage_activations: np.ndarray
    reference_activations: np.ndarray
    plastic_indices: np.ndarray
    crystallized_indices: np.ndarray
    shared_indices: np.ndarray


def load_sae(
    release: str = "gemma-scope-2b-pt-res-canonical",
    sae_id: str = "layer_20/width_16k/canonical",
    device: str = "cpu",
):
    """Load a pre-trained SAE from Gemma Scope via SAE Lens."""
    from sae_lens import SAE

    sae = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
    return sae


def load_multi_layer_saes(
    layers: list[int] | None = None,
    release: str = "gemma-scope-2b-pt-res-canonical",
    width: str = "16k",
    device: str = "cpu",
) -> dict[int, "SAE"]:
    """Load SAEs for multiple layers. Returns {layer_idx: SAE}."""
    from sae_lens import SAE

    if layers is None:
        layers = [5, 10, 15, 20, 25]

    saes = {}
    for layer in layers:
        sae_id = f"layer_{layer}/width_{width}/canonical"
        print(f"  Loading SAE layer {layer}...")
        saes[layer] = SAE.from_pretrained(release=release, sae_id=sae_id, device=device)
    return saes


def get_sae_hook_layer(sae) -> int:
    """Extract the model layer index this SAE was trained on.

    Gemma Scope SAEs store metadata like:
      hook_name = 'blocks.20.hook_resid_post'
    """
    hook_name = sae.cfg.metadata.get("hook_name", "")
    parts = hook_name.split(".")
    for i, part in enumerate(parts):
        if part == "blocks" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                pass

    # Fallback: parse from sae_id pattern like "layer_20/..."
    sae_id = sae.cfg.metadata.get("neuronpedia_id", "")
    for segment in sae_id.split("/"):
        for sub in segment.split("-"):
            if sub.isdigit():
                return int(sub)

    raise ValueError(f"Cannot determine hook layer from SAE config: {sae.cfg.metadata}")


def collect_sae_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    sae: SAE,
    texts: list[str],
    layer_idx: int,
    max_seq_len: int = 1024,
    batch_size: int = 8,
    device: str = "cuda",
) -> np.ndarray:
    """Run texts through model, collect activations at a layer, decompose via SAE.

    HF models with output_hidden_states=True return:
      hidden_states[0] = embedding output
      hidden_states[i] = output of transformer layer i-1
    So layer 20's residual post = hidden_states[21].

    Returns mean activation per SAE feature across all non-padding tokens.
    Shape: (n_sae_features,)
    """
    model.eval()
    sae.eval()

    n_features = sae.cfg.d_sae
    feature_sums = torch.zeros(n_features, device=device, dtype=torch.float32)
    total_tokens = 0

    for i in tqdm(range(0, len(texts), batch_size), desc="Collecting activations"):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)

        # hidden_states[0]=embedding, hidden_states[k]=layer k-1 output
        hidden_states = outputs.hidden_states[layer_idx + 1]

        attention_mask = inputs["attention_mask"]
        flat_hidden = hidden_states[attention_mask.bool()]

        # SAE encode: (n_tokens, d_model) -> (n_tokens, d_sae)
        sae_features = sae.encode(flat_hidden.float()).detach()

        feature_sums += sae_features.sum(dim=0)
        total_tokens += flat_hidden.shape[0]

    mean_activations = (feature_sums / max(total_tokens, 1)).cpu().numpy()
    return mean_activations


def collect_sae_activation_frequencies(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    sae: SAE,
    texts: list[str],
    layer_idx: int,
    max_seq_len: int = 1024,
    batch_size: int = 8,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Like collect_sae_activations but also returns activation frequency.

    Returns:
        mean_activations: (n_features,) mean activation strength
        frequencies: (n_features,) fraction of tokens where feature fires (> 0)
    """
    model.eval()
    sae.eval()

    n_features = sae.cfg.d_sae
    feature_sums = torch.zeros(n_features, device=device, dtype=torch.float32)
    feature_counts = torch.zeros(n_features, device=device, dtype=torch.float32)
    total_tokens = 0

    for i in tqdm(range(0, len(texts), batch_size), desc="Collecting activations"):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)

        hidden_states = outputs.hidden_states[layer_idx + 1]
        attention_mask = inputs["attention_mask"]
        flat_hidden = hidden_states[attention_mask.bool()]

        sae_features = sae.encode(flat_hidden.float()).detach()

        feature_sums += sae_features.sum(dim=0)
        feature_counts += (sae_features > 0).float().sum(dim=0)
        total_tokens += flat_hidden.shape[0]

    mean_activations = (feature_sums / max(total_tokens, 1)).detach().cpu().numpy()
    frequencies = (feature_counts / max(total_tokens, 1)).detach().cpu().numpy()
    return mean_activations, frequencies


def collect_multi_layer_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    saes: dict[int, "SAE"],
    texts: list[str],
    max_seq_len: int = 1024,
    batch_size: int = 8,
    device: str = "cuda",
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Collect SAE activations at multiple layers in a single forward pass.

    Returns {layer_idx: (mean_activations, frequencies)} for each SAE layer.
    """
    model.eval()
    for sae in saes.values():
        sae.eval()

    layer_sums: dict[int, torch.Tensor] = {}
    layer_counts: dict[int, torch.Tensor] = {}
    for layer_idx, sae in saes.items():
        n_features = sae.cfg.d_sae
        layer_sums[layer_idx] = torch.zeros(n_features, device=device, dtype=torch.float32)
        layer_counts[layer_idx] = torch.zeros(n_features, device=device, dtype=torch.float32)

    total_tokens = 0

    for i in tqdm(range(0, len(texts), batch_size), desc="Multi-layer activations"):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)

        attention_mask = inputs["attention_mask"]
        batch_tokens = attention_mask.sum().item()
        if i == 0:
            total_tokens = 0

        for layer_idx, sae in saes.items():
            hidden_states = outputs.hidden_states[layer_idx + 1]
            flat_hidden = hidden_states[attention_mask.bool()]
            sae_features = sae.encode(flat_hidden.float()).detach()
            layer_sums[layer_idx] += sae_features.sum(dim=0)
            layer_counts[layer_idx] += (sae_features > 0).float().sum(dim=0)

        total_tokens += batch_tokens

    results = {}
    for layer_idx in saes:
        mean_acts = (layer_sums[layer_idx] / max(total_tokens, 1)).cpu().numpy()
        freqs = (layer_counts[layer_idx] / max(total_tokens, 1)).cpu().numpy()
        results[layer_idx] = (mean_acts, freqs)

    return results


def classify_features(
    stage_activations: np.ndarray,
    reference_activations: np.ndarray,
    config: PlasticityConfig,
    previously_crystallized: set[int] | None = None,
    stage_frequencies: np.ndarray | None = None,
    min_frequency: float = 0.001,
) -> FeatureClassification:
    """Classify SAE features as plastic, crystallized, or shared.

    Contrastive score = stage_act / (stage_act + ref_act + eps).
      1.0 = fires only on stage data (maximally stage-specific)
      0.0 = fires only on reference data (maximally general)
      0.5 = fires equally on both

    Features that rarely fire on either corpus are left as shared
    (they're inactive and irrelevant).
    """
    eps = 1e-8
    contrastive_scores = stage_activations / (stage_activations + reference_activations + eps)

    # Only classify features that actually fire
    active_mask = (stage_activations + reference_activations) > eps
    if stage_frequencies is not None:
        active_mask &= stage_frequencies >= min_frequency

    plastic_threshold = np.percentile(contrastive_scores[active_mask], config.plastic_percentile)
    crystallized_threshold = np.percentile(
        contrastive_scores[active_mask], config.crystallized_percentile
    )

    n_features = len(contrastive_scores)
    feature_classes = np.full(n_features, FeatureClass.SHARED.value, dtype=object)

    plastic_mask = active_mask & (contrastive_scores >= plastic_threshold)
    crystallized_mask = active_mask & (contrastive_scores <= crystallized_threshold)

    feature_classes[plastic_mask] = FeatureClass.PLASTIC.value
    feature_classes[crystallized_mask] = FeatureClass.CRYSTALLIZED.value

    # Enforce persistence: previously crystallized features stay crystallized
    if previously_crystallized:
        for idx in previously_crystallized:
            if idx < n_features:
                feature_classes[idx] = FeatureClass.CRYSTALLIZED.value
                crystallized_mask[idx] = True
                plastic_mask[idx] = False

    return FeatureClassification(
        feature_classes=feature_classes,
        contrastive_scores=contrastive_scores,
        stage_activations=stage_activations,
        reference_activations=reference_activations,
        plastic_indices=np.where(plastic_mask)[0],
        crystallized_indices=np.where(crystallized_mask)[0],
        shared_indices=np.where(~plastic_mask & ~crystallized_mask)[0],
    )
