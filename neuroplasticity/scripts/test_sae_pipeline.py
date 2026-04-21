"""End-to-end test of the SAE contrastive analysis pipeline.

Tests the full flow: load model + SAE, collect activations on medical
domain vs reference, classify features, and print summary stats.

Usage:
    # On Modal (fast, GPU):
    uv run modal run scripts/test_sae_pipeline.py

    # Locally (slow, CPU — use small samples):
    uv run python scripts/test_sae_pipeline.py --local --n-samples 10
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sae-test")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.45",
        "accelerate>=0.34",
        "datasets>=3.0",
        "sae-lens>=4.0",
        "safetensors>=0.4",
        "numpy>=1.26",
        "scipy>=1.12",
        "scikit-learn>=1.4",
        "tqdm>=4.66",
        "huggingface_hub>=0.24",
        "pyyaml>=6.0",
    )
    .add_local_dir("src/sgn", remote_path="/root/sgn")
)

model_volume = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=1800,
    volumes={"/cache": model_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_sae_pipeline_test(n_samples: int = 50):
    import os
    os.environ["HF_HOME"] = "/cache"
    os.environ["TRANSFORMERS_CACHE"] = "/cache"

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.sae_analysis import (
        classify_features,
        collect_sae_activations,
        collect_sae_activation_frequencies,
        get_sae_hook_layer,
        load_sae,
    )
    from sgn.config import PlasticityConfig
    from sgn.data import load_medical, load_reference_texts

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1. Load model
    print("\n--- Loading Gemma 2 2B ---")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b",
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 2. Load SAE
    print("\n--- Loading Gemma Scope SAE ---")
    sae = load_sae(device=device)
    layer_idx = get_sae_hook_layer(sae)
    print(f"SAE loaded. d_in={sae.cfg.d_in}, d_sae={sae.cfg.d_sae}, layer={layer_idx}")

    # 3. Load data
    print(f"\n--- Loading data (n={n_samples}) ---")
    medical = load_medical(n_train=n_samples, n_eval=0)
    reference = load_reference_texts(n=n_samples)
    print(f"Medical texts: {len(medical['train'])}, Reference texts: {len(reference)}")

    # 4. Collect activations
    print("\n--- Collecting stage (medical) activations ---")
    stage_acts, stage_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, medical["train"], layer_idx,
        max_seq_len=512, batch_size=4, device=device,
    )

    print("\n--- Collecting reference activations ---")
    ref_acts, ref_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, reference, layer_idx,
        max_seq_len=512, batch_size=4, device=device,
    )

    # 5. Classify features
    print("\n--- Classifying features ---")
    config = PlasticityConfig()
    classification = classify_features(
        stage_acts, ref_acts, config,
        stage_frequencies=stage_freqs,
    )

    # 6. Report
    n_plastic = len(classification.plastic_indices)
    n_crystallized = len(classification.crystallized_indices)
    n_shared = len(classification.shared_indices)
    n_active = int((stage_acts + ref_acts > 1e-8).sum())

    print(f"\n{'='*60}")
    print(f"RESULTS: Contrastive Feature Classification")
    print(f"{'='*60}")
    print(f"Total SAE features:    {sae.cfg.d_sae:,}")
    print(f"Active features:       {n_active:,}")
    print(f"Plastic (stage-spec):  {n_plastic:,} ({n_plastic/sae.cfg.d_sae*100:.1f}%)")
    print(f"Crystallized (general):{n_crystallized:,} ({n_crystallized/sae.cfg.d_sae*100:.1f}%)")
    print(f"Shared:                {n_shared:,} ({n_shared/sae.cfg.d_sae*100:.1f}%)")

    # Top plastic features
    print(f"\nTop 10 plastic features (highest contrastive score):")
    plastic_scores = classification.contrastive_scores[classification.plastic_indices]
    top_plastic = classification.plastic_indices[np.argsort(-plastic_scores)[:10]]
    for idx in top_plastic:
        s_act = stage_acts[idx]
        r_act = ref_acts[idx]
        score = classification.contrastive_scores[idx]
        freq = stage_freqs[idx]
        print(f"  Feature {idx:5d}: score={score:.3f}, stage_act={s_act:.4f}, ref_act={r_act:.4f}, freq={freq:.4f}")

    # Top crystallized features
    print(f"\nTop 10 crystallized features (lowest contrastive score):")
    cryst_scores = classification.contrastive_scores[classification.crystallized_indices]
    top_cryst = classification.crystallized_indices[np.argsort(cryst_scores)[:10]]
    for idx in top_cryst:
        s_act = stage_acts[idx]
        r_act = ref_acts[idx]
        score = classification.contrastive_scores[idx]
        freq = ref_freqs[idx]
        print(f"  Feature {idx:5d}: score={score:.3f}, stage_act={s_act:.4f}, ref_act={r_act:.4f}, freq={freq:.4f}")

    # Score distribution stats
    active_scores = classification.contrastive_scores[(stage_acts + ref_acts) > 1e-8]
    print(f"\nContrastive score distribution (active features):")
    print(f"  Mean:   {active_scores.mean():.3f}")
    print(f"  Std:    {active_scores.std():.3f}")
    print(f"  Min:    {active_scores.min():.3f}")
    print(f"  Max:    {active_scores.max():.3f}")
    for p in [10, 25, 50, 75, 90]:
        print(f"  P{p:2d}:    {np.percentile(active_scores, p):.3f}")

    model_volume.commit()

    return {
        "n_plastic": n_plastic,
        "n_crystallized": n_crystallized,
        "n_shared": n_shared,
        "n_active": n_active,
    }


@app.local_entrypoint()
def main(n_samples: int = 50):
    print(f"Running SAE pipeline test with {n_samples} samples on Modal GPU...")
    result = run_sae_pipeline_test.remote(n_samples=n_samples)
    print(f"\nRemote result: {result}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--n-samples", type=int, default=10)
    args = parser.parse_args()

    if args.local:
        print("Running locally (CPU, slow)...")
        result = run_sae_pipeline_test.local(n_samples=args.n_samples)
        print(f"Result: {result}")
    else:
        print("Use: uv run modal run scripts/test_sae_pipeline.py")
