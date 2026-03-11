"""End-to-end test of a single SGN post-training stage on Modal.

Full pipeline: load data -> SAE analysis -> LR mask -> train -> evaluate.

Usage:
    uv run modal run scripts/test_single_stage.py
    uv run modal run scripts/test_single_stage.py --domain medical --n-train 200 --epochs 1
"""

from __future__ import annotations

import modal

app = modal.App("sgn-single-stage")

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
output_volume = modal.Volume.from_name("sgn-outputs", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_single_stage_test(
    domain: str = "medical",
    n_train: int = 200,
    n_eval: int = 50,
    n_ref: int = 200,
    epochs: int = 1,
    batch_size: int = 4,
    max_seq_len: int = 512,
):
    import os
    os.environ["HF_HOME"] = "/cache"

    import json
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.config import ExperimentConfig, PlasticityConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask, summarize_lr_mask
    from sgn.sae_analysis import (
        classify_features,
        collect_sae_activation_frequencies,
        get_sae_hook_layer,
        load_sae,
    )
    from sgn.trainer import SGNTrainer, VanillaTrainer

    device = "cuda"

    # ---- 1. Load model + tokenizer ----
    print("\n=== Loading Gemma 2 2B ===")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b",
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # ---- 2. Load SAE ----
    print("\n=== Loading Gemma Scope SAE ===")
    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)
    print(f"SAE: d_in={sae.cfg.d_in}, d_sae={sae.cfg.d_sae}, layer={sae_layer}")

    # ---- 3. Load data ----
    print(f"\n=== Loading data: {domain} (train={n_train}, eval={n_eval}, ref={n_ref}) ===")
    data = load_domain(domain, n_train=n_train, n_eval=n_eval, n_ref=n_ref)
    print(f"Loaded: {len(data.train_texts)} train, {len(data.eval_texts)} eval, {len(data.reference_texts)} ref")

    # ---- 4. Pre-training evaluation ----
    print("\n=== Pre-training evaluation ===")
    pre_ppl = evaluate_perplexity(model, tokenizer, data.eval_texts[:20], max_seq_len=max_seq_len, device=device)
    pre_ref_ppl = evaluate_perplexity(model, tokenizer, data.reference_texts[:20], max_seq_len=max_seq_len, device=device)
    print(f"  {domain} perplexity: {pre_ppl:.2f}")
    print(f"  reference perplexity: {pre_ref_ppl:.2f}")

    # ---- 5. SAE contrastive analysis ----
    print("\n=== Contrastive SAE analysis ===")
    stage_acts, stage_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, data.train_texts[:100],
        sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
    )
    ref_acts, ref_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, data.reference_texts[:100],
        sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
    )

    config = ExperimentConfig()
    classification = classify_features(
        stage_acts, ref_acts, config.plasticity,
        stage_frequencies=stage_freqs,
    )
    print(f"  Plastic:      {len(classification.plastic_indices):,}")
    print(f"  Crystallized: {len(classification.crystallized_indices):,}")
    print(f"  Shared:       {len(classification.shared_indices):,}")

    # ---- 6. Build LR mask ----
    print("\n=== Building LR mask ===")
    lr_masks = build_lr_mask(
        model, sae, classification, config.plasticity,
        sae_layer_idx=sae_layer, device=device,
    )
    stats = summarize_lr_mask(lr_masks, model)
    print(f"  Parameters masked: {stats.n_params}")
    print(f"  Total elements:    {stats.n_elements:,}")
    print(f"  Mean multiplier:   {stats.mean_multiplier:.4f}")
    print(f"  Range:             [{stats.min_multiplier:.4f}, {stats.max_multiplier:.4f}]")
    print(f"  Layer means (sample):")
    for layer_idx in [0, sae_layer - 2, sae_layer, sae_layer + 2, max(stats.layer_means.keys())]:
        if layer_idx in stats.layer_means:
            print(f"    Layer {layer_idx:2d}: {stats.layer_means[layer_idx]:.4f}")

    # Free SAE from GPU — no longer needed, training needs the VRAM
    del sae
    torch.cuda.empty_cache()
    print(f"  GPU memory after freeing SAE: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    # Enable gradient checkpointing to reduce activation memory
    model.gradient_checkpointing_enable()

    # ---- 7. Tokenize + create dataloaders ----
    print("\n=== Creating dataloaders ===")
    train_seq_len = min(max_seq_len, 256)
    train_dl = make_dataloader(data.train_texts, tokenizer, max_length=train_seq_len, batch_size=batch_size)
    print(f"  Train batches: {len(train_dl)} (seq_len={train_seq_len})")

    # ---- 8. Train with SGN ----
    print("\n=== Training with SGN (masked LR) ===")
    stage_cfg = StageConfig(
        name=domain,
        epochs=epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=4,
    )
    trainer = SGNTrainer(model, tokenizer, config, lr_mask=lr_masks, device=device)
    train_result = trainer.train_stage(train_dl, stage_cfg)
    print(f"  Training loss: {train_result['loss']:.4f}")
    print(f"  Steps: {train_result['n_steps']}")

    # ---- 9. Post-training evaluation ----
    print("\n=== Post-training evaluation ===")
    post_ppl = evaluate_perplexity(model, tokenizer, data.eval_texts[:20], max_seq_len=max_seq_len, device=device)
    post_ref_ppl = evaluate_perplexity(model, tokenizer, data.reference_texts[:20], max_seq_len=max_seq_len, device=device)
    print(f"  {domain} perplexity: {pre_ppl:.2f} -> {post_ppl:.2f} (delta: {post_ppl - pre_ppl:.2f})")
    print(f"  reference perplexity: {pre_ref_ppl:.2f} -> {post_ref_ppl:.2f} (delta: {post_ref_ppl - pre_ref_ppl:.2f})")

    # ---- Summary ----
    result = {
        "domain": domain,
        "method": "sgn",
        "n_train": n_train,
        "epochs": epochs,
        "n_plastic": len(classification.plastic_indices),
        "n_crystallized": len(classification.crystallized_indices),
        "lr_mask_mean": stats.mean_multiplier,
        "train_loss": train_result["loss"],
        "pre_domain_ppl": pre_ppl,
        "post_domain_ppl": post_ppl,
        "pre_ref_ppl": pre_ref_ppl,
        "post_ref_ppl": post_ref_ppl,
        "domain_improvement": pre_ppl - post_ppl,
        "ref_degradation": post_ref_ppl - pre_ref_ppl,
    }

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for k, v in result.items():
        print(f"  {k}: {v}")

    model_volume.commit()
    return result


@app.local_entrypoint()
def main(
    domain: str = "medical",
    n_train: int = 200,
    n_eval: int = 50,
    epochs: int = 1,
):
    print(f"Running single-stage SGN test: domain={domain}, n_train={n_train}, epochs={epochs}")
    result = run_single_stage_test.remote(
        domain=domain,
        n_train=n_train,
        n_eval=n_eval,
        epochs=epochs,
    )
    print(f"\nResult: {result}")
