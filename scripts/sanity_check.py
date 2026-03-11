"""Sanity check: SGN vs Vanilla on one stage.

Trains both methods on the same medical data and compares:
  - Domain perplexity (should go down — model learns the domain)
  - Reference perplexity (should stay stable — model doesn't forget)
  - The GAP between them tells us if SGN's masking helps

Usage:
    uv run modal run scripts/sanity_check.py
    uv run modal run scripts/sanity_check.py --n-train 500 --epochs 2
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sanity-check")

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
    gpu="A100-80GB",
    timeout=7200,
    volumes={"/cache": model_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_sanity_check(
    n_train: int = 500,
    n_eval: int = 50,
    n_ref: int = 200,
    epochs: int = 2,
    batch_size: int = 4,
    max_seq_len: int = 256,
):
    import copy
    import os
    os.environ["HF_HOME"] = "/cache"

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

    # ---- Load model ----
    print("=== Loading Gemma 2 2B ===")
    base_model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b",
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Load data ----
    print(f"\n=== Loading medical data (n_train={n_train}) ===")
    data = load_domain("medical", n_train=n_train, n_eval=n_eval, n_ref=n_ref)

    # ---- Baseline evaluation ----
    print("\n=== Baseline (pre-training) evaluation ===")
    eval_texts = data.eval_texts[:n_eval]
    ref_texts = data.reference_texts[:min(50, n_ref)]

    base_domain_ppl = evaluate_perplexity(base_model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
    base_ref_ppl = evaluate_perplexity(base_model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"  Baseline medical ppl:   {base_domain_ppl:.2f}")
    print(f"  Baseline reference ppl: {base_ref_ppl:.2f}")

    # ---- SAE analysis (only needed for SGN) ----
    print("\n=== SAE contrastive analysis ===")
    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)

    stage_acts, stage_freqs = collect_sae_activation_frequencies(
        base_model, tokenizer, sae, data.train_texts[:200],
        sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
    )
    ref_acts, _ = collect_sae_activation_frequencies(
        base_model, tokenizer, sae, data.reference_texts[:200],
        sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
    )

    config = ExperimentConfig()
    classification = classify_features(stage_acts, ref_acts, config.plasticity, stage_frequencies=stage_freqs)
    print(f"  Plastic: {len(classification.plastic_indices)}, Crystallized: {len(classification.crystallized_indices)}")

    lr_masks = build_lr_mask(base_model, sae, classification, config.plasticity, sae_layer, device=device)
    stats = summarize_lr_mask(lr_masks, base_model)
    print(f"  LR mask mean: {stats.mean_multiplier:.4f}, range: [{stats.min_multiplier:.4f}, {stats.max_multiplier:.4f}]")

    del sae
    torch.cuda.empty_cache()

    # ---- Save base model state for reuse ----
    print("\n=== Saving base model state ===")
    base_state = copy.deepcopy(base_model.state_dict())

    # ---- Prepare training ----
    train_dl = make_dataloader(data.train_texts, tokenizer, max_length=max_seq_len, batch_size=batch_size)
    stage_cfg = StageConfig(name="medical", epochs=epochs, batch_size=batch_size, gradient_accumulation_steps=4)

    results = {}

    # ---- Method 1: Vanilla fine-tuning ----
    print("\n" + "=" * 60)
    print("METHOD: Vanilla Fine-Tuning")
    print("=" * 60)
    base_model.load_state_dict(base_state)
    base_model.gradient_checkpointing_enable()

    vanilla_trainer = VanillaTrainer(base_model, tokenizer, config, device=device)
    vanilla_result = vanilla_trainer.train_stage(train_dl, stage_cfg)

    van_domain_ppl = evaluate_perplexity(base_model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
    van_ref_ppl = evaluate_perplexity(base_model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"  Train loss: {vanilla_result['loss']:.4f}")
    print(f"  Medical ppl:   {base_domain_ppl:.2f} -> {van_domain_ppl:.2f}")
    print(f"  Reference ppl: {base_ref_ppl:.2f} -> {van_ref_ppl:.2f}")
    results["vanilla"] = {
        "train_loss": vanilla_result["loss"],
        "domain_ppl": van_domain_ppl,
        "ref_ppl": van_ref_ppl,
    }

    # ---- Method 2: SGN ----
    print("\n" + "=" * 60)
    print("METHOD: SGN (SAE-Guided Neuroplasticity)")
    print("=" * 60)
    base_model.load_state_dict(base_state)
    base_model.gradient_checkpointing_enable()

    sgn_trainer = SGNTrainer(base_model, tokenizer, config, lr_mask=lr_masks, device=device)
    sgn_result = sgn_trainer.train_stage(train_dl, stage_cfg)

    sgn_domain_ppl = evaluate_perplexity(base_model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
    sgn_ref_ppl = evaluate_perplexity(base_model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"  Train loss: {sgn_result['loss']:.4f}")
    print(f"  Medical ppl:   {base_domain_ppl:.2f} -> {sgn_domain_ppl:.2f}")
    print(f"  Reference ppl: {base_ref_ppl:.2f} -> {sgn_ref_ppl:.2f}")
    results["sgn"] = {
        "train_loss": sgn_result["loss"],
        "domain_ppl": sgn_domain_ppl,
        "ref_ppl": sgn_ref_ppl,
    }

    # ---- Comparison ----
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(f"{'Method':<12} {'Domain PPL':>12} {'Ref PPL':>12} {'Domain Δ':>12} {'Ref Δ':>12}")
    print("-" * 60)
    print(f"{'Baseline':<12} {base_domain_ppl:>12.2f} {base_ref_ppl:>12.2f} {'---':>12} {'---':>12}")
    for method_name, r in results.items():
        d_delta = r["domain_ppl"] - base_domain_ppl
        r_delta = r["ref_ppl"] - base_ref_ppl
        print(f"{method_name:<12} {r['domain_ppl']:>12.2f} {r['ref_ppl']:>12.2f} {d_delta:>+12.2f} {r_delta:>+12.2f}")

    print("\n  Ideal: Domain PPL goes DOWN (negative Δ), Reference PPL stays STABLE (small Δ)")
    print(f"\n  SGN reference retention advantage: {results['vanilla']['ref_ppl'] - results['sgn']['ref_ppl']:.2f} ppl")
    print(f"  (positive = SGN preserved reference better)")

    model_volume.commit()
    return {
        "baseline": {"domain_ppl": base_domain_ppl, "ref_ppl": base_ref_ppl},
        **results,
    }


@app.local_entrypoint()
def main(n_train: int = 500, epochs: int = 2):
    print(f"Running sanity check: SGN vs Vanilla (n_train={n_train}, epochs={epochs})")
    result = run_sanity_check.remote(n_train=n_train, epochs=epochs)
    print(f"\nFinal result: {result}")
