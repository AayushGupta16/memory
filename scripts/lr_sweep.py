"""Quick LR sweep on a single stage (medical) to find optimal base LR.

Tests multiple base LR values with SGN vs vanilla, measuring
domain improvement and reference retention.

Usage:
    uv run modal run scripts/lr_sweep.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-lr-sweep")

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

LR_VALUES = [2e-6, 5e-7, 2e-7, 1e-7]


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_lr_sweep(
    n_train: int = 1000,
    n_eval: int = 50,
    n_ref: int = 200,
    epochs: int = 1,
    batch_size: int = 4,
    max_seq_len: int = 256,
):
    import copy
    import json
    import os
    os.environ["HF_HOME"] = "/cache"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask
    from sgn.sae_analysis import (
        classify_features,
        collect_sae_activation_frequencies,
        get_sae_hook_layer,
        load_sae,
    )
    from sgn.trainer import SGNTrainer, VanillaTrainer

    device = "cuda"

    # ---- Setup ----
    print("=== Loading model + SAE ===")
    base_model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(base_model.state_dict())

    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)

    print(f"\n=== Loading medical data (n={n_train}) ===")
    data = load_domain("medical", n_train=n_train, n_eval=n_eval, n_ref=n_ref)

    eval_texts = data.eval_texts[:n_eval]
    ref_texts = data.reference_texts[:50]

    # Baseline
    base_domain_ppl = evaluate_perplexity(base_model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
    base_ref_ppl = evaluate_perplexity(base_model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"Baseline: medical={base_domain_ppl:.1f}, ref={base_ref_ppl:.1f}")

    # SAE analysis (once, reuse across LRs)
    print("\n=== SAE analysis ===")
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
    lr_mask_obj = build_lr_mask(base_model, sae, classification, config.plasticity, sae_layer, device=device)

    del sae
    torch.cuda.empty_cache()

    # Prepare dataloader
    train_dl = make_dataloader(data.train_texts, tokenizer, max_length=max_seq_len, batch_size=batch_size)
    stage_cfg = StageConfig(name="medical", epochs=epochs, batch_size=batch_size, gradient_accumulation_steps=4)

    results = []

    for lr in LR_VALUES:
        for method in ["vanilla", "sgn"]:
            print(f"\n{'=' * 50}")
            print(f"LR={lr}, method={method}")
            print(f"{'=' * 50}")

            base_model.load_state_dict(base_state)
            base_model.gradient_checkpointing_enable()

            config_copy = ExperimentConfig()
            config_copy.plasticity.lr_base = lr

            if method == "sgn":
                trainer = SGNTrainer(base_model, tokenizer, config_copy, lr_mask=lr_mask_obj, device=device)
            else:
                trainer = VanillaTrainer(base_model, tokenizer, config_copy, device=device)

            train_result = trainer.train_stage(train_dl, stage_cfg)

            domain_ppl = evaluate_perplexity(base_model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
            ref_ppl = evaluate_perplexity(base_model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)

            result = {
                "lr": lr,
                "method": method,
                "train_loss": train_result["loss"],
                "domain_ppl": domain_ppl,
                "ref_ppl": ref_ppl,
                "domain_delta": domain_ppl - base_domain_ppl,
                "ref_delta": ref_ppl - base_ref_ppl,
            }
            results.append(result)
            print(f"  loss={train_result['loss']:.4f}, domain_ppl={domain_ppl:.1f} (Δ{domain_ppl - base_domain_ppl:+.1f}), ref_ppl={ref_ppl:.1f} (Δ{ref_ppl - base_ref_ppl:+.1f})")

    # ---- Summary ----
    print(f"\n{'=' * 80}")
    print("LR SWEEP RESULTS")
    print(f"{'=' * 80}")
    print(f"Baseline: medical={base_domain_ppl:.1f}, ref={base_ref_ppl:.1f}")
    print(f"\n{'LR':<12} {'Method':<10} {'Domain PPL':>12} {'Ref PPL':>12} {'Domain Δ':>12} {'Ref Δ':>12}")
    print("-" * 70)
    for r in results:
        print(f"{r['lr']:<12.0e} {r['method']:<10} {r['domain_ppl']:>12.1f} {r['ref_ppl']:>12.1f} {r['domain_delta']:>+12.1f} {r['ref_delta']:>+12.1f}")

    # Save
    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/lr_sweep_results.json", "w") as f:
        json.dump({"baseline": {"domain_ppl": base_domain_ppl, "ref_ppl": base_ref_ppl}, "results": results}, f, indent=2)

    output_volume.commit()
    model_volume.commit()
    return results


@app.local_entrypoint()
def main():
    print("Running LR sweep on medical domain...")
    results = run_lr_sweep.remote()
    print("\nDone.")
    for r in results:
        print(f"  LR={r['lr']:.0e} {r['method']:>8}: domain={r['domain_ppl']:.1f} ref={r['ref_ppl']:.1f}")
