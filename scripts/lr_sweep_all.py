"""Per-method LR sweep: find optimal LR for each technique.

Each method runs at several LR values on the medical domain (1 stage).
Methods run in parallel on separate GPUs.

Usage:
    uv run modal run scripts/lr_sweep_all.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-lr-sweep-all")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.45",
        "accelerate>=0.34",
        "datasets>=3.0",
        "peft>=0.13",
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

METHOD_LRS = {
    "vanilla": [2e-7, 5e-7, 1e-6],
    "sgn": [2e-7, 5e-7, 1e-6],
    "ewc": [2e-7, 5e-7, 1e-6],
    "lora": [5e-5, 1e-4, 2e-4, 5e-4],
}


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_method(
    method: str,
    lr_values: list[float],
    n_train: int = 1000,
    n_eval: int = 50,
    n_ref: int = 200,
    epochs: int = 1,
    batch_size: int = 4,
    max_seq_len: int = 256,
) -> list[dict]:
    """Sweep LR values for one method on medical domain."""
    import copy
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
    from sgn.trainer import EWCTrainer, LoRATrainer, SGNTrainer, VanillaTrainer

    device = "cuda"
    print(f"\n=== Sweeping {method} with LRs: {lr_values} ===")

    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    data = load_domain("medical", n_train=n_train, n_eval=n_eval, n_ref=n_ref)
    eval_texts = data.eval_texts[:n_eval]
    ref_texts = data.reference_texts[:50]

    base_domain_ppl = evaluate_perplexity(model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
    base_ref_ppl = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"Baseline: domain={base_domain_ppl:.1f}, ref={base_ref_ppl:.1f}")

    # SAE analysis for SGN (once)
    lr_mask_obj = None
    sae = None
    if method == "sgn":
        sae = load_sae(device=device)
        sae_layer = get_sae_hook_layer(sae)
        stage_acts, stage_freqs = collect_sae_activation_frequencies(
            model, tokenizer, sae, data.train_texts[:200],
            sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
        )
        ref_acts, _ = collect_sae_activation_frequencies(
            model, tokenizer, sae, data.reference_texts[:200],
            sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
        )
        config_tmp = ExperimentConfig()
        classification = classify_features(stage_acts, ref_acts, config_tmp.plasticity, stage_frequencies=stage_freqs)
        lr_mask_obj = build_lr_mask(model, sae, classification, config_tmp.plasticity, sae_layer, device=device)
        del sae
        torch.cuda.empty_cache()

    train_dl = make_dataloader(data.train_texts, tokenizer, max_length=max_seq_len, batch_size=batch_size)
    stage_cfg = StageConfig(name="medical", epochs=epochs, batch_size=batch_size, gradient_accumulation_steps=4)

    results = []
    for lr in lr_values:
        print(f"\n--- {method} LR={lr:.0e} ---")
        model.load_state_dict(base_state)
        model.gradient_checkpointing_enable()

        config = ExperimentConfig()
        config.plasticity.lr_base = lr
        config.training.ewc_lr = lr
        config.training.lora_lr = lr

        if method == "sgn":
            trainer = SGNTrainer(model, tokenizer, config, lr_mask=lr_mask_obj, device=device)
        elif method == "ewc":
            trainer = EWCTrainer(model, tokenizer, config, device=device)
        elif method == "lora":
            trainer = LoRATrainer(model, tokenizer, config, device=device)
        else:
            trainer = VanillaTrainer(model, tokenizer, config, device=device)

        train_result = trainer.train_stage(train_dl, stage_cfg)

        eval_model = model
        if method == "lora":
            eval_model = trainer.model

        domain_ppl = evaluate_perplexity(eval_model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
        ref_ppl = evaluate_perplexity(eval_model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)

        result = {
            "method": method, "lr": lr,
            "train_loss": train_result["loss"],
            "domain_ppl": domain_ppl, "ref_ppl": ref_ppl,
            "domain_delta": domain_ppl - base_domain_ppl,
            "ref_delta": ref_ppl - base_ref_ppl,
        }
        results.append(result)
        print(f"  loss={train_result['loss']:.4f}, domain={domain_ppl:.1f} (Δ{domain_ppl - base_domain_ppl:+.1f}), ref={ref_ppl:.1f} (Δ{ref_ppl - base_ref_ppl:+.1f})")

        if method == "lora":
            model = trainer.merge_and_unload()
            base_state = copy.deepcopy(model.state_dict())

    model_volume.commit()
    return results


@app.local_entrypoint()
def main():
    import json

    print("Launching per-method LR sweeps in PARALLEL (4 GPUs)...")

    # Launch all methods in parallel
    futures = {}
    for method, lrs in METHOD_LRS.items():
        futures[method] = sweep_method.spawn(method=method, lr_values=lrs)

    # Collect results
    all_results = []
    for method, future in futures.items():
        results = future.get()
        all_results.extend(results)
        print(f"\n  {method} done:")
        for r in results:
            print(f"    LR={r['lr']:.0e}: domain={r['domain_ppl']:.1f} (Δ{r['domain_delta']:+.1f}), ref={r['ref_ppl']:.1f} (Δ{r['ref_delta']:+.1f})")

    # Summary table
    print(f"\n{'=' * 90}")
    print("FULL LR SWEEP RESULTS")
    print(f"{'=' * 90}")
    print(f"{'Method':<10} {'LR':<12} {'Domain PPL':>12} {'Ref PPL':>12} {'Domain Δ':>12} {'Ref Δ':>12}")
    print("-" * 70)
    for r in sorted(all_results, key=lambda x: (x["method"], x["lr"])):
        print(f"{r['method']:<10} {r['lr']:<12.0e} {r['domain_ppl']:>12.1f} {r['ref_ppl']:>12.1f} {r['domain_delta']:>+12.1f} {r['ref_delta']:>+12.1f}")

    with open("outputs/lr_sweep_all.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved to outputs/lr_sweep_all.json")
