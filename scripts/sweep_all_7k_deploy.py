"""Full 4-method LR sweep at 7K samples with cosine scheduling.

Each method runs on its own GPU. Results saved to Modal volume.
Survives laptop shutdown.

Usage:
    uv run modal run scripts/sweep_all_7k_deploy.py::trigger
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sweep-all-7k")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4", "transformers>=4.45", "accelerate>=0.34", "datasets>=3.0",
        "peft>=0.13", "sae-lens>=4.0", "safetensors>=0.4", "numpy>=1.26",
        "scipy>=1.12", "scikit-learn>=1.4", "tqdm>=4.66", "huggingface_hub>=0.24",
        "pyyaml>=6.0",
    )
    .add_local_dir("src/sgn", remote_path="/root/sgn")
)

model_volume = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("sgn-outputs", create_if_missing=True)

METHOD_LRS = {
    "vanilla": [2e-8, 5e-8, 1e-7, 2e-7],
    "sgn":     [2e-8, 5e-8, 1e-7, 2e-7],
    "ewc":     [2e-8, 5e-8, 1e-7, 2e-7],
    "lora":    [5e-8, 1e-7, 3e-7, 5e-7],
}


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 5,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_method(method: str, lr_values: list[float]):
    """Sweep LR values for one method at 7K samples. Saves to volume."""
    import copy, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask
    from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies, get_sae_hook_layer, load_sae
    from sgn.trainer import EWCTrainer, LoRATrainer, SGNTrainer, VanillaTrainer

    device = "cuda"
    n_train = 7000

    print(f"\n{'='*60}\nSweeping {method} at 7K with LRs: {lr_values}\n{'='*60}")

    model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    data = load_domain("medical", n_train=n_train, n_eval=50, n_ref=200)
    eval_t, ref_t = data.eval_texts[:50], data.reference_texts[:50]
    train_dl = make_dataloader(data.train_texts, tokenizer, max_length=256, batch_size=4)
    stage_cfg = StageConfig(name="medical", epochs=1, batch_size=4, gradient_accumulation_steps=4)

    base_d = evaluate_perplexity(model, tokenizer, eval_t, max_seq_len=256, device=device)
    base_r = evaluate_perplexity(model, tokenizer, ref_t, max_seq_len=256, device=device)
    print(f"Baseline: domain={base_d:.1f}, ref={base_r:.1f}")

    # SAE analysis for SGN
    lr_mask_obj = None
    if method == "sgn":
        sae = load_sae(device=device)
        sae_layer = get_sae_hook_layer(sae)
        stage_acts, stage_freqs = collect_sae_activation_frequencies(
            model, tokenizer, sae, data.train_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
        ref_acts, _ = collect_sae_activation_frequencies(
            model, tokenizer, sae, data.reference_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
        cfg = ExperimentConfig()
        classification = classify_features(stage_acts, ref_acts, cfg.plasticity, stage_frequencies=stage_freqs)
        lr_mask_obj = build_lr_mask(model, sae, classification, cfg.plasticity, sae_layer, device=device)
        del sae; torch.cuda.empty_cache()

    results = []
    for lr in lr_values:
        print(f"\n--- {method} LR={lr:.0e} @ 7K ---")
        model.load_state_dict(base_state)
        model.gradient_checkpointing_enable()

        config = ExperimentConfig()
        config.plasticity.lr_base = lr
        config.training.ewc_lr = lr
        config.training.lora_lr = lr

        if method == "sgn":
            trainer = SGNTrainer(model, tokenizer, config, lr_mask=lr_mask_obj, device=device)
        elif method == "ewc":
            # 2-stage: train medical, compute Fisher, train again to see if EWC activates
            ewc = EWCTrainer(model, tokenizer, config, device=device)
            ewc.train_stage(train_dl, stage_cfg)
            fisher_dl = make_dataloader(data.train_texts[:200], tokenizer, max_length=256, batch_size=4, shuffle=False)
            ewc.compute_fisher(fisher_dl)
            # Reset model, train with penalty
            model.load_state_dict(base_state); model.gradient_checkpointing_enable()
            ewc.optimizer = ewc._build_optimizer()
            trainer = ewc
        elif method == "lora":
            trainer = LoRATrainer(model, tokenizer, config, device=device)
        else:
            trainer = VanillaTrainer(model, tokenizer, config, device=device)

        res = trainer.train_stage(train_dl, stage_cfg)

        eval_model = model
        if method == "lora":
            eval_model = trainer.model

        d = evaluate_perplexity(eval_model, tokenizer, eval_t, max_seq_len=256, device=device)
        r = evaluate_perplexity(eval_model, tokenizer, ref_t, max_seq_len=256, device=device)

        result = {"method": method, "lr": lr, "n_train": n_train,
                  "domain_ppl": d, "ref_ppl": r, "d_delta": d - base_d, "r_delta": r - base_r,
                  "train_loss": res["loss"]}
        results.append(result)
        print(f"  domain={d:.1f} (Δ{d-base_d:+.1f}), ref={r:.1f} (Δ{r-base_r:+.1f})")

        if method == "lora":
            model = trainer.merge_and_unload()
            base_state = copy.deepcopy(model.state_dict())

    os.makedirs("/outputs", exist_ok=True)
    with open(f"/outputs/sweep_7k_{method}.json", "w") as f:
        json.dump({"baseline": {"domain": base_d, "ref": base_r}, "results": results}, f, indent=2)
    output_volume.commit(); model_volume.commit()
    print(f"\nSaved to /outputs/sweep_7k_{method}.json")


@app.local_entrypoint()
def main():
    """Launch all 4 method sweeps in parallel and wait for results."""
    import json

    print("Launching 4-method 7K LR sweep in parallel...")
    futures = {}
    for method, lrs in METHOD_LRS.items():
        futures[method] = sweep_method.spawn(method=method, lr_values=lrs)
        print(f"  Spawned {method}")

    print(f"\nWaiting for {len(futures)} GPUs to finish...")
    for method, future in futures.items():
        future.get()
        print(f"  ✓ {method} complete")

    print("\nAll done. Results saved to Modal volume 'sgn-outputs'.")
    print("Download with: uv run python scripts/make_figures.py")
