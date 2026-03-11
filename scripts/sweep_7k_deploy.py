"""Deployable 7K sweep — runs fully serverless on Modal.

Deploy once, trigger via CLI, results saved to Modal volume.
Survives laptop shutdown.

Usage:
    uv run modal deploy scripts/sweep_7k_deploy.py
    uv run modal run scripts/sweep_7k_deploy.py::trigger
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sweep-7k-deploy")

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


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_lr_7k():
    """Re-sweep LRs at 7K samples for vanilla and SGN. Saves to volume."""
    import copy, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask
    from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies, get_sae_hook_layer, load_sae
    from sgn.trainer import SGNTrainer, VanillaTrainer

    device = "cuda"
    n_train = 7000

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
    print(f"Baseline (7K): domain={base_d:.1f}, ref={base_r:.1f}")

    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)
    stage_acts, stage_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, data.train_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
    ref_acts, _ = collect_sae_activation_frequencies(
        model, tokenizer, sae, data.reference_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
    cfg = ExperimentConfig()
    classification = classify_features(stage_acts, ref_acts, cfg.plasticity, stage_frequencies=stage_freqs)
    lr_mask = build_lr_mask(model, sae, classification, cfg.plasticity, sae_layer, device=device)
    del sae; torch.cuda.empty_cache()

    results = []
    for lr in [5e-8, 1e-7, 2e-7, 5e-7]:
        for method in ["vanilla", "sgn"]:
            print(f"\n--- {method} LR={lr:.0e} @ 7K ---")
            model.load_state_dict(base_state); model.gradient_checkpointing_enable()
            c = ExperimentConfig(); c.plasticity.lr_base = lr
            trainer = SGNTrainer(model, tokenizer, c, lr_mask=lr_mask, device=device) if method == "sgn" else VanillaTrainer(model, tokenizer, c, device=device)
            res = trainer.train_stage(train_dl, stage_cfg)
            d = evaluate_perplexity(model, tokenizer, eval_t, max_seq_len=256, device=device)
            r = evaluate_perplexity(model, tokenizer, ref_t, max_seq_len=256, device=device)
            result = {"method": method, "lr": lr, "n_train": n_train, "domain_ppl": d, "ref_ppl": r, "d_delta": d - base_d, "r_delta": r - base_r}
            results.append(result)
            print(f"  domain={d:.1f} (Δ{d-base_d:+.1f}), ref={r:.1f} (Δ{r-base_r:+.1f})")

    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_7k_lr.json", "w") as f:
        json.dump({"baseline": {"domain": base_d, "ref": base_r}, "results": results}, f, indent=2)
    output_volume.commit(); model_volume.commit()
    print("\nSaved to /outputs/sweep_7k_lr.json")


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_sgn_thresholds():
    """Sweep SGN plasticity thresholds at 7K samples. Saves to volume."""
    import copy, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, PlasticityConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask
    from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies, get_sae_hook_layer, load_sae
    from sgn.trainer import SGNTrainer

    device = "cuda"
    n_train = 7000
    lr = 1e-7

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

    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)
    stage_acts, stage_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, data.train_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
    ref_acts, _ = collect_sae_activation_frequencies(
        model, tokenizer, sae, data.reference_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)

    configs = [
        (90, 10, 1.0, 0.05, 0.3, "default"),
        (80, 20, 1.0, 0.05, 0.3, "wider_extremes"),
        (95, 5, 1.0, 0.05, 0.3, "narrower_extremes"),
        (90, 10, 1.0, 0.01, 0.1, "stronger_protection"),
        (90, 10, 1.0, 0.1, 0.5, "weaker_protection"),
        (90, 10, 0.5, 0.05, 0.3, "less_plastic"),
        (70, 30, 1.0, 0.05, 0.3, "much_wider"),
    ]

    results = []
    for plastic_pct, cryst_pct, lr_p, lr_c, lr_s, label in configs:
        print(f"\n--- SGN {label} ---")
        model.load_state_dict(base_state); model.gradient_checkpointing_enable()
        pc = PlasticityConfig(plastic_percentile=plastic_pct, crystallized_percentile=cryst_pct,
                              lr_plastic=lr_p, lr_crystallized=lr_c, lr_shared=lr_s, lr_base=lr)
        classification = classify_features(stage_acts, ref_acts, pc, stage_frequencies=stage_freqs)
        lr_mask_obj = build_lr_mask(model, sae, classification, pc, sae_layer, device=device)
        n_p, n_c = len(classification.plastic_indices), len(classification.crystallized_indices)
        print(f"  plastic={n_p}, crystallized={n_c}")
        c = ExperimentConfig(); c.plasticity = pc
        trainer = SGNTrainer(model, tokenizer, c, lr_mask=lr_mask_obj, device=device)
        res = trainer.train_stage(train_dl, stage_cfg)
        d = evaluate_perplexity(model, tokenizer, eval_t, max_seq_len=256, device=device)
        r = evaluate_perplexity(model, tokenizer, ref_t, max_seq_len=256, device=device)
        result = {"label": label, "plastic_pct": plastic_pct, "cryst_pct": cryst_pct,
                  "lr_plastic": lr_p, "lr_cryst": lr_c, "lr_shared": lr_s,
                  "n_plastic": n_p, "n_crystallized": n_c,
                  "domain_ppl": d, "ref_ppl": r, "d_delta": d - base_d, "r_delta": r - base_r}
        results.append(result)
        print(f"  domain={d:.1f} (Δ{d-base_d:+.1f}), ref={r:.1f} (Δ{r-base_r:+.1f})")

    del sae; torch.cuda.empty_cache()
    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_7k_thresholds.json", "w") as f:
        json.dump({"baseline": {"domain": base_d, "ref": base_r}, "results": results}, f, indent=2)
    output_volume.commit(); model_volume.commit()
    print("\nSaved to /outputs/sweep_7k_thresholds.json")


@app.local_entrypoint()
def trigger():
    """Trigger both sweeps. They run on Modal even if this client disconnects."""
    print("Spawning both sweeps on Modal (fire-and-forget)...")
    lr_future = sweep_lr_7k.spawn()
    thresh_future = sweep_sgn_thresholds.spawn()
    print(f"  LR sweep spawned: {lr_future.object_id}")
    print(f"  Threshold sweep spawned: {thresh_future.object_id}")
    print("\nBoth running on Modal. Results will be saved to volume 'sgn-outputs':")
    print("  /outputs/sweep_7k_lr.json")
    print("  /outputs/sweep_7k_thresholds.json")
    print("\nYou can close your laptop. Check results later with:")
    print("  uv run modal volume ls sgn-outputs")
    print("  uv run modal volume get sgn-outputs sweep_7k_lr.json outputs/sweep_7k_lr.json")
    print("  uv run modal volume get sgn-outputs sweep_7k_thresholds.json outputs/sweep_7k_thresholds.json")
