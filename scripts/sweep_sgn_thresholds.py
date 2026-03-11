"""SGN threshold sweep at 1K samples, 2 stages (medical → legal).

Tests different plasticity percentiles and LR multipliers.
Two stages lets us measure both learning AND retention.

Usage:
    uv run modal run scripts/sweep_sgn_thresholds.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-threshold-sweep")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4", "transformers>=4.45", "accelerate>=0.34", "datasets>=3.0",
        "sae-lens>=4.0", "safetensors>=0.4", "numpy>=1.26", "scipy>=1.12",
        "scikit-learn>=1.4", "tqdm>=4.66", "huggingface_hub>=0.24", "pyyaml>=6.0",
    )
    .add_local_dir("src/sgn", remote_path="/root/sgn")
)

model_volume = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("sgn-outputs", create_if_missing=True)


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_sweep():
    import copy, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, PlasticityConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.sae_analysis import (
        classify_features, collect_sae_activation_frequencies,
        get_sae_hook_layer, load_sae,
    )
    from sgn.trainer import SGNTrainer

    device = "cuda"
    n_train = 1000
    lr = 2e-7  # 1K optimal from prior sweep

    model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    # Load both domains
    medical = load_domain("medical", n_train=n_train, n_eval=50, n_ref=200)
    legal = load_domain("legal", n_train=n_train, n_eval=50, n_ref=200)
    med_eval = medical.eval_texts[:50]
    legal_eval = legal.eval_texts[:50]
    ref_texts = medical.reference_texts[:50]

    med_dl = make_dataloader(medical.train_texts, tokenizer, max_length=256, batch_size=4)
    legal_dl = make_dataloader(legal.train_texts, tokenizer, max_length=256, batch_size=4)
    s1_cfg = StageConfig(name="medical", epochs=1, batch_size=4, gradient_accumulation_steps=4)
    s2_cfg = StageConfig(name="legal", epochs=1, batch_size=4, gradient_accumulation_steps=4)

    # Baseline
    base_med = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
    base_legal = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
    base_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
    print(f"Baseline: med={base_med:.1f}, legal={base_legal:.1f}, ref={base_ref:.1f}")

    # Load SAE once
    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)

    # Configs to test: (plastic_pct, cryst_pct, lr_plastic, lr_cryst, lr_shared, label)
    configs = [
        # Vary percentiles (how many features are plastic vs crystallized)
        (90, 10, 1.0, 0.05, 0.3, "p90_c10_default"),
        (80, 20, 1.0, 0.05, 0.3, "p80_c20_wider"),
        (95, 5,  1.0, 0.05, 0.3, "p95_c5_narrow"),
        (70, 30, 1.0, 0.05, 0.3, "p70_c30_very_wide"),

        # Vary protection strength (how much crystallized weights are slowed)
        (90, 10, 1.0, 0.01, 0.1, "strong_protect"),
        (90, 10, 1.0, 0.1,  0.5, "weak_protect"),
        (90, 10, 1.0, 0.2,  0.5, "very_weak_protect"),
        (90, 10, 1.0, 0.0,  0.1, "freeze_crystallized"),

        # Vary plastic multiplier
        (90, 10, 0.5, 0.05, 0.3, "half_plastic"),
        (90, 10, 2.0, 0.05, 0.3, "double_plastic"),

        # Combined: wide thresholds + weak protection (for Track 2 adaptability)
        (70, 30, 1.0, 0.2,  0.5, "adaptive"),
        (80, 20, 1.0, 0.15, 0.4, "balanced"),
    ]

    results = []
    for plastic_pct, cryst_pct, lr_p, lr_c, lr_s, label in configs:
        print(f"\n{'='*60}")
        print(f"Config: {label} (p{plastic_pct}/c{cryst_pct}, plastic={lr_p}, cryst={lr_c}, shared={lr_s})")
        print(f"{'='*60}")

        model.load_state_dict(base_state)
        model.gradient_checkpointing_enable()

        pc = PlasticityConfig(
            plastic_percentile=plastic_pct, crystallized_percentile=cryst_pct,
            lr_plastic=lr_p, lr_crystallized=lr_c, lr_shared=lr_s, lr_base=lr,
        )
        plasticity_map = PlasticityMap(n_features=sae.cfg.d_sae)

        # --- Stage 1: Medical ---
        s1_acts, s1_freqs = collect_sae_activation_frequencies(
            model, tokenizer, sae, medical.train_texts[:200],
            sae_layer, max_seq_len=256, batch_size=4, device=device)
        s1_ref_acts, _ = collect_sae_activation_frequencies(
            model, tokenizer, sae, medical.reference_texts[:200],
            sae_layer, max_seq_len=256, batch_size=4, device=device)

        clf1 = classify_features(s1_acts, s1_ref_acts, pc, stage_frequencies=s1_freqs)
        mask1 = build_lr_mask(model, sae, clf1, pc, sae_layer, device=device)
        plasticity_map.update_after_stage("medical", clf1)

        n_p1, n_c1, n_s1 = len(clf1.plastic_indices), len(clf1.crystallized_indices), len(clf1.shared_indices)
        print(f"  S1 features: plastic={n_p1}, cryst={n_c1}, shared={n_s1}")

        cfg = ExperimentConfig(); cfg.plasticity = pc
        trainer1 = SGNTrainer(model, tokenizer, cfg, lr_mask=mask1, device=device)
        trainer1.train_stage(med_dl, s1_cfg)

        med_after_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
        ref_after_s1 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
        print(f"  After S1: med={med_after_s1:.1f} (Δ{med_after_s1-base_med:+.1f}), ref={ref_after_s1:.1f} (Δ{ref_after_s1-base_ref:+.1f})")

        # --- Stage 2: Legal (with plasticity map from S1) ---
        prev_cryst = plasticity_map.get_crystallized_for_next_stage()
        s2_acts, s2_freqs = collect_sae_activation_frequencies(
            model, tokenizer, sae, legal.train_texts[:200],
            sae_layer, max_seq_len=256, batch_size=4, device=device)
        s2_ref_acts, _ = collect_sae_activation_frequencies(
            model, tokenizer, sae, legal.reference_texts[:200],
            sae_layer, max_seq_len=256, batch_size=4, device=device)

        clf2 = classify_features(s2_acts, s2_ref_acts, pc,
                                 previously_crystallized=prev_cryst, stage_frequencies=s2_freqs)
        mask2 = build_lr_mask(model, sae, clf2, pc, sae_layer, device=device)

        n_p2, n_c2 = len(clf2.plastic_indices), len(clf2.crystallized_indices)
        print(f"  S2 features: plastic={n_p2}, cryst={n_c2} (prev_cryst={len(prev_cryst)})")

        cfg2 = ExperimentConfig(); cfg2.plasticity = pc
        trainer2 = SGNTrainer(model, tokenizer, cfg2, lr_mask=mask2, device=device)
        trainer2.train_stage(legal_dl, s2_cfg)

        med_after_s2 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
        legal_after_s2 = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
        ref_after_s2 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)

        med_retention = med_after_s2 - med_after_s1
        print(f"  After S2: med={med_after_s2:.1f}, legal={legal_after_s2:.1f}, ref={ref_after_s2:.1f}")
        print(f"  Med retention (S1→S2): {med_retention:+.1f}")

        results.append({
            "label": label,
            "plastic_pct": plastic_pct, "cryst_pct": cryst_pct,
            "lr_plastic": lr_p, "lr_cryst": lr_c, "lr_shared": lr_s,
            "n_plastic_s1": n_p1, "n_cryst_s1": n_c1,
            "n_plastic_s2": n_p2, "n_cryst_s2": n_c2,
            "med_after_s1": med_after_s1, "ref_after_s1": ref_after_s1,
            "med_after_s2": med_after_s2, "legal_after_s2": legal_after_s2,
            "ref_after_s2": ref_after_s2,
            "med_retention": med_retention,
            "s1_med_delta": med_after_s1 - base_med,
            "s1_ref_delta": ref_after_s1 - base_ref,
        })

    # Summary
    print(f"\n{'='*100}")
    print("SGN THRESHOLD SWEEP RESULTS (2-stage: medical → legal)")
    print(f"{'='*100}")
    print(f"Baseline: med={base_med:.1f}, legal={base_legal:.1f}, ref={base_ref:.1f}")
    print(f"\n{'Label':<24} {'P/C':>5} {'lrP':>5} {'lrC':>5} {'lrS':>4} {'MedS1':>7} {'MedS2':>7} {'Legal':>7} {'Ref':>7} {'MedRet':>8}")
    print("-" * 95)
    for r in results:
        print(f"{r['label']:<24} {r['plastic_pct']}/{r['cryst_pct']:>2} {r['lr_plastic']:>5.1f} {r['lr_cryst']:>5.2f} {r['lr_shared']:>4.1f} "
              f"{r['med_after_s1']:>7.1f} {r['med_after_s2']:>7.1f} {r['legal_after_s2']:>7.1f} {r['ref_after_s2']:>7.1f} {r['med_retention']:>+8.1f}")

    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_sgn_thresholds.json", "w") as f:
        json.dump({"baseline": {"med": base_med, "legal": base_legal, "ref": base_ref}, "results": results}, f, indent=2)
    output_volume.commit(); model_volume.commit()
    print("\nSaved to /outputs/sweep_sgn_thresholds.json")


@app.local_entrypoint()
def main():
    print("Running SGN threshold sweep (1K samples, 2 stages, 12 configs)...")
    run_sweep.remote()
    print("Done.")
