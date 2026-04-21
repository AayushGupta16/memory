"""Joint LR × ratio sweep for SGN. Binary search to optimal config.

2D grid: lr_base × (plastic:crystallized:shared ratios)
1K samples, 2 stages (medical → legal), ~2 min per config.

Usage:
    uv run modal run scripts/sweep_sgn_grid.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-grid-sweep")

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

# Grid: lr_base × ratio_config
LRS = [5e-8, 1e-7, 1.5e-7]
RATIOS = [
    # (lr_plastic, lr_crystallized, lr_shared, label)
    # Plastic:Cryst ratios from 5:1 to 50:1
    (1.0, 0.2,  0.5, "5:1_p:c"),     # gentle
    (1.0, 0.1,  0.5, "10:1_p:c"),    # moderate
    (1.0, 0.1,  0.3, "10:1_tighter"),
    (1.0, 0.05, 0.3, "20:1_default"),
    (1.0, 0.05, 0.5, "20:1_loose_s"),
    (1.0, 0.02, 0.2, "50:1_p:c"),    # aggressive protection
]


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_grid():
    import copy, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, PlasticityConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies, get_sae_hook_layer, load_sae
    from sgn.trainer import SGNTrainer, VanillaTrainer

    device = "cuda"
    n_train = 1000

    model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    medical = load_domain("medical", n_train=n_train, n_eval=50, n_ref=200)
    legal = load_domain("legal", n_train=n_train, n_eval=50, n_ref=200)
    med_eval, legal_eval = medical.eval_texts[:50], legal.eval_texts[:50]
    ref_texts = medical.reference_texts[:50]
    med_dl = make_dataloader(medical.train_texts, tokenizer, max_length=256, batch_size=4)
    legal_dl = make_dataloader(legal.train_texts, tokenizer, max_length=256, batch_size=4)
    s1 = StageConfig(name="medical", epochs=1, batch_size=4, gradient_accumulation_steps=4)
    s2 = StageConfig(name="legal", epochs=1, batch_size=4, gradient_accumulation_steps=4)

    base_med = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
    base_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
    print(f"Baseline: med={base_med:.1f}, ref={base_ref:.1f}")

    # SAE analysis once
    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)
    # Pre-compute activations on base model (same for all configs)
    med_acts, med_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, medical.train_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
    med_ref_acts, _ = collect_sae_activation_frequencies(
        model, tokenizer, sae, medical.reference_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)

    # Vanilla baselines at each LR
    vanilla_results = []
    for lr in LRS:
        model.load_state_dict(base_state); model.gradient_checkpointing_enable()
        cfg = ExperimentConfig(); cfg.plasticity.lr_base = lr
        v = VanillaTrainer(model, tokenizer, cfg, device=device)
        v.train_stage(med_dl, s1)
        van_med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
        v2 = VanillaTrainer(model, tokenizer, cfg, device=device)
        v2.train_stage(legal_dl, s2)
        van_med_s2 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
        van_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
        vanilla_results.append({"lr": lr, "med_s1": van_med_s1, "med_s2": van_med_s2,
                                "ref": van_ref, "retention": van_med_s2 - van_med_s1})
        print(f"Vanilla lr={lr:.0e}: med_s1={van_med_s1:.1f} med_s2={van_med_s2:.1f} ret={van_med_s2 - van_med_s1:+.1f}")

    # SGN grid
    results = []
    for lr in LRS:
        for lr_p, lr_c, lr_s, ratio_label in RATIOS:
            label = f"lr={lr:.0e}_{ratio_label}"
            print(f"\n--- {label} ---")
            model.load_state_dict(base_state); model.gradient_checkpointing_enable()

            pc = PlasticityConfig(
                plastic_percentile=90, crystallized_percentile=10,
                lr_plastic=lr_p, lr_crystallized=lr_c, lr_shared=lr_s, lr_base=lr,
            )

            # S1: classify + train medical
            clf1 = classify_features(med_acts, med_ref_acts, pc, stage_frequencies=med_freqs)
            mask1 = build_lr_mask(model, sae, clf1, pc, sae_layer, device=device)
            pmap = PlasticityMap(n_features=sae.cfg.d_sae)
            pmap.update_after_stage("medical", clf1)

            cfg = ExperimentConfig(); cfg.plasticity = pc
            t1 = SGNTrainer(model, tokenizer, cfg, lr_mask=mask1, device=device)
            t1.train_stage(med_dl, s1)
            med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)

            # S2: classify with persistent map + train legal
            legal_acts, legal_freqs = collect_sae_activation_frequencies(
                model, tokenizer, sae, legal.train_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
            legal_ref_acts, _ = collect_sae_activation_frequencies(
                model, tokenizer, sae, legal.reference_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
            prev_cryst = pmap.get_crystallized_for_next_stage()
            clf2 = classify_features(legal_acts, legal_ref_acts, pc,
                                     previously_crystallized=prev_cryst, stage_frequencies=legal_freqs)
            mask2 = build_lr_mask(model, sae, clf2, pc, sae_layer, device=device)

            cfg2 = ExperimentConfig(); cfg2.plasticity = pc
            t2 = SGNTrainer(model, tokenizer, cfg2, lr_mask=mask2, device=device)
            t2.train_stage(legal_dl, s2)

            med_s2 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
            legal_s2 = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
            ref_s2 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
            retention = med_s2 - med_s1

            results.append({
                "label": label, "lr": lr, "ratio": ratio_label,
                "lr_plastic": lr_p, "lr_cryst": lr_c, "lr_shared": lr_s,
                "med_s1": med_s1, "med_s2": med_s2, "legal_s2": legal_s2,
                "ref_s2": ref_s2, "retention": retention,
            })
            print(f"  med_s1={med_s1:.1f} med_s2={med_s2:.1f} ret={retention:+.1f} legal={legal_s2:.1f} ref={ref_s2:.1f}")

    # Summary
    print(f"\n{'='*110}")
    print("SGN GRID SWEEP: LR × RATIO")
    print(f"{'='*110}")

    # Vanilla reference
    print("\nVanilla baselines:")
    for v in vanilla_results:
        print(f"  lr={v['lr']:.0e}: med_s2={v['med_s2']:.1f}, retention={v['retention']:+.1f}")

    # Grid sorted by retention
    print(f"\n{'Label':<30} {'MedS1':>7} {'MedS2':>7} {'Legal':>7} {'Ref':>7} {'Retention':>10}")
    print("-" * 75)
    for r in sorted(results, key=lambda x: x["retention"]):
        print(f"{r['label']:<30} {r['med_s1']:>7.1f} {r['med_s2']:>7.1f} {r['legal_s2']:>7.1f} {r['ref_s2']:>7.1f} {r['retention']:>+10.1f}")

    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_sgn_grid.json", "w") as f:
        json.dump({"baseline": {"med": base_med, "ref": base_ref},
                   "vanilla": vanilla_results, "sgn_grid": results}, f, indent=2)
    output_volume.commit(); model_volume.commit()
    print("\nSaved to /outputs/sweep_sgn_grid.json")


@app.local_entrypoint()
def main():
    print("Running SGN grid sweep: 3 LRs × 6 ratios = 18 configs + 3 vanilla baselines...")
    run_grid.remote()
    print("Done.")
