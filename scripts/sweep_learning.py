"""Find the LR where models actually LEARN then measure forgetting.

2-stage sweep: train medical, measure learning. Train legal, measure forgetting.
Tests higher LRs (1e-6 to 1e-5) where real learning happens.

Usage:
    uv run modal run scripts/sweep_learning.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sweep-learning")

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
def sweep():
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
    s_cfg = StageConfig(name="stage", epochs=1, batch_size=4, gradient_accumulation_steps=4)

    base_med = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
    base_legal = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
    base_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
    print(f"Baseline: med={base_med:.1f}, legal={base_legal:.1f}, ref={base_ref:.1f}")

    # SAE analysis for SGN
    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)
    med_acts, med_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, medical.train_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
    med_ref_acts, _ = collect_sae_activation_frequencies(
        model, tokenizer, sae, medical.reference_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)

    lrs = [5e-7, 1e-6, 2e-6, 5e-6, 1e-5]
    results = []

    for lr in lrs:
        for method in ["vanilla", "sgn"]:
            print(f"\n{'='*50}")
            print(f"{method} LR={lr:.0e}")
            print(f"{'='*50}")

            model.load_state_dict(base_state)
            model.gradient_checkpointing_enable()
            torch.cuda.empty_cache()

            cfg = ExperimentConfig()
            cfg.plasticity.lr_base = lr
            cfg.training.vanilla_lr = lr

            if method == "sgn":
                clf = classify_features(med_acts, med_ref_acts, cfg.plasticity, stage_frequencies=med_freqs)
                mask = build_lr_mask(model, sae, clf, cfg.plasticity, sae_layer, device=device)
                trainer = SGNTrainer(model, tokenizer, cfg, lr_mask=mask, device=device)
            else:
                trainer = VanillaTrainer(model, tokenizer, cfg, device=device)

            # Stage 1: Train on medical
            s_cfg.name = "medical"
            trainer.train_stage(med_dl, s_cfg)
            med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
            ref_s1 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
            learning = med_s1 - base_med  # negative = learned
            ref_damage_s1 = ref_s1 - base_ref

            print(f"  After S1 (medical):")
            print(f"    Medical: {base_med:.1f} → {med_s1:.1f} (learning: {learning:+.1f})")
            print(f"    Reference: {base_ref:.1f} → {ref_s1:.1f} (damage: {ref_damage_s1:+.1f})")

            # Stage 2: Train on legal (measure forgetting of medical)
            if method == "sgn":
                legal_acts, legal_freqs = collect_sae_activation_frequencies(
                    model, tokenizer, sae, legal.train_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
                legal_ref_acts, _ = collect_sae_activation_frequencies(
                    model, tokenizer, sae, legal.reference_texts[:200], sae_layer, max_seq_len=256, batch_size=4, device=device)
                from sgn.plasticity_map import PlasticityMap
                pmap = PlasticityMap(n_features=sae.cfg.d_sae)
                pmap.update_after_stage("medical", clf)
                prev_cryst = pmap.get_crystallized_for_next_stage()
                clf2 = classify_features(legal_acts, legal_ref_acts, cfg.plasticity,
                                         previously_crystallized=prev_cryst, stage_frequencies=legal_freqs)
                mask2 = build_lr_mask(model, sae, clf2, cfg.plasticity, sae_layer, device=device)
                trainer2 = SGNTrainer(model, tokenizer, cfg, lr_mask=mask2, device=device)
            else:
                trainer2 = VanillaTrainer(model, tokenizer, cfg, device=device)

            s_cfg.name = "legal"
            trainer2.train_stage(legal_dl, s_cfg)
            med_s2 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
            legal_s2 = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
            ref_s2 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
            forgetting = med_s2 - med_s1  # positive = forgot
            legal_learning = legal_s2 - base_legal

            print(f"  After S2 (legal):")
            print(f"    Medical: {med_s1:.1f} → {med_s2:.1f} (forgetting: {forgetting:+.1f})")
            print(f"    Legal: {base_legal:.1f} → {legal_s2:.1f} (learning: {legal_learning:+.1f})")
            print(f"    Reference: {base_ref:.1f} → {ref_s2:.1f}")

            results.append({
                "method": method, "lr": lr,
                "med_learning": learning, "med_forgetting": forgetting,
                "legal_learning": legal_learning,
                "ref_damage_s1": ref_damage_s1, "ref_s2": ref_s2,
                "med_s1": med_s1, "med_s2": med_s2, "legal_s2": legal_s2,
            })

    # Summary
    print(f"\n{'='*90}")
    print("LEARNING vs FORGETTING SWEEP")
    print(f"{'='*90}")
    print(f"Baseline: med={base_med:.1f}, legal={base_legal:.1f}, ref={base_ref:.1f}")
    print(f"\n{'Method':<10} {'LR':<10} {'Med Learn':>10} {'Med Forget':>11} {'Legal Learn':>12} {'Ref S2':>8}")
    print("-" * 65)
    for r in results:
        print(f"{r['method']:<10} {r['lr']:<10.0e} {r['med_learning']:>+10.1f} {r['med_forgetting']:>+11.1f} {r['legal_learning']:>+12.1f} {r['ref_s2']:>8.1f}")

    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_learning.json", "w") as f:
        json.dump({"baseline": {"med": base_med, "legal": base_legal, "ref": base_ref}, "results": results}, f, indent=2)
    output_volume.commit(); model_volume.commit()


@app.local_entrypoint()
def main():
    print("Running learning vs forgetting sweep (5 LRs × 2 methods × 2 stages)...")
    sweep.remote()
    print("Done.")
