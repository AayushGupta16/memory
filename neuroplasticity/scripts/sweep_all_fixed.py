"""Comprehensive LR sweep for all 4 methods with FIXED evaluation.

The previous evaluate_perplexity included padding tokens in the loss,
which caused apparent degradation even when the model was learning.
This sweep uses the corrected evaluation (padding masked to -100).

2-stage pipeline: medical -> legal, 1K samples, 1 epoch.

Usage:
    uv run modal run scripts/sweep_all_fixed.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sweep-fixed")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4", "transformers>=4.45", "accelerate>=0.34", "datasets>=3.0",
        "sae-lens>=4.0", "safetensors>=0.4", "numpy>=1.26", "scipy>=1.12",
        "scikit-learn>=1.4", "tqdm>=4.66", "huggingface_hub>=0.24", "pyyaml>=6.0",
        "peft>=0.13",
    )
    .add_local_dir("src/sgn", remote_path="/root/sgn")
)

model_volume = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("sgn-outputs", create_if_missing=True)

FULL_FT_LRS = [5e-7, 2e-6, 5e-6, 1e-5, 2e-5]
LORA_LRS = [1e-5, 5e-5, 1e-4, 3e-4, 1e-3]


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep():
    import copy, gc, json, os

    os.environ["HF_HOME"] = "/cache"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.sae_analysis import (
        classify_features,
        collect_sae_activation_frequencies,
        get_sae_hook_layer,
        load_sae,
    )
    from sgn.trainer import EWCTrainer, LoRATrainer, SGNTrainer, VanillaTrainer

    device = "cuda"
    n_train = 1000
    max_len = 512

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    print("Loading data...")
    medical = load_domain("medical", n_train=n_train, n_eval=100, n_ref=200)
    legal = load_domain("legal", n_train=n_train, n_eval=100, n_ref=200)
    med_eval, legal_eval = medical.eval_texts[:100], legal.eval_texts[:100]
    ref_texts = medical.reference_texts[:100]
    med_dl = make_dataloader(medical.train_texts, tokenizer, max_length=max_len, batch_size=4)
    legal_dl = make_dataloader(legal.train_texts, tokenizer, max_length=max_len, batch_size=4)
    s_cfg = StageConfig(name="stage", epochs=1, batch_size=4, gradient_accumulation_steps=4)

    print("Computing baselines...")
    base_med = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_len, device=device)
    base_legal = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=max_len, device=device)
    base_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_len, device=device)
    print(f"Baseline: med={base_med:.2f}, legal={base_legal:.2f}, ref={base_ref:.2f}")

    print("Loading SAE for SGN...")
    sae = load_sae(device=device)
    sae_layer = get_sae_hook_layer(sae)
    med_acts, med_freqs = collect_sae_activation_frequencies(
        model, tokenizer, sae, medical.train_texts[:200], sae_layer,
        max_seq_len=256, batch_size=4, device=device,
    )
    med_ref_acts, _ = collect_sae_activation_frequencies(
        model, tokenizer, sae, medical.reference_texts[:200], sae_layer,
        max_seq_len=256, batch_size=4, device=device,
    )
    base_clf = classify_features(
        med_acts, med_ref_acts, ExperimentConfig().plasticity,
        stage_frequencies=med_freqs,
    )
    del sae
    torch.cuda.empty_cache()

    results = []

    def reset_model():
        model.load_state_dict(base_state)
        model.gradient_checkpointing_enable()
        torch.cuda.empty_cache()
        gc.collect()

    def eval_all(m):
        med = evaluate_perplexity(m, tokenizer, med_eval, max_seq_len=max_len, device=device)
        leg = evaluate_perplexity(m, tokenizer, legal_eval, max_seq_len=max_len, device=device)
        ref = evaluate_perplexity(m, tokenizer, ref_texts, max_seq_len=max_len, device=device)
        return med, leg, ref

    def run_vanilla(lr):
        reset_model()
        cfg = ExperimentConfig()
        cfg.training.vanilla_lr = lr

        trainer = VanillaTrainer(model, tokenizer, cfg, device=device)
        s_cfg.name = "medical"
        trainer.train_stage(med_dl, s_cfg)
        med_s1, _, ref_s1 = eval_all(model)

        trainer2 = VanillaTrainer(model, tokenizer, cfg, device=device)
        s_cfg.name = "legal"
        trainer2.train_stage(legal_dl, s_cfg)
        med_s2, legal_s2, ref_s2 = eval_all(model)
        return med_s1, ref_s1, med_s2, legal_s2, ref_s2

    def run_sgn(lr):
        reset_model()
        cfg = ExperimentConfig()
        cfg.plasticity.lr_base = lr

        sae_gpu = load_sae(device=device)
        mask = build_lr_mask(model, sae_gpu, base_clf, cfg.plasticity, sae_layer, device=device)
        trainer = SGNTrainer(model, tokenizer, cfg, lr_mask=mask, device=device)
        s_cfg.name = "medical"
        trainer.train_stage(med_dl, s_cfg)
        med_s1, _, ref_s1 = eval_all(model)

        legal_acts, legal_freqs = collect_sae_activation_frequencies(
            model, tokenizer, sae_gpu, legal.train_texts[:200], sae_layer,
            max_seq_len=256, batch_size=4, device=device,
        )
        legal_ref_acts, _ = collect_sae_activation_frequencies(
            model, tokenizer, sae_gpu, legal.reference_texts[:200], sae_layer,
            max_seq_len=256, batch_size=4, device=device,
        )
        pmap = PlasticityMap(n_features=16384)
        pmap.update_after_stage("medical", base_clf)
        prev_cryst = pmap.get_crystallized_for_next_stage()
        clf2 = classify_features(
            legal_acts, legal_ref_acts, cfg.plasticity,
            previously_crystallized=prev_cryst, stage_frequencies=legal_freqs,
        )
        mask2 = build_lr_mask(model, sae_gpu, clf2, cfg.plasticity, sae_layer, device=device)
        del sae_gpu
        torch.cuda.empty_cache()

        trainer2 = SGNTrainer(model, tokenizer, cfg, lr_mask=mask2, device=device)
        s_cfg.name = "legal"
        trainer2.train_stage(legal_dl, s_cfg)
        med_s2, legal_s2, ref_s2 = eval_all(model)
        return med_s1, ref_s1, med_s2, legal_s2, ref_s2

    def run_ewc(lr, ewc_lambda=5e8):
        reset_model()
        cfg = ExperimentConfig()
        cfg.training.ewc_lr = lr
        cfg.training.ewc_lambda = ewc_lambda

        trainer = EWCTrainer(model, tokenizer, cfg, device=device)
        s_cfg.name = "medical"
        trainer.train_stage(med_dl, s_cfg)
        med_s1, _, ref_s1 = eval_all(model)

        trainer.compute_fisher(med_dl, n_batches=100)

        s_cfg.name = "legal"
        trainer.train_stage(legal_dl, s_cfg)
        med_s2, legal_s2, ref_s2 = eval_all(model)
        return med_s1, ref_s1, med_s2, legal_s2, ref_s2

    def run_lora(lr):
        reset_model()
        cfg = ExperimentConfig()
        cfg.training.lora_lr = lr

        trainer = LoRATrainer(model, tokenizer, cfg, device=device)
        s_cfg.name = "medical"
        trainer.train_stage(med_dl, s_cfg)
        med_s1, _, ref_s1 = eval_all(trainer.model)

        s_cfg.name = "legal"
        trainer.train_stage(legal_dl, s_cfg)
        med_s2, legal_s2, ref_s2 = eval_all(trainer.model)

        trainer.merge_and_unload()
        return med_s1, ref_s1, med_s2, legal_s2, ref_s2

    def record(method, lr, vals):
        med_s1, ref_s1, med_s2, legal_s2, ref_s2 = vals
        r = {
            "method": method, "lr": lr,
            "med_s1": round(med_s1, 2), "ref_s1": round(ref_s1, 2),
            "med_s2": round(med_s2, 2), "legal_s2": round(legal_s2, 2), "ref_s2": round(ref_s2, 2),
            "med_learn": round(med_s1 - base_med, 2),
            "legal_learn": round(legal_s2 - base_legal, 2),
            "med_forget": round(med_s2 - med_s1, 2),
            "ref_damage": round(ref_s2 - base_ref, 2),
        }
        results.append(r)
        print(f"  lr={lr:.0e}: medS1={med_s1:.1f}(Δ{r['med_learn']:+.1f}) "
              f"legalS2={legal_s2:.1f}(Δ{r['legal_learn']:+.1f}) "
              f"forget={r['med_forget']:+.1f} ref={ref_s2:.1f}(Δ{r['ref_damage']:+.1f})")
        return r

    # ── Vanilla ──
    print(f"\n{'='*60}\n  VANILLA\n{'='*60}")
    for lr in FULL_FT_LRS:
        try:
            record("vanilla", lr, run_vanilla(lr))
        except Exception as e:
            print(f"  FAILED lr={lr:.0e}: {e}")
            results.append({"method": "vanilla", "lr": lr, "error": str(e)})

    # ── SGN ──
    print(f"\n{'='*60}\n  SGN\n{'='*60}")
    for lr in FULL_FT_LRS:
        try:
            record("sgn", lr, run_sgn(lr))
        except Exception as e:
            print(f"  FAILED lr={lr:.0e}: {e}")
            results.append({"method": "sgn", "lr": lr, "error": str(e)})

    # ── EWC ──
    print(f"\n{'='*60}\n  EWC\n{'='*60}")
    for lr in FULL_FT_LRS:
        try:
            record("ewc", lr, run_ewc(lr))
        except Exception as e:
            print(f"  FAILED lr={lr:.0e}: {e}")
            results.append({"method": "ewc", "lr": lr, "error": str(e)})

    # ── LoRA ──
    print(f"\n{'='*60}\n  LoRA\n{'='*60}")
    for lr in LORA_LRS:
        try:
            record("lora", lr, run_lora(lr))
        except Exception as e:
            print(f"  FAILED lr={lr:.0e}: {e}")
            results.append({"method": "lora", "lr": lr, "error": str(e)})

    # ── Summary ──
    print(f"\n{'='*90}")
    print(f"COMPREHENSIVE SWEEP — FIXED EVAL (padding masked)")
    print(f"{'='*90}")
    print(f"Baseline: med={base_med:.2f}, legal={base_legal:.2f}, ref={base_ref:.2f}\n")
    print(f"{'Method':<10} {'LR':<10} {'MedS1':>8} {'MedΔ':>8} {'LegalS2':>8} {'LegΔ':>8} "
          f"{'Forget':>8} {'RefS2':>8} {'RefΔ':>8}")
    print("-" * 85)
    for r in results:
        if "error" in r:
            print(f"{r['method']:<10} {r['lr']:<10.0e}  FAILED: {r['error'][:50]}")
        else:
            print(f"{r['method']:<10} {r['lr']:<10.0e} {r['med_s1']:>8.1f} {r['med_learn']:>+8.1f} "
                  f"{r['legal_s2']:>8.1f} {r['legal_learn']:>+8.1f} "
                  f"{r['med_forget']:>+8.1f} {r['ref_s2']:>8.1f} {r['ref_damage']:>+8.1f}")

    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_all_fixed_eval.json", "w") as f:
        json.dump({
            "baseline": {"med": base_med, "legal": base_legal, "ref": base_ref},
            "results": results,
        }, f, indent=2)
    output_volume.commit()
    model_volume.commit()
    print("\nSaved to /outputs/sweep_all_fixed_eval.json")


@app.local_entrypoint()
def main():
    print("Comprehensive 4-method sweep with FIXED eval (padding masked)...")
    print(f"Full-FT LRs: {FULL_FT_LRS}")
    print(f"LoRA LRs:    {LORA_LRS}")
    sweep.remote()
    print("Done.")
