"""Quick EWC 1K sweep with fixed implementation.

Tests LR × lambda grid on 2 stages, 1K samples.
Also prints the actual EWC loss magnitude so we can calibrate.

Usage:
    uv run modal run scripts/sweep_ewc_1k.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sweep-ewc-1k")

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
    image=image, gpu="A100-80GB", timeout=3600 * 2,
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
    from sgn.trainer import EWCTrainer, VanillaTrainer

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

    # Calibration: train S1, compute Fisher, then do a few S2 steps
    # to measure what EWC penalty looks like AFTER weights have moved
    print("\n=== Calibration: measuring EWC penalty after training ===")
    model.load_state_dict(base_state); model.gradient_checkpointing_enable()
    cfg = ExperimentConfig(); cfg.training.ewc_lr = 1e-7; cfg.training.ewc_lambda = 1.0
    cal_ewc = EWCTrainer(model, tokenizer, cfg, device=device)
    cal_ewc.train_stage(med_dl, s1)
    fisher_dl = make_dataloader(medical.train_texts[:200], tokenizer, max_length=256, batch_size=4, shuffle=False)
    cal_ewc.compute_fisher(fisher_dl, n_samples=50)

    # Train a few steps on legal so weights actually move from anchor
    cal_ewc.optimizer = cal_ewc._build_optimizer()
    short_s2 = StageConfig(name="legal_cal", epochs=1, batch_size=4, gradient_accumulation_steps=4)
    cal_result = cal_ewc.train_stage(legal_dl, short_s2)

    # Now measure what the penalty is after full S2 training
    raw_ewc = cal_ewc._compute_ewc_loss().item()
    ce_loss = cal_result["loss"]
    print(f"  CE loss after S2: {ce_loss:.4f}")
    print(f"  Raw EWC penalty after S2 (lambda=1): {raw_ewc:.2e}")
    if raw_ewc > 0:
        print(f"  To make EWC = 25% of CE, need lambda ≈ {ce_loss * 0.25 / raw_ewc:.2e}")

    # Compute target lambda so EWC penalty is ~25% of CE
    if raw_ewc > 1e-30:
        target_ratio = ce_loss * 0.25 / raw_ewc
    else:
        print("  WARNING: EWC penalty still zero after training, using fallback")
        target_ratio = 1e5

    lambdas = [target_ratio * 0.01, target_ratio * 0.1, target_ratio, target_ratio * 10, target_ratio * 100]
    lrs = [5e-8, 1e-7, 2e-7]

    print(f"\n  Target lambda: {target_ratio:.2e}")
    print(f"  Lambda range: {[f'{l:.1e}' for l in lambdas]}")

    # Vanilla baselines
    vanilla_results = []
    for lr in lrs:
        model.load_state_dict(base_state); model.gradient_checkpointing_enable()
        cfg = ExperimentConfig(); cfg.plasticity.lr_base = lr
        v = VanillaTrainer(model, tokenizer, cfg, device=device)
        v.train_stage(med_dl, s1)
        vm1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
        v2 = VanillaTrainer(model, tokenizer, cfg, device=device)
        v2.train_stage(legal_dl, s2)
        vm2 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
        vr = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
        vanilla_results.append({"lr": lr, "med_s1": vm1, "med_s2": vm2, "ref": vr, "retention": vm2 - vm1})
        print(f"Vanilla lr={lr:.0e}: ret={vm2 - vm1:+.1f}")

    # EWC grid
    results = []
    for lr in lrs:
        for lam in lambdas:
            torch.cuda.empty_cache()
            print(f"\n--- EWC lr={lr:.0e} lambda={lam:.1e} ---")
            model.load_state_dict(base_state); model.gradient_checkpointing_enable()
            cfg = ExperimentConfig(); cfg.training.ewc_lr = lr; cfg.training.ewc_lambda = lam

            ewc = EWCTrainer(model, tokenizer, cfg, device=device)
            ewc.train_stage(med_dl, s1)
            med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)

            f_dl = make_dataloader(medical.train_texts[:200], tokenizer, max_length=256, batch_size=4, shuffle=False)
            ewc.compute_fisher(f_dl, n_samples=50)
            ewc.optimizer = ewc._build_optimizer()
            s2_res = ewc.train_stage(legal_dl, s2)

            med_s2 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
            legal_s2 = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
            ref_s2 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
            retention = med_s2 - med_s1
            ewc_final = s2_res.get("ewc", 0)

            r = {"lr": lr, "lambda": lam, "med_s1": med_s1, "med_s2": med_s2,
                 "legal_s2": legal_s2, "ref_s2": ref_s2, "retention": retention,
                 "ewc_loss": ewc_final, "ewc_ce_ratio": ewc_final / max(ce_loss, 1e-10)}
            results.append(r)
            print(f"  ret={retention:+.1f}, ewc_loss={ewc_final:.4f}, ewc/ce={r['ewc_ce_ratio']:.1%}")

    # Summary
    print(f"\n{'='*95}")
    print("EWC 1K SWEEP (fixed implementation)")
    print(f"{'='*95}")
    print(f"Raw EWC penalty at lambda=1: {raw_ewc:.2e}, CE: {ce_loss:.4f}")
    print(f"\nVanilla baselines:")
    for v in vanilla_results:
        print(f"  lr={v['lr']:.0e}: retention={v['retention']:+.1f}")
    print(f"\n{'LR':<10} {'Lambda':<12} {'MedS1':>7} {'MedS2':>7} {'Legal':>7} {'Ref':>7} {'Ret':>7} {'EWC':>8} {'EWC/CE':>8}")
    print("-" * 82)
    for r in sorted(results, key=lambda x: x["retention"]):
        print(f"{r['lr']:<10.0e} {r['lambda']:<12.1e} {r['med_s1']:>7.1f} {r['med_s2']:>7.1f} "
              f"{r['legal_s2']:>7.1f} {r['ref_s2']:>7.1f} {r['retention']:>+7.1f} "
              f"{r['ewc_loss']:>8.4f} {r['ewc_ce_ratio']:>7.1%}")

    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_ewc_1k.json", "w") as f:
        json.dump({"raw_ewc": raw_ewc, "ce_loss": ce_loss, "target_lambda": target_ratio,
                   "vanilla": vanilla_results, "results": results}, f, indent=2)
    output_volume.commit(); model_volume.commit()


@app.local_entrypoint()
def main():
    print("Running EWC 1K calibration sweep...")
    sweep.remote()
    print("Done.")
