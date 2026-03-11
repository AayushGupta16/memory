"""EWC sweep at 7K with fixed Fisher accumulation + cosine scheduling.

Tests LR × lambda combinations on 2 stages (medical → legal).

Usage:
    uv run modal run scripts/sweep_ewc_7k.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sweep-ewc-7k")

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


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 4,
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
    n_train = 7000

    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device
    )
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
    base_legal = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
    base_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
    print(f"Baseline: med={base_med:.1f}, legal={base_legal:.1f}, ref={base_ref:.1f}")

    # Vanilla 2-stage reference
    print("\n=== Vanilla 2-stage @ 5e-8 ===")
    model.load_state_dict(base_state)
    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()
    cfg.plasticity.lr_base = 5e-8
    v1 = VanillaTrainer(model, tokenizer, cfg, device=device)
    v1.train_stage(med_dl, s1)
    van_med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
    v2 = VanillaTrainer(model, tokenizer, cfg, device=device)
    v2.train_stage(legal_dl, s2)
    van_med = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
    van_legal = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
    van_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
    print(
        f"  After S2: med={van_med:.1f} (ret={van_med - van_med_s1:+.1f}), legal={van_legal:.1f}, ref={van_ref:.1f}"
    )

    results = [
        {
            "method": "vanilla",
            "lr": 5e-8,
            "ewc_lambda": 0,
            "med_s1": van_med_s1,
            "med_s2": van_med,
            "legal_s2": van_legal,
            "ref_s2": van_ref,
            "med_retention": van_med - van_med_s1,
        }
    ]

    # EWC sweep: LR × lambda
    configs = [
        (5e-8, 1e6),
        (5e-8, 1e8),
        (5e-8, 1e10),
        (1e-7, 1e6),
        (1e-7, 1e8),
        (1e-7, 1e10),
        (2e-7, 1e6),
        (2e-7, 1e8),
        (2e-7, 1e10),
    ]

    for lr, lam in configs:
        print(f"\n=== EWC lr={lr:.0e} lambda={lam:.0e} ===")
        model.load_state_dict(base_state)
        model.gradient_checkpointing_enable()

        cfg = ExperimentConfig()
        cfg.training.ewc_lr = lr
        cfg.training.ewc_lambda = lam

        ewc = EWCTrainer(model, tokenizer, cfg, device=device)
        ewc.train_stage(med_dl, s1)
        med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)

        fisher_dl = make_dataloader(
            medical.train_texts[:500], tokenizer, max_length=256, batch_size=4, shuffle=False
        )
        ewc.compute_fisher(fisher_dl, n_samples=100)

        ewc.optimizer = ewc._build_optimizer()
        s2_result = ewc.train_stage(legal_dl, s2)

        med_s2 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=256, device=device)
        legal_s2 = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=256, device=device)
        ref_s2 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=256, device=device)
        retention = med_s2 - med_s1

        print(
            f"  S1 med={med_s1:.1f}, S2 med={med_s2:.1f} (ret={retention:+.1f}), legal={legal_s2:.1f}, ref={ref_s2:.1f}"
        )
        print(f"  EWC loss: {s2_result.get('ewc', 0):.6f}")

        results.append(
            {
                "method": "ewc",
                "lr": lr,
                "ewc_lambda": lam,
                "med_s1": med_s1,
                "med_s2": med_s2,
                "legal_s2": legal_s2,
                "ref_s2": ref_s2,
                "med_retention": retention,
                "ewc_loss_final": s2_result.get("ewc", 0),
            }
        )

    # Summary
    print(f"\n{'=' * 90}")
    print("EWC 7K SWEEP (2-stage: medical → legal)")
    print(f"{'=' * 90}")
    print(
        f"{'Method':<8} {'LR':<10} {'Lambda':<10} {'MedS1':>8} {'MedS2':>8} {'Legal':>8} {'Ref':>8} {'MedRet':>8} {'EWCLoss':>10}"
    )
    print("-" * 82)
    for r in results:
        print(
            f"{r['method']:<8} {r['lr']:<10.0e} {r['ewc_lambda']:<10.0e} "
            f"{r['med_s1']:>8.1f} {r['med_s2']:>8.1f} {r['legal_s2']:>8.1f} {r['ref_s2']:>8.1f} "
            f"{r['med_retention']:>+8.1f} {r.get('ewc_loss_final', 0):>10.6f}"
        )

    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_ewc_7k.json", "w") as f:
        json.dump(
            {
                "baseline": {"med": base_med, "legal": base_legal, "ref": base_ref},
                "results": results,
            },
            f,
            indent=2,
        )
    output_volume.commit()
    model_volume.commit()
    print("\nSaved to /outputs/sweep_ewc_7k.json")


@app.local_entrypoint()
def main():
    print("Running EWC 7K sweep (9 configs + vanilla baseline)...")
    sweep.remote()
    print("Done.")
