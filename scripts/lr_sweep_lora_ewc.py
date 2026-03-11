"""Targeted sweep for LoRA (lower LRs) and EWC (2-stage with lambda tuning).

LoRA: test 1e-6 to 1e-5 range (previous sweep showed 5e-5+ is too high)
EWC: run 2 stages (medical then legal) so the Fisher penalty actually activates,
     test multiple lambda values at a fixed LR.

Both run in parallel on separate GPUs.

Usage:
    uv run modal run scripts/lr_sweep_lora_ewc.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sweep-lora-ewc")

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


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_lora(
    n_train: int = 1000,
    n_eval: int = 50,
    epochs: int = 1,
    batch_size: int = 4,
    max_seq_len: int = 256,
) -> list[dict]:
    """Sweep LoRA at lower LR values."""
    import copy
    import os
    os.environ["HF_HOME"] = "/cache"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import LoRATrainer

    device = "cuda"
    lr_values = [1e-6, 3e-6, 1e-5, 3e-5]
    rank_values = [8, 16]

    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    data = load_domain("medical", n_train=n_train, n_eval=n_eval, n_ref=200)
    eval_texts = data.eval_texts[:n_eval]
    ref_texts = data.reference_texts[:50]
    train_dl = make_dataloader(data.train_texts, tokenizer, max_length=max_seq_len, batch_size=batch_size)
    stage_cfg = StageConfig(name="medical", epochs=epochs, batch_size=batch_size, gradient_accumulation_steps=4)

    base_domain_ppl = evaluate_perplexity(model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
    base_ref_ppl = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"Baseline: domain={base_domain_ppl:.1f}, ref={base_ref_ppl:.1f}")

    results = []
    for rank in rank_values:
        for lr in lr_values:
            print(f"\n--- LoRA rank={rank} LR={lr:.0e} ---")
            model.load_state_dict(base_state)
            model.gradient_checkpointing_enable()

            config = ExperimentConfig()
            config.training.lora_lr = lr
            config.training.lora_rank = rank
            config.training.lora_alpha = rank * 2

            trainer = LoRATrainer(model, tokenizer, config, device=device)
            train_result = trainer.train_stage(train_dl, stage_cfg)

            domain_ppl = evaluate_perplexity(trainer.model, tokenizer, eval_texts, max_seq_len=max_seq_len, device=device)
            ref_ppl = evaluate_perplexity(trainer.model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)

            result = {
                "method": "lora", "lr": lr, "rank": rank,
                "train_loss": train_result["loss"],
                "domain_ppl": domain_ppl, "ref_ppl": ref_ppl,
                "domain_delta": domain_ppl - base_domain_ppl,
                "ref_delta": ref_ppl - base_ref_ppl,
            }
            results.append(result)
            print(f"  loss={train_result['loss']:.4f}, domain={domain_ppl:.1f} (Δ{domain_ppl - base_domain_ppl:+.1f}), ref={ref_ppl:.1f} (Δ{ref_ppl - base_ref_ppl:+.1f})")

            model = trainer.merge_and_unload()
            base_state = copy.deepcopy(model.state_dict())

    model_volume.commit()
    return results


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_ewc(
    n_train: int = 1000,
    n_eval: int = 50,
    epochs: int = 1,
    batch_size: int = 4,
    max_seq_len: int = 256,
) -> list[dict]:
    """Sweep EWC lambda on 2 stages (medical -> legal) so Fisher penalty activates.

    Stage 1: train on medical, compute Fisher.
    Stage 2: train on legal with EWC penalty, evaluate retention of medical.
    """
    import copy
    import os
    os.environ["HF_HOME"] = "/cache"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import EWCTrainer, VanillaTrainer

    device = "cuda"
    lr = 2e-7
    lambda_values = [10.0, 100.0, 1000.0, 10000.0]

    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    medical = load_domain("medical", n_train=n_train, n_eval=n_eval, n_ref=200)
    legal = load_domain("legal", n_train=n_train, n_eval=n_eval, n_ref=200)

    med_eval = medical.eval_texts[:n_eval]
    legal_eval = legal.eval_texts[:n_eval]
    ref_texts = medical.reference_texts[:50]

    med_dl = make_dataloader(medical.train_texts, tokenizer, max_length=max_seq_len, batch_size=batch_size)
    legal_dl = make_dataloader(legal.train_texts, tokenizer, max_length=max_seq_len, batch_size=batch_size)
    stage1_cfg = StageConfig(name="medical", epochs=epochs, batch_size=batch_size, gradient_accumulation_steps=4)
    stage2_cfg = StageConfig(name="legal", epochs=epochs, batch_size=batch_size, gradient_accumulation_steps=4)

    base_med_ppl = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_seq_len, device=device)
    base_legal_ppl = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=max_seq_len, device=device)
    base_ref_ppl = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"Baseline: medical={base_med_ppl:.1f}, legal={base_legal_ppl:.1f}, ref={base_ref_ppl:.1f}")

    # Also run vanilla 2-stage as reference
    print(f"\n=== Vanilla 2-stage (LR={lr}) ===")
    model.load_state_dict(base_state)
    model.gradient_checkpointing_enable()
    config = ExperimentConfig()
    config.plasticity.lr_base = lr

    vanilla = VanillaTrainer(model, tokenizer, config, device=device)
    vanilla.train_stage(med_dl, stage1_cfg)
    med_after_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_seq_len, device=device)
    print(f"  After stage 1 (medical): med_ppl={med_after_s1:.1f}")

    vanilla2 = VanillaTrainer(model, tokenizer, config, device=device)
    vanilla2.train_stage(legal_dl, stage2_cfg)
    van_med_ppl = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_seq_len, device=device)
    van_legal_ppl = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=max_seq_len, device=device)
    van_ref_ppl = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"  After stage 2 (legal): med_ppl={van_med_ppl:.1f}, legal_ppl={van_legal_ppl:.1f}, ref_ppl={van_ref_ppl:.1f}")

    results = [{
        "method": "vanilla_2stage", "lr": lr, "ewc_lambda": 0,
        "med_ppl_after_s2": van_med_ppl, "legal_ppl_after_s2": van_legal_ppl,
        "ref_ppl_after_s2": van_ref_ppl,
        "med_retention": van_med_ppl - med_after_s1,
    }]

    # EWC with different lambdas
    for lam in lambda_values:
        print(f"\n=== EWC lambda={lam} LR={lr} ===")
        model.load_state_dict(base_state)
        model.gradient_checkpointing_enable()

        config = ExperimentConfig()
        config.training.ewc_lr = lr
        config.training.ewc_lambda = lam

        # Stage 1: train on medical
        ewc_trainer = EWCTrainer(model, tokenizer, config, device=device)
        ewc_trainer.train_stage(med_dl, stage1_cfg)
        med_after_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_seq_len, device=device)
        print(f"  After stage 1: med_ppl={med_after_s1:.1f}")

        # Compute Fisher on medical data
        fisher_dl = make_dataloader(medical.train_texts[:200], tokenizer,
                                    max_length=max_seq_len, batch_size=batch_size, shuffle=False)
        ewc_trainer.compute_fisher(fisher_dl)
        fisher_sum = sum(v.sum().item() for v in ewc_trainer.fisher.values())
        print(f"  Fisher sum: {fisher_sum:.2e}")

        # Stage 2: train on legal with EWC penalty
        ewc_trainer.optimizer = ewc_trainer._build_optimizer()
        s2_result = ewc_trainer.train_stage(legal_dl, stage2_cfg)

        ewc_med_ppl = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_seq_len, device=device)
        ewc_legal_ppl = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=max_seq_len, device=device)
        ewc_ref_ppl = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)

        print(f"  After stage 2: med_ppl={ewc_med_ppl:.1f}, legal_ppl={ewc_legal_ppl:.1f}, ref_ppl={ewc_ref_ppl:.1f}")
        print(f"  EWC loss component: {s2_result.get('ewc_loss', 0):.6f}")
        print(f"  Medical retention (vs post-s1): {ewc_med_ppl - med_after_s1:+.1f}")

        results.append({
            "method": "ewc", "lr": lr, "ewc_lambda": lam,
            "med_ppl_after_s2": ewc_med_ppl, "legal_ppl_after_s2": ewc_legal_ppl,
            "ref_ppl_after_s2": ewc_ref_ppl,
            "med_retention": ewc_med_ppl - med_after_s1,
            "ewc_loss": s2_result.get("ewc_loss", 0),
            "fisher_sum": fisher_sum,
        })

    model_volume.commit()
    return results


@app.local_entrypoint()
def main():
    import json

    print("Launching LoRA sweep + EWC 2-stage sweep in PARALLEL (2 GPUs)...")

    lora_future = sweep_lora.spawn()
    ewc_future = sweep_ewc.spawn()

    # Collect
    lora_results = lora_future.get()
    print("\n=== LoRA RESULTS ===")
    print(f"{'Rank':<6} {'LR':<12} {'Domain PPL':>12} {'Ref PPL':>12} {'Domain Δ':>12} {'Ref Δ':>12}")
    print("-" * 66)
    for r in lora_results:
        print(f"{r['rank']:<6} {r['lr']:<12.0e} {r['domain_ppl']:>12.1f} {r['ref_ppl']:>12.1f} {r['domain_delta']:>+12.1f} {r['ref_delta']:>+12.1f}")

    ewc_results = ewc_future.get()
    print("\n=== EWC 2-STAGE RESULTS (medical -> legal) ===")
    print(f"{'Lambda':<10} {'Med PPL':>10} {'Legal PPL':>10} {'Ref PPL':>10} {'Med Retain':>12} {'EWC Loss':>12}")
    print("-" * 66)
    for r in ewc_results:
        lam = r.get("ewc_lambda", 0)
        method = r["method"]
        print(f"{method if lam == 0 else lam:<10} {r['med_ppl_after_s2']:>10.1f} {r['legal_ppl_after_s2']:>10.1f} {r['ref_ppl_after_s2']:>10.1f} {r['med_retention']:>+12.1f} {r.get('ewc_loss', 0):>12.6f}")

    all_results = {"lora": lora_results, "ewc": ewc_results}
    import os
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/lr_sweep_lora_ewc.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved to outputs/lr_sweep_lora_ewc.json")
