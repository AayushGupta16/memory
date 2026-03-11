"""Full multi-stage SGN experiment across 6 domains.

Runs all specified methods through the same sequential pipeline,
evaluating on ALL prior domains after each stage. Results are saved
as JSON, CSV, and human-readable summary.

Methods:
  - vanilla: Standard full fine-tuning (AdamW, uniform LR)
  - sgn: SAE-Guided Neuroplasticity (per-weight update masking)
  - ewc: Elastic Weight Consolidation (Fisher penalty)
  - lora: Low-Rank Adaptation via peft

Usage:
    uv run modal run scripts/run_experiment.py
    uv run modal run scripts/run_experiment.py --n-train 1000 --epochs 1
    uv run modal run scripts/run_experiment.py --methods "vanilla,sgn,ewc,lora"
"""

from __future__ import annotations

import modal

app = modal.App("sgn-experiment")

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

DOMAINS = ["medical", "legal", "code", "creative_writing", "math", "safety"]


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 8,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_experiment(
    n_train: int = 1000,
    n_eval: int = 50,
    n_ref: int = 200,
    epochs: int = 1,
    batch_size: int = 4,
    max_seq_len: int = 256,
    methods_str: str = "vanilla,sgn,ewc,lora",
):
    import copy
    import json
    import os
    os.environ["HF_HOME"] = "/cache"

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import RetentionMatrix, StageEvalResult, evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask, summarize_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.results import ExperimentResults, MethodResult
    from sgn.sae_analysis import (
        classify_features,
        collect_sae_activation_frequencies,
        get_sae_hook_layer,
        load_sae,
    )
    from sgn.trainer import EWCTrainer, LoRATrainer, SGNTrainer, VanillaTrainer

    methods = [m.strip() for m in methods_str.split(",")]
    device = "cuda"
    config = ExperimentConfig()

    print(f"Methods: {methods}")
    print(f"Domains: {DOMAINS}")
    print(f"n_train={n_train}, epochs={epochs}, max_seq_len={max_seq_len}")

    # ---- Load model + tokenizer ----
    print("\n=== Loading Gemma 2 2B ===")
    base_model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(base_model.state_dict())

    # ---- Load SAE (for SGN) ----
    sae = None
    sae_layer = None
    if "sgn" in methods:
        print("=== Loading Gemma Scope SAE ===")
        sae = load_sae(device=device)
        sae_layer = get_sae_hook_layer(sae)
        print(f"SAE: layer={sae_layer}, d_sae={sae.cfg.d_sae}")

    # ---- Load all domain data ----
    print(f"\n=== Loading all {len(DOMAINS)} domains ===")
    domain_data = {}
    for domain in DOMAINS:
        data = load_domain(domain, n_train=n_train, n_eval=n_eval, n_ref=n_ref)
        domain_data[domain] = data
        print(f"  {domain}: {len(data.train_texts)} train, {len(data.eval_texts)} eval")

    eval_texts_by_domain = {d: domain_data[d].eval_texts for d in DOMAINS}
    ref_texts = domain_data[DOMAINS[0]].reference_texts[:50]

    # ---- Baseline evaluation ----
    print("\n=== Baseline evaluation ===")
    baseline_ppls = {}
    for domain in DOMAINS:
        ppl = evaluate_perplexity(base_model, tokenizer, eval_texts_by_domain[domain],
                                  max_seq_len=max_seq_len, device=device)
        baseline_ppls[domain] = ppl
        print(f"  {domain}: {ppl:.2f}")
    ref_baseline_ppl = evaluate_perplexity(base_model, tokenizer, ref_texts,
                                           max_seq_len=max_seq_len, device=device)
    print(f"  reference: {ref_baseline_ppl:.2f}")

    experiment = ExperimentResults(
        domains=DOMAINS,
        baseline_ppls=baseline_ppls,
        ref_baseline_ppl=ref_baseline_ppl,
        config={
            "n_train": n_train, "n_eval": n_eval, "epochs": epochs,
            "max_seq_len": max_seq_len, "batch_size": batch_size,
            "lr_base": config.plasticity.lr_base,
            "lr_plastic": config.plasticity.lr_plastic,
            "lr_crystallized": config.plasticity.lr_crystallized,
        },
    )

    # ---- Run each method ----
    for method in methods:
        print(f"\n{'#' * 70}")
        print(f"# METHOD: {method.upper()}")
        print(f"{'#' * 70}")

        base_model.load_state_dict(base_state)
        base_model.gradient_checkpointing_enable()

        retention = RetentionMatrix(domain_names=DOMAINS)
        plasticity_map = PlasticityMap(n_features=sae.cfg.d_sae if sae else 16384)
        stage_results = []
        ref_ppls = []

        ewc_trainer = None
        lora_trainer = None

        for stage_idx, domain in enumerate(DOMAINS):
            print(f"\n{'=' * 60}")
            print(f"Stage {stage_idx + 1}/{len(DOMAINS)}: {domain} [{method}]")
            print(f"{'=' * 60}")

            data = domain_data[domain]
            train_dl = make_dataloader(data.train_texts, tokenizer,
                                       max_length=max_seq_len, batch_size=batch_size)
            stage_cfg = StageConfig(
                name=domain, epochs=epochs, batch_size=batch_size,
                gradient_accumulation_steps=4,
            )

            # ---- Build trainer ----
            lr_masks = {}
            if method == "sgn" and sae is not None:
                print("  SAE contrastive analysis...")
                stage_acts, stage_freqs = collect_sae_activation_frequencies(
                    base_model, tokenizer, sae, data.train_texts[:200],
                    sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
                )
                ref_acts, _ = collect_sae_activation_frequencies(
                    base_model, tokenizer, sae, data.reference_texts[:200],
                    sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
                )
                prev_cryst = plasticity_map.get_crystallized_for_next_stage()
                classification = classify_features(
                    stage_acts, ref_acts, config.plasticity,
                    previously_crystallized=prev_cryst, stage_frequencies=stage_freqs,
                )
                print(f"  Plastic: {len(classification.plastic_indices)}, "
                      f"Crystallized: {len(classification.crystallized_indices)} "
                      f"(prev: {len(prev_cryst)})")
                lr_masks = build_lr_mask(base_model, sae, classification, config.plasticity,
                                        sae_layer, device=device)
                plasticity_map.update_after_stage(domain, classification)
                trainer = SGNTrainer(base_model, tokenizer, config, lr_masks=lr_masks, device=device)

            elif method == "ewc":
                if ewc_trainer is None:
                    ewc_trainer = EWCTrainer(base_model, tokenizer, config, device=device)
                else:
                    ewc_trainer.optimizer = ewc_trainer._build_optimizer()
                trainer = ewc_trainer

            elif method == "lora":
                if lora_trainer is not None:
                    base_model = lora_trainer.merge_and_unload()
                lora_trainer = LoRATrainer(base_model, tokenizer, config, device=device)
                trainer = lora_trainer

            else:
                trainer = VanillaTrainer(base_model, tokenizer, config, device=device)

            # ---- Train ----
            print(f"  Training ({n_train} samples, {epochs} epochs)...")
            train_result = trainer.train_stage(train_dl, stage_cfg)
            print(f"  Train loss: {train_result['loss']:.4f}")

            # For EWC, compute Fisher after training
            if method == "ewc" and ewc_trainer is not None:
                print("  Computing Fisher information...")
                eval_dl = make_dataloader(data.train_texts[:200], tokenizer,
                                          max_length=max_seq_len, batch_size=batch_size, shuffle=False)
                ewc_trainer.compute_fisher(eval_dl)

            # For LoRA, merge before evaluation
            eval_model = base_model
            if method == "lora" and lora_trainer is not None:
                eval_model = lora_trainer.model

            # ---- Evaluate on all domains seen so far ----
            print(f"  Evaluating on {stage_idx + 1} domains + reference...")
            domain_scores = {}
            for eval_domain in DOMAINS[:stage_idx + 1]:
                ppl = evaluate_perplexity(eval_model, tokenizer,
                                          eval_texts_by_domain[eval_domain],
                                          max_seq_len=max_seq_len, device=device)
                domain_scores[eval_domain] = ppl

            ref_ppl = evaluate_perplexity(eval_model, tokenizer, ref_texts,
                                          max_seq_len=max_seq_len, device=device)
            ref_ppls.append(ref_ppl)

            retention.add_result(StageEvalResult(
                stage_idx=stage_idx, stage_name=domain, domain_scores=domain_scores,
            ))

            print(f"  Results after stage {stage_idx + 1} ({domain}):")
            for d, ppl in domain_scores.items():
                bl = baseline_ppls[d]
                print(f"    {d:20s}: {ppl:>10.1f}  (baseline: {bl:.1f}, Δ: {ppl - bl:+.1f})")
            print(f"    {'reference':20s}: {ref_ppl:>10.1f}  (baseline: {ref_baseline_ppl:.1f}, Δ: {ref_ppl - ref_baseline_ppl:+.1f})")

            stage_results.append({
                "stage_idx": stage_idx,
                "domain": domain,
                "train_loss": train_result["loss"],
                "domain_ppls": domain_scores,
                "ref_ppl": ref_ppl,
            })

        # ---- Store method results ----
        avg_ret = retention.average_retention()
        experiment.methods[method] = MethodResult(
            method=method,
            retention_matrix=retention.to_numpy().tolist(),
            avg_retention=avg_ret,
            stage_results=stage_results,
            ref_ppls=ref_ppls,
        )

        print(f"\n  {method} avg retention per stage: {[f'{r:.1f}' for r in avg_ret]}")

        # For LoRA, merge back for next method's clean reset
        if method == "lora" and lora_trainer is not None:
            base_model = lora_trainer.merge_and_unload()
            base_state = copy.deepcopy(base_model.state_dict())

        # Save plasticity map for SGN
        if method == "sgn":
            plasticity_map.save("/outputs/plasticity_map.json")

    # ---- Save all results ----
    print(f"\n{'#' * 70}")
    print("# SAVING RESULTS")
    print(f"{'#' * 70}")
    experiment.save_all("/outputs")

    # Print the summary file
    summary_path = "/outputs/summary.txt"
    with open(summary_path) as f:
        print(f.read())

    output_volume.commit()
    model_volume.commit()

    return {m: {"avg_retention": r.avg_retention, "ref_ppls": r.ref_ppls}
            for m, r in experiment.methods.items()}


@app.local_entrypoint()
def main(
    n_train: int = 1000,
    epochs: int = 1,
    methods: str = "vanilla,sgn,ewc,lora",
):
    print(f"Launching experiment: methods={methods}, n_train={n_train}, epochs={epochs}")
    result = run_experiment.remote(
        n_train=n_train, epochs=epochs, methods_str=methods,
    )
    print("\nFinal results:")
    for method, data in result.items():
        print(f"\n  {method}:")
        print(f"    avg_retention: {data['avg_retention']}")
        print(f"    ref_ppls:      {data['ref_ppls']}")
