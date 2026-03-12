"""Full multi-stage SGN experiment across 6 domains.

Each method runs on its own GPU in parallel. Results are collected
and saved as JSON, CSV, and human-readable summary.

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

# Dev domains (used for hyperparameter tuning — report separately)
DEV_DOMAINS = ["medical", "legal"]
# Test domains (held-out — main reported results)
TEST_DOMAINS = ["code", "creative_writing", "math", "safety", "finance", "science"]
# Full pipeline runs dev then test
DOMAINS = DEV_DOMAINS + TEST_DOMAINS


# ---------------------------------------------------------------------------
# Per-method worker: runs one method through all 6 stages on its own GPU
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_method(
    method: str,
    n_train: int = 1000,
    n_eval: int = 50,
    n_ref: int = 200,
    epochs: int = 1,
    batch_size: int = 4,
    max_seq_len: int = 256,
) -> dict:
    """Run one method through all 6 sequential stages on a single GPU."""
    import json
    import os
    os.environ["HF_HOME"] = "/cache"

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import RetentionMatrix, StageEvalResult, evaluate_perplexity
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
    config = ExperimentConfig()
    # All per-method LRs are set in config defaults (tuned via sweeps)

    print(f"\n{'#' * 70}")
    print(f"# METHOD: {method.upper()} (lr_base={config.plasticity.lr_base})")
    print(f"{'#' * 70}")

    # ---- Load model ----
    print("Loading Gemma 2 2B...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Load SAE if needed ----
    sae, sae_layer = None, None
    if method == "sgn":
        print("Loading Gemma Scope SAE...")
        sae = load_sae(device=device)
        sae_layer = get_sae_hook_layer(sae)

    # ---- Load all domain data ----
    print(f"Loading {len(DOMAINS)} domains (n_train={n_train})...")
    domain_data = {}
    for domain in DOMAINS:
        domain_data[domain] = load_domain(domain, n_train=n_train, n_eval=n_eval, n_ref=n_ref)

    eval_texts_by_domain = {d: domain_data[d].eval_texts for d in DOMAINS}
    ref_texts = domain_data[DOMAINS[0]].reference_texts[:50]

    # ---- Baseline evaluation ----
    print("Evaluating baseline...")
    baseline_ppls = {}
    for domain in DOMAINS:
        baseline_ppls[domain] = evaluate_perplexity(
            model, tokenizer, eval_texts_by_domain[domain],
            max_seq_len=max_seq_len, device=device,
        )
    ref_baseline_ppl = evaluate_perplexity(model, tokenizer, ref_texts,
                                           max_seq_len=max_seq_len, device=device)

    # ---- Run 6 stages ----
    model.gradient_checkpointing_enable()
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

        # ---- Build trainer for this stage ----
        if method == "sgn" and sae is not None:
            print("  SAE contrastive analysis...")
            stage_acts, stage_freqs = collect_sae_activation_frequencies(
                model, tokenizer, sae, data.train_texts[:200],
                sae_layer, max_seq_len=max_seq_len, batch_size=batch_size, device=device,
            )
            ref_acts, _ = collect_sae_activation_frequencies(
                model, tokenizer, sae, data.reference_texts[:200],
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
            lr_mask = build_lr_mask(model, sae, classification, config.plasticity,
                                   sae_layer, device=device)
            plasticity_map.update_after_stage(domain, classification)
            trainer = SGNTrainer(model, tokenizer, config, lr_mask=lr_mask, device=device)

        elif method == "ewc":
            if ewc_trainer is None:
                ewc_trainer = EWCTrainer(model, tokenizer, config, device=device)
            else:
                ewc_trainer.optimizer = ewc_trainer._build_optimizer()
            trainer = ewc_trainer

        elif method == "lora":
            if lora_trainer is not None:
                model = lora_trainer.merge_and_unload()
            lora_trainer = LoRATrainer(model, tokenizer, config, device=device)
            trainer = lora_trainer

        else:
            trainer = VanillaTrainer(model, tokenizer, config, device=device)

        # ---- Train ----
        print(f"  Training ({n_train} samples, {epochs} epochs)...")
        train_result = trainer.train_stage(train_dl, stage_cfg)
        print(f"  Train loss: {train_result['loss']:.4f}")

        # EWC: compute Fisher after training
        if method == "ewc" and ewc_trainer is not None:
            print("  Computing Fisher information...")
            fisher_dl = make_dataloader(data.train_texts[:200], tokenizer,
                                        max_length=max_seq_len, batch_size=batch_size, shuffle=False)
            ewc_trainer.compute_fisher(fisher_dl)

        # Eval model (LoRA needs the wrapped model)
        eval_model = model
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
            print(f"    {d:20s}: {ppl:>10.1f}  (Δ: {ppl - bl:+.1f})")
        print(f"    {'reference':20s}: {ref_ppl:>10.1f}  (Δ: {ref_ppl - ref_baseline_ppl:+.1f})")

        stage_results.append({
            "stage_idx": stage_idx, "domain": domain,
            "train_loss": train_result["loss"],
            "domain_ppls": domain_scores, "ref_ppl": ref_ppl,
        })

    # ---- Save per-method results ----
    avg_ret = retention.average_retention()
    result = {
        "method": method,
        "retention_matrix": retention.to_numpy().tolist(),
        "avg_retention": avg_ret,
        "stage_results": stage_results,
        "ref_ppls": ref_ppls,
        "baseline_ppls": baseline_ppls,
        "ref_baseline_ppl": ref_baseline_ppl,
    }

    os.makedirs("/outputs", exist_ok=True)
    with open(f"/outputs/result_{method}.json", "w") as f:
        json.dump(result, f, indent=2)

    if method == "sgn":
        plasticity_map.save(f"/outputs/plasticity_map_{method}.json")

    output_volume.commit()
    model_volume.commit()

    print(f"\n  {method} complete. Avg retention: {[f'{r:.1f}' for r in avg_ret]}")
    return result


# ---------------------------------------------------------------------------
# Orchestrator: launches all methods in parallel, collects results
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    timeout=3600 * 5,
    volumes={"/outputs": output_volume},
)
def collect_results(method_results: list[dict]) -> dict:
    """Collect results from parallel method runs, save combined output."""
    import json
    import os

    from sgn.results import ExperimentResults, MethodResult

    if not method_results:
        return {}

    first = method_results[0]
    domains = DOMAINS
    baseline_ppls = first.get("baseline_ppls", {})
    ref_baseline_ppl = first.get("ref_baseline_ppl", 0.0)

    experiment = ExperimentResults(
        domains=domains,
        baseline_ppls=baseline_ppls,
        ref_baseline_ppl=ref_baseline_ppl,
    )

    for r in method_results:
        experiment.methods[r["method"]] = MethodResult(
            method=r["method"],
            retention_matrix=r["retention_matrix"],
            avg_retention=r["avg_retention"],
            stage_results=r["stage_results"],
            ref_ppls=r["ref_ppls"],
        )

    experiment.save_all("/outputs")

    with open("/outputs/summary.txt") as f:
        print(f.read())

    output_volume.commit()
    return {m: {"avg_retention": r["avg_retention"], "ref_ppls": r["ref_ppls"]}
            for m, r in zip([r["method"] for r in method_results], method_results)}


@app.local_entrypoint()
def main(
    n_train: int = 7000,
    epochs: int = 1,
    methods: str = "vanilla,sgn,ewc,lora",
):
    method_list = [m.strip() for m in methods.split(",")]
    print(f"Launching {len(method_list)} methods IN PARALLEL: {method_list}")
    print(f"Config: n_train={n_train}, epochs={epochs}")
    print(f"Per-method LRs: SGN=1e-7 (5:1 ratio), Vanilla=5e-8, EWC=5e-8 (λ=5e8), LoRA=5e-8 (rank=4)")

    futures = []
    for method in method_list:
        futures.append(
            run_method.spawn(
                method=method,
                n_train=n_train,
                epochs=epochs,
            )
        )

    # Collect results as they finish
    print(f"\nWaiting for {len(futures)} parallel GPU jobs...")
    method_results = []
    for future in futures:
        result = future.get()
        print(f"  ✓ {result['method']} complete")
        method_results.append(result)

    # Combine and save
    print("\nCollecting and saving results...")
    final = collect_results.remote(method_results)

    print("\nFinal results:")
    for method, data in final.items():
        print(f"\n  {method}:")
        print(f"    avg_retention: {data['avg_retention']}")
        print(f"    ref_ppls:      {data['ref_ppls']}")
