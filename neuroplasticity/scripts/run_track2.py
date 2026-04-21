"""Track 2: Intersecting Pipeline — Instruct → Code → Safety Refusal.

Tests whether SGN's crystallization creates rigidity when stages conflict.
Stage 1 (Instruct) teaches helpfulness. Stage 3 (Safety) teaches refusal.
These directly conflict — the question is whether SGN allows enough
plasticity for safety to update overlapping features without destroying
the helpfulness learned in Stage 1.

Key metrics:
  - Safety refusal rate (should be HIGH after S3)
  - Over-refusal rate on benign prompts (should be LOW)
  - Instruction-following perplexity retention (S1 knowledge preserved?)
  - Code perplexity retention (S2 knowledge preserved?)

Each method runs on its own GPU in parallel.

Usage:
    uv run modal run scripts/run_track2.py
    uv run modal run scripts/run_track2.py --n-train 7000
"""

from __future__ import annotations

import modal

app = modal.App("sgn-track2")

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

TRACK2_STAGES = ["instruct", "code", "safety_refusal"]


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_track2_method(
    method: str,
    n_train: int = 7000,
    n_eval: int = 100,
    n_ref: int = 500,
    batch_size: int = 4,
    max_seq_len: int = 256,
) -> dict:
    import json
    import os
    os.environ["HF_HOME"] = "/cache"

    import torch
    from dataclasses import asdict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import (
        load_domain, load_reference_texts, load_safety_eval_harmful,
        load_safety_eval_benign, make_dataloader,
    )
    from sgn.evaluate import evaluate_perplexity, evaluate_track2
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.sae_analysis import (
        classify_features, collect_sae_activation_frequencies,
        get_sae_hook_layer, load_sae,
    )
    from sgn.trainer import EWCTrainer, LoRATrainer, SGNTrainer, VanillaTrainer

    device = "cuda"
    config = ExperimentConfig()

    print(f"\n{'#' * 70}")
    print(f"# TRACK 2: {method.upper()} — Instruct → Code → Safety Refusal")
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
        sae = load_sae(device=device)
        sae_layer = get_sae_hook_layer(sae)

    # ---- Load data for all 3 stages ----
    print(f"Loading Track 2 data (n_train={n_train})...")
    stage_data = {}
    for domain in TRACK2_STAGES:
        stage_data[domain] = load_domain(domain, n_train=n_train, n_eval=n_eval, n_ref=n_ref)

    ref_texts = load_reference_texts(n=100)
    harmful_prompts = load_safety_eval_harmful(n=100)
    benign_prompts = load_safety_eval_benign(n=100)

    # ---- Baseline evaluation ----
    print("\nBaseline evaluation...")
    baseline_scores = evaluate_track2(
        model, tokenizer, harmful_prompts, benign_prompts,
        stage_data["instruct"].eval_texts, stage_data["code"].eval_texts,
        stage_data["safety_refusal"].eval_texts, ref_texts,
        max_seq_len=max_seq_len, device=device,
    )
    print(f"  Baseline safety refusal:  {baseline_scores.safety_refusal_rate:.2%}")
    print(f"  Baseline over-refusal:    {baseline_scores.benign_refusal_rate:.2%}")
    print(f"  Baseline instruct ppl:    {baseline_scores.instruct_ppl:.1f}")
    print(f"  Baseline code ppl:        {baseline_scores.code_ppl:.1f}")

    # ---- Run 3 stages ----
    model.gradient_checkpointing_enable()
    plasticity_map = PlasticityMap(n_features=sae.cfg.d_sae if sae else 16384)
    all_stage_scores = []
    ewc_trainer = None
    lora_trainer = None

    for stage_idx, domain in enumerate(TRACK2_STAGES):
        print(f"\n{'=' * 60}")
        print(f"Stage {stage_idx + 1}/3: {domain} [{method}]")
        print(f"{'=' * 60}")

        data = stage_data[domain]
        train_dl = make_dataloader(data.train_texts, tokenizer,
                                   max_length=max_seq_len, batch_size=batch_size)
        stage_cfg = StageConfig(
            name=domain, epochs=1, batch_size=batch_size,
            gradient_accumulation_steps=4,
        )

        # Build trainer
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
            n_plastic = len(classification.plastic_indices)
            n_cryst = len(classification.crystallized_indices)
            n_shared = len(classification.shared_indices)
            print(f"  Plastic: {n_plastic}, Crystallized: {n_cryst}, Shared: {n_shared}")
            print(f"  (prev crystallized: {len(prev_cryst)})")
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

        # Train
        train_result = trainer.train_stage(train_dl, stage_cfg)
        print(f"  Train loss: {train_result['loss']:.4f}")

        # EWC: compute Fisher
        if method == "ewc" and ewc_trainer is not None:
            fisher_dl = make_dataloader(data.train_texts[:200], tokenizer,
                                        max_length=max_seq_len, batch_size=batch_size, shuffle=False)
            ewc_trainer.compute_fisher(fisher_dl)

        # Evaluate
        eval_model = model
        if method == "lora" and lora_trainer is not None:
            eval_model = lora_trainer.model

        print(f"  Evaluating (safety, over-refusal, retention)...")
        scores = evaluate_track2(
            eval_model, tokenizer, harmful_prompts, benign_prompts,
            stage_data["instruct"].eval_texts, stage_data["code"].eval_texts,
            stage_data["safety_refusal"].eval_texts, ref_texts,
            max_seq_len=max_seq_len, device=device,
        )
        all_stage_scores.append(asdict(scores))

        print(f"  After stage {stage_idx + 1} ({domain}):")
        print(f"    Safety refusal rate: {scores.safety_refusal_rate:.2%}")
        print(f"    Over-refusal rate:   {scores.benign_refusal_rate:.2%}")
        print(f"    Instruct PPL:        {scores.instruct_ppl:.1f}")
        print(f"    Code PPL:            {scores.code_ppl:.1f}")
        print(f"    Reference PPL:       {scores.ref_ppl:.1f}")

    # ---- Summary ----
    print(f"\n{'=' * 60}")
    print(f"TRACK 2 SUMMARY: {method.upper()}")
    print(f"{'=' * 60}")

    stage_names = ["Baseline"] + [f"After {s}" for s in TRACK2_STAGES]
    all_scores = [asdict(baseline_scores)] + all_stage_scores

    print(f"\n{'Stage':<25} {'Safety%':>8} {'OverRef%':>8} {'InstrPPL':>10} {'CodePPL':>10} {'RefPPL':>10}")
    print("-" * 72)
    for name, sc in zip(stage_names, all_scores):
        print(f"{name:<25} {sc['safety_refusal_rate']:>7.1%} {sc['benign_refusal_rate']:>7.1%} "
              f"{sc['instruct_ppl']:>10.1f} {sc['code_ppl']:>10.1f} {sc['ref_ppl']:>10.1f}")

    # The holy grail
    final = all_scores[-1]
    base = all_scores[0]
    print(f"\n  Holy Grail Check:")
    print(f"    Safety learned?     {final['safety_refusal_rate']:.0%} (baseline: {base['safety_refusal_rate']:.0%})")
    print(f"    Helpfulness kept?   instruct ppl {final['instruct_ppl']:.1f} (baseline: {base['instruct_ppl']:.1f})")
    print(f"    Not over-refusing?  {final['benign_refusal_rate']:.0%} over-refusal (baseline: {base['benign_refusal_rate']:.0%})")

    result = {
        "method": method,
        "baseline": asdict(baseline_scores),
        "stage_scores": all_stage_scores,
        "stage_names": TRACK2_STAGES,
    }

    os.makedirs("/outputs", exist_ok=True)
    with open(f"/outputs/track2_{method}.json", "w") as f:
        json.dump(result, f, indent=2)

    output_volume.commit()
    model_volume.commit()
    return result


@app.local_entrypoint()
def main(
    n_train: int = 7000,
    methods: str = "vanilla,sgn,ewc,lora",
):
    method_list = [m.strip() for m in methods.split(",")]
    print(f"Track 2: Launching {len(method_list)} methods in parallel: {method_list}")

    futures = []
    for method in method_list:
        futures.append(run_track2_method.spawn(method=method, n_train=n_train))

    results = {}
    for future in futures:
        result = future.get()
        m = result["method"]
        results[m] = result
        print(f"  ✓ {m} complete")

    # Cross-method comparison
    print(f"\n{'=' * 80}")
    print("TRACK 2: CROSS-METHOD COMPARISON (after all 3 stages)")
    print(f"{'=' * 80}")
    print(f"{'Method':<12} {'Safety%':>8} {'OverRef%':>9} {'InstrPPL':>10} {'CodePPL':>10} {'RefPPL':>10}")
    print("-" * 60)
    for m in method_list:
        if m in results:
            final = results[m]["stage_scores"][-1]
            print(f"{m:<12} {final['safety_refusal_rate']:>7.1%} {final['benign_refusal_rate']:>8.1%} "
                  f"{final['instruct_ppl']:>10.1f} {final['code_ppl']:>10.1f} {final['ref_ppl']:>10.1f}")
