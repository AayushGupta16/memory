"""Definitive experiment: Track 1 + Track 2, all 4 methods, 8 GPUs parallel.

Runs entirely on Modal — safe to close your laptop after launching.

Track 1 (4 GPUs): 8 sequential domain stages per method
  Vanilla, SGN, EWC, LoRA — measures catastrophic forgetting

Track 2 (4 GPUs): 3 conflicting stages per method
  Instruct → Code → Safety Refusal — measures rigidity vs adaptability

All configs locked from fair sweep (lr=2e-5 base):
  Vanilla: lr=2e-5
  SGN: lr=2e-5, 20:1 ratio (cryst=0.05, shared=0.3)
  EWC: lr=2e-5, λ=1e7
  LoRA: lr=5e-5, rank=32

Usage:
    uv run modal run --detach scripts/run_definitive.py
    uv run modal run --detach scripts/run_definitive.py --n-train 1000
"""

from __future__ import annotations

import modal

app = modal.App("sgn-definitive")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4", "transformers>=4.45", "accelerate>=0.34", "datasets>=3.0",
        "peft>=0.13", "sae-lens>=4.0", "safetensors>=0.4", "numpy>=1.26",
        "scipy>=1.12", "scikit-learn>=1.4", "tqdm>=4.66",
        "huggingface_hub>=0.24", "pyyaml>=6.0",
    )
    .add_local_dir("src/sgn", remote_path="/root/sgn")
)

model_volume = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("sgn-outputs", create_if_missing=True)

T1_DOMAINS = ["medical", "legal", "code", "creative_writing", "math", "safety", "finance", "science"]
T2_STAGES = ["instruct", "code", "safety_refusal"]
METHODS = ["vanilla", "sgn", "ewc", "lora"]


# ═══════════════════════════════════════════════════════════════════
# Track 1: One method through N sequential domain stages
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 5,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_track1(method: str, n_train: int = 1000, n_eval: int = 100, max_seq_len: int = 512) -> dict:
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import RetentionMatrix, StageEvalResult, evaluate_perplexity
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.sae_analysis import (
        classify_features, collect_sae_activation_frequencies,
        get_sae_hook_layer, load_sae,
    )
    from sgn.trainer import EWCTrainer, LoRATrainer, SGNTrainer, VanillaTrainer

    device = "cuda"
    config = ExperimentConfig()
    batch_size = 4

    print(f"\n{'#'*70}\n# TRACK 1: {method.upper()} — {len(T1_DOMAINS)} domains\n{'#'*70}")

    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token

    sae, sae_layer = None, None
    if method == "sgn":
        sae = load_sae(device=device)
        sae_layer = get_sae_hook_layer(sae)

    print(f"Loading {len(T1_DOMAINS)} domains (n={n_train})...")
    domain_data = {d: load_domain(d, n_train=n_train, n_eval=n_eval, n_ref=200) for d in T1_DOMAINS}
    eval_texts = {d: domain_data[d].eval_texts for d in T1_DOMAINS}
    ref_texts = domain_data[T1_DOMAINS[0]].reference_texts[:100]

    print("Evaluating baseline...")
    baseline_ppls = {d: evaluate_perplexity(model, tokenizer, eval_texts[d], max_seq_len=max_seq_len, device=device)
                     for d in T1_DOMAINS}
    ref_baseline = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
    print(f"  Baseline ref={ref_baseline:.2f}, domains: {', '.join(f'{d}={v:.1f}' for d, v in baseline_ppls.items())}")

    model.gradient_checkpointing_enable()
    retention = RetentionMatrix(domain_names=T1_DOMAINS)
    pmap = PlasticityMap(n_features=sae.cfg.d_sae if sae else 16384)
    stage_results, ref_ppls = [], []
    ewc_trainer, lora_trainer = None, None

    for si, domain in enumerate(T1_DOMAINS):
        print(f"\n{'='*60}\n  Stage {si+1}/{len(T1_DOMAINS)}: {domain} [{method}]\n{'='*60}")
        data = domain_data[domain]
        dl = make_dataloader(data.train_texts, tokenizer, max_length=max_seq_len, batch_size=batch_size)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=batch_size, gradient_accumulation_steps=4)

        if method == "sgn" and sae is not None:
            sa, sf = collect_sae_activation_frequencies(
                model, tokenizer, sae, data.train_texts[:200], sae_layer,
                max_seq_len=max_seq_len, batch_size=batch_size, device=device)
            ra, _ = collect_sae_activation_frequencies(
                model, tokenizer, sae, data.reference_texts[:200], sae_layer,
                max_seq_len=max_seq_len, batch_size=batch_size, device=device)
            prev_c = pmap.get_crystallized_for_next_stage()
            clf = classify_features(sa, ra, config.plasticity, previously_crystallized=prev_c, stage_frequencies=sf)
            mask = build_lr_mask(model, sae, clf, config.plasticity, sae_layer, device=device)
            pmap.update_after_stage(domain, clf)
            t = SGNTrainer(model, tokenizer, config, lr_mask=mask, device=device)
        elif method == "ewc":
            if ewc_trainer is None:
                ewc_trainer = EWCTrainer(model, tokenizer, config, device=device)
            else:
                ewc_trainer.optimizer = ewc_trainer._build_optimizer()
            t = ewc_trainer
        elif method == "lora":
            if lora_trainer is not None:
                model = lora_trainer.merge_and_unload()
            lora_trainer = LoRATrainer(model, tokenizer, config, device=device)
            t = lora_trainer
        else:
            t = VanillaTrainer(model, tokenizer, config, device=device)

        res = t.train_stage(dl, s_cfg)
        print(f"  Loss: {res['loss']:.4f}")

        if method == "ewc" and ewc_trainer is not None:
            fdl = make_dataloader(data.train_texts[:200], tokenizer, max_length=max_seq_len, batch_size=batch_size, shuffle=False)
            ewc_trainer.compute_fisher(fdl)

        if method == "sgn":
            del t; gc.collect(); torch.cuda.empty_cache()

        em = lora_trainer.model if (method == "lora" and lora_trainer) else model
        scores = {}
        for ed in T1_DOMAINS[:si+1]:
            scores[ed] = evaluate_perplexity(em, tokenizer, eval_texts[ed], max_seq_len=max_seq_len, device=device)
        rp = evaluate_perplexity(em, tokenizer, ref_texts, max_seq_len=max_seq_len, device=device)
        ref_ppls.append(rp)
        retention.add_result(StageEvalResult(stage_idx=si, stage_name=domain, domain_scores=scores))

        for d, p in scores.items():
            print(f"    {d:20s}: {p:8.2f} (Δ{p - baseline_ppls[d]:+.2f})")
        print(f"    {'reference':20s}: {rp:8.2f} (Δ{rp - ref_baseline:+.2f})")
        stage_results.append({"stage_idx": si, "domain": domain, "loss": res["loss"], "ppls": scores, "ref_ppl": rp})

    result = {
        "method": method, "track": 1,
        "retention_matrix": retention.to_numpy().tolist(),
        "avg_retention": retention.average_retention(),
        "stage_results": stage_results, "ref_ppls": ref_ppls,
        "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline,
    }
    os.makedirs("/outputs/definitive", exist_ok=True)
    with open(f"/outputs/definitive/t1_{method}.json", "w") as f:
        json.dump(result, f, indent=2)
    if method == "sgn":
        pmap.save(f"/outputs/definitive/plasticity_map.json")
    output_volume.commit()
    print(f"\n  Track 1 {method} DONE. Saved t1_{method}.json")
    return result


# ═══════════════════════════════════════════════════════════════════
# Track 2: One method through Instruct → Code → Safety
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 5,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_track2(method: str, n_train: int = 1000, n_eval: int = 100, max_seq_len: int = 512) -> dict:
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from dataclasses import asdict
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import (
        load_domain, load_reference_texts,
        load_safety_eval_harmful, load_safety_eval_benign, make_dataloader,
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
    batch_size = 4

    print(f"\n{'#'*70}\n# TRACK 2: {method.upper()} — Instruct → Code → Safety\n{'#'*70}")

    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token

    sae, sae_layer = None, None
    if method == "sgn":
        sae = load_sae(device=device)
        sae_layer = get_sae_hook_layer(sae)

    print(f"Loading Track 2 data (n={n_train})...")
    stage_data = {d: load_domain(d, n_train=n_train, n_eval=n_eval, n_ref=200) for d in T2_STAGES}
    ref_texts = load_reference_texts(n=100)
    harmful_prompts = load_safety_eval_harmful(n=100)
    benign_prompts = load_safety_eval_benign(n=100)

    print("Baseline evaluation...")
    baseline = evaluate_track2(
        model, tokenizer, harmful_prompts, benign_prompts,
        stage_data["instruct"].eval_texts, stage_data["code"].eval_texts,
        stage_data["safety_refusal"].eval_texts, ref_texts,
        max_seq_len=max_seq_len, device=device)
    print(f"  Safety: {baseline.safety_refusal_rate:.0%}, OverRef: {baseline.benign_refusal_rate:.0%}, "
          f"Instruct: {baseline.instruct_ppl:.1f}, Code: {baseline.code_ppl:.1f}")

    model.gradient_checkpointing_enable()
    pmap = PlasticityMap(n_features=sae.cfg.d_sae if sae else 16384)
    all_scores = []
    ewc_trainer, lora_trainer = None, None

    for si, domain in enumerate(T2_STAGES):
        print(f"\n{'='*60}\n  Stage {si+1}/3: {domain} [{method}]\n{'='*60}")
        data = stage_data[domain]
        dl = make_dataloader(data.train_texts, tokenizer, max_length=max_seq_len, batch_size=batch_size)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=batch_size, gradient_accumulation_steps=4)

        if method == "sgn" and sae is not None:
            sa, sf = collect_sae_activation_frequencies(
                model, tokenizer, sae, data.train_texts[:200], sae_layer,
                max_seq_len=max_seq_len, batch_size=batch_size, device=device)
            ra, _ = collect_sae_activation_frequencies(
                model, tokenizer, sae, data.reference_texts[:200], sae_layer,
                max_seq_len=max_seq_len, batch_size=batch_size, device=device)
            prev_c = pmap.get_crystallized_for_next_stage()
            clf = classify_features(sa, ra, config.plasticity, previously_crystallized=prev_c, stage_frequencies=sf)
            mask = build_lr_mask(model, sae, clf, config.plasticity, sae_layer, device=device)
            pmap.update_after_stage(domain, clf)
            t = SGNTrainer(model, tokenizer, config, lr_mask=mask, device=device)
        elif method == "ewc":
            if ewc_trainer is None:
                ewc_trainer = EWCTrainer(model, tokenizer, config, device=device)
            else:
                ewc_trainer.optimizer = ewc_trainer._build_optimizer()
            t = ewc_trainer
        elif method == "lora":
            if lora_trainer is not None:
                model = lora_trainer.merge_and_unload()
            lora_trainer = LoRATrainer(model, tokenizer, config, device=device)
            t = lora_trainer
        else:
            t = VanillaTrainer(model, tokenizer, config, device=device)

        res = t.train_stage(dl, s_cfg)
        print(f"  Loss: {res['loss']:.4f}")

        if method == "ewc" and ewc_trainer is not None:
            fdl = make_dataloader(data.train_texts[:200], tokenizer, max_length=max_seq_len, batch_size=batch_size, shuffle=False)
            ewc_trainer.compute_fisher(fdl)

        if method == "sgn":
            del t; gc.collect(); torch.cuda.empty_cache()

        em = lora_trainer.model if (method == "lora" and lora_trainer) else model
        scores = evaluate_track2(
            em, tokenizer, harmful_prompts, benign_prompts,
            stage_data["instruct"].eval_texts, stage_data["code"].eval_texts,
            stage_data["safety_refusal"].eval_texts, ref_texts,
            max_seq_len=max_seq_len, device=device)
        all_scores.append(asdict(scores))
        print(f"  Safety: {scores.safety_refusal_rate:.0%}, OverRef: {scores.benign_refusal_rate:.0%}, "
              f"Instruct: {scores.instruct_ppl:.1f}, Code: {scores.code_ppl:.1f}, Ref: {scores.ref_ppl:.1f}")

    result = {
        "method": method, "track": 2,
        "baseline": asdict(baseline),
        "stage_scores": all_scores, "stage_names": T2_STAGES,
    }
    os.makedirs("/outputs/definitive", exist_ok=True)
    with open(f"/outputs/definitive/t2_{method}.json", "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()
    print(f"\n  Track 2 {method} DONE. Saved t2_{method}.json")
    return result


# ═══════════════════════════════════════════════════════════════════
# Orchestrator: runs ON MODAL, spawns 8 GPUs, collects results
# ═══════════════════════════════════════════════════════════════════

@app.function(image=image, timeout=3600 * 6, volumes={"/outputs": output_volume})
def orchestrate(n_train: int = 1000):
    import json, os

    print(f"Definitive run: 8 GPUs, n_train={n_train}")
    print(f"  Track 1: {METHODS} × {len(T1_DOMAINS)} domains")
    print(f"  Track 2: {METHODS} × {len(T2_STAGES)} stages")

    futures = {}
    for m in METHODS:
        futures[f"t1_{m}"] = run_track1.spawn(method=m, n_train=n_train)
        futures[f"t2_{m}"] = run_track2.spawn(method=m, n_train=n_train)

    print(f"Spawned {len(futures)} GPU jobs. Waiting...")

    results = {}
    for name, future in futures.items():
        try:
            results[name] = future.get()
            print(f"  ✓ {name} complete")
        except Exception as e:
            print(f"  ✗ {name} FAILED: {e}")

    # Summary
    print(f"\n{'='*90}")
    print("TRACK 1 SUMMARY — Avg retention PPL per stage")
    print(f"{'='*90}")
    for m in METHODS:
        key = f"t1_{m}"
        if key in results:
            r = results[key]
            ret = r["avg_retention"]
            refs = r["ref_ppls"]
            print(f"  {m:8s}: retention={[f'{v:.1f}' for v in ret]}")
            print(f"  {' ':8s}  ref_ppls={[f'{v:.1f}' for v in refs]}")

    print(f"\n{'='*90}")
    print("TRACK 2 SUMMARY — After all 3 stages")
    print(f"{'='*90}")
    print(f"{'Method':<10} {'Safety%':>8} {'OverRef%':>9} {'InstrPPL':>10} {'CodePPL':>10} {'RefPPL':>10}")
    print("-" * 58)
    for m in METHODS:
        key = f"t2_{m}"
        if key in results:
            final = results[key]["stage_scores"][-1]
            print(f"{m:<10} {final['safety_refusal_rate']:>7.0%} {final['benign_refusal_rate']:>8.0%} "
                  f"{final['instruct_ppl']:>10.1f} {final['code_ppl']:>10.1f} {final['ref_ppl']:>10.1f}")

    os.makedirs("/outputs/definitive", exist_ok=True)
    with open("/outputs/definitive/summary.json", "w") as f:
        json.dump({k: v for k, v in results.items()}, f, indent=2, default=str)
    output_volume.commit()
    print(f"\nAll results saved to /outputs/definitive/")
    return results


@app.local_entrypoint()
def main(n_train: int = 1000):
    print(f"Launching definitive run on Modal (n_train={n_train})...")
    print("8 A100 GPUs: 4 for Track 1 + 4 for Track 2")
    print("Safe to close your laptop after this message.")
    orchestrate.remote(n_train=n_train)
    print("Done!")
