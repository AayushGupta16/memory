"""Multi-layer SAE experiment + 9B model scaling test.

GPU 1: Multi-layer SGN on 2B (8-stage Track 1) — tests coverage improvement
GPU 2: Single-layer SGN on 2B (8-stage, re-run for comparison) 
GPU 3: SGN on 9B (2-stage medical→legal) — tests scaling
GPU 4: EWC on 9B (2-stage) — scaling comparison
GPU 5: Vanilla on 9B (2-stage) — scaling baseline

All run on Modal, safe to disconnect after launch.

Usage:
    uv run modal run --detach scripts/run_multilayer_and_9b.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-multilayer-9b")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4", "transformers>=4.45", "accelerate>=0.34", "datasets>=3.0",
        "peft>=0.13", "sae-lens>=4.0", "safetensors>=0.4", "numpy>=1.26",
        "scipy>=1.12", "scikit-learn>=1.4", "tqdm>=4.66",
        "huggingface_hub>=0.24", "pyyaml>=6.0", "bitsandbytes>=0.44",
    )
    .add_local_dir("src/sgn", remote_path="/root/sgn")
)

model_volume = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("sgn-outputs", create_if_missing=True)

T1_DOMAINS = ["medical", "legal", "code", "creative_writing", "math", "safety", "finance", "science"]
SAE_LAYERS = [5, 10, 15, 20, 25]


# ═══════════════════════════════════════════════════════════════════
# GPU 1: Multi-layer SGN on 2B — full 8-stage Track 1
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 5,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_multilayer_sgn_2b(n_train: int = 1000):
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_multi_layer_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.sae_analysis import (
        classify_features, collect_multi_layer_activations,
        load_multi_layer_saes,
    )
    from sgn.trainer import SGNTrainer

    device = "cuda"
    config = ExperimentConfig()
    max_len, bs = 512, 4

    print(f"\n{'#'*70}\n# MULTI-LAYER SGN (2B) — layers {SAE_LAYERS}\n{'#'*70}")

    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading SAEs at 5 layers...")
    saes = load_multi_layer_saes(layers=SAE_LAYERS, device=device)

    print(f"Loading {len(T1_DOMAINS)} domains...")
    domain_data = {d: load_domain(d, n_train=n_train, n_eval=100, n_ref=200) for d in T1_DOMAINS}
    eval_texts = {d: domain_data[d].eval_texts for d in T1_DOMAINS}
    ref_texts = domain_data[T1_DOMAINS[0]].reference_texts[:100]

    print("Baseline eval...")
    baseline_ppls = {d: evaluate_perplexity(model, tokenizer, eval_texts[d], max_seq_len=max_len, device=device)
                     for d in T1_DOMAINS}
    ref_baseline = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_len, device=device)

    model.gradient_checkpointing_enable()
    pmap = PlasticityMap(n_features=saes[SAE_LAYERS[0]].cfg.d_sae)
    stage_results, ref_ppls = [], []

    for si, domain in enumerate(T1_DOMAINS):
        print(f"\n{'='*60}\n  Stage {si+1}/{len(T1_DOMAINS)}: {domain}\n{'='*60}")
        data = domain_data[domain]
        dl = make_dataloader(data.train_texts, tokenizer, max_length=max_len, batch_size=bs)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=bs, gradient_accumulation_steps=4)

        print("  Multi-layer SAE analysis...")
        stage_acts = collect_multi_layer_activations(
            model, tokenizer, saes, data.train_texts[:200], max_seq_len=256, batch_size=bs, device=device)
        ref_acts = collect_multi_layer_activations(
            model, tokenizer, saes, data.reference_texts[:200], max_seq_len=256, batch_size=bs, device=device)

        prev_c = pmap.get_crystallized_for_next_stage()
        classifications = {}
        for layer_idx in SAE_LAYERS:
            s_act, s_freq = stage_acts[layer_idx]
            r_act, _ = ref_acts[layer_idx]
            classifications[layer_idx] = classify_features(
                s_act, r_act, config.plasticity,
                previously_crystallized=prev_c, stage_frequencies=s_freq)

        mask = build_multi_layer_lr_mask(model, saes, classifications, config.plasticity, device=device)
        pmap.update_after_stage(domain, classifications[SAE_LAYERS[len(SAE_LAYERS)//2]])

        t = SGNTrainer(model, tokenizer, config, lr_mask=mask, device=device)
        res = t.train_stage(dl, s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

        scores = {}
        for ed in T1_DOMAINS[:si+1]:
            scores[ed] = evaluate_perplexity(model, tokenizer, eval_texts[ed], max_seq_len=max_len, device=device)
        rp = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_len, device=device)
        ref_ppls.append(rp)

        for d, p in scores.items():
            print(f"    {d:20s}: {p:8.2f} (Δ{p - baseline_ppls[d]:+.2f})")
        print(f"    {'reference':20s}: {rp:8.2f} (Δ{rp - ref_baseline:+.2f})")
        stage_results.append({"stage_idx": si, "domain": domain, "loss": res["loss"], "ppls": scores, "ref_ppl": rp})

    result = {
        "method": "sgn_multilayer", "sae_layers": SAE_LAYERS,
        "stage_results": stage_results, "ref_ppls": ref_ppls,
        "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline,
    }
    os.makedirs("/outputs/definitive", exist_ok=True)
    with open("/outputs/definitive/t1_sgn_multilayer.json", "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()
    print(f"\nMulti-layer SGN done. Saved t1_sgn_multilayer.json")
    return result


# ═══════════════════════════════════════════════════════════════════
# GPUs 3-5: 9B model 2-stage test (SGN, EWC, Vanilla)
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB:2", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_9b_method(method: str, n_train: int = 1000):
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import EWCTrainer, SGNTrainer, VanillaTrainer

    device = "cuda"
    config = ExperimentConfig()
    max_len, bs = 512, 2

    print(f"\n{'#'*70}\n# 9B MODEL: {method.upper()} — 2-stage (medical → legal)\n{'#'*70}")

    print("Loading Gemma 2 9B (2x A100)...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-9b", torch_dtype=torch.bfloat16, device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b")
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading data...")
    medical = load_domain("medical", n_train=n_train, n_eval=100, n_ref=200)
    legal = load_domain("legal", n_train=n_train, n_eval=100, n_ref=200)
    med_eval, legal_eval = medical.eval_texts[:100], legal.eval_texts[:100]
    ref_texts = medical.reference_texts[:100]

    med_dl = make_dataloader(medical.train_texts, tokenizer, max_length=max_len, batch_size=bs)
    legal_dl = make_dataloader(legal.train_texts, tokenizer, max_length=max_len, batch_size=bs)
    s_cfg = StageConfig(name="stage", epochs=1, batch_size=bs, gradient_accumulation_steps=8)

    print("Baseline eval...")
    base_med = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_len, device=device)
    base_legal = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=max_len, device=device)
    base_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_len, device=device)
    print(f"  Baseline: med={base_med:.2f}, legal={base_legal:.2f}, ref={base_ref:.2f}")

    model.gradient_checkpointing_enable()

    if method == "sgn":
        from sgn.sae_analysis import (
            classify_features, collect_sae_activation_frequencies,
            get_sae_hook_layer, load_sae,
        )
        from sgn.lr_modulation import build_lr_mask
        from sgn.plasticity_map import PlasticityMap

        print("Loading 9B SAE (layer 20)...")
        sae = load_sae(
            release="gemma-scope-9b-pt-res-canonical",
            sae_id="layer_20/width_16k/canonical",
            device=device,
        )
        sae_layer = get_sae_hook_layer(sae)
        pmap = PlasticityMap(n_features=sae.cfg.d_sae)

        # Stage 1: Medical
        s_act, s_freq = collect_sae_activation_frequencies(
            model, tokenizer, sae, medical.train_texts[:200], sae_layer,
            max_seq_len=256, batch_size=bs, device=device)
        r_act, _ = collect_sae_activation_frequencies(
            model, tokenizer, sae, medical.reference_texts[:200], sae_layer,
            max_seq_len=256, batch_size=bs, device=device)
        clf = classify_features(s_act, r_act, config.plasticity, stage_frequencies=s_freq)
        mask = build_lr_mask(model, sae, clf, config.plasticity, sae_layer, device=device)
        pmap.update_after_stage("medical", clf)

        t = SGNTrainer(model, tokenizer, config, lr_mask=mask, device=device)
        s_cfg.name = "medical"
        t.train_stage(med_dl, s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

        med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_len, device=device)
        ref_s1 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_len, device=device)

        # Stage 2: Legal
        s_act2, s_freq2 = collect_sae_activation_frequencies(
            model, tokenizer, sae, legal.train_texts[:200], sae_layer,
            max_seq_len=256, batch_size=bs, device=device)
        r_act2, _ = collect_sae_activation_frequencies(
            model, tokenizer, sae, legal.reference_texts[:200], sae_layer,
            max_seq_len=256, batch_size=bs, device=device)
        prev_c = pmap.get_crystallized_for_next_stage()
        clf2 = classify_features(s_act2, r_act2, config.plasticity,
                                 previously_crystallized=prev_c, stage_frequencies=s_freq2)
        mask2 = build_lr_mask(model, sae, clf2, config.plasticity, sae_layer, device=device)
        del sae; gc.collect(); torch.cuda.empty_cache()

        t = SGNTrainer(model, tokenizer, config, lr_mask=mask2, device=device)
        s_cfg.name = "legal"
        t.train_stage(legal_dl, s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

    elif method == "ewc":
        t = EWCTrainer(model, tokenizer, config, device=device)
        s_cfg.name = "medical"
        t.train_stage(med_dl, s_cfg)
        med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_len, device=device)
        ref_s1 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_len, device=device)
        t.compute_fisher(med_dl, n_batches=100)
        s_cfg.name = "legal"
        t.train_stage(legal_dl, s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

    else:  # vanilla
        config.training.vanilla_lr = 2e-5
        t = VanillaTrainer(model, tokenizer, config, device=device)
        s_cfg.name = "medical"
        t.train_stage(med_dl, s_cfg)
        med_s1 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_len, device=device)
        ref_s1 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_len, device=device)
        del t; gc.collect(); torch.cuda.empty_cache()
        t = VanillaTrainer(model, tokenizer, config, device=device)
        s_cfg.name = "legal"
        t.train_stage(legal_dl, s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

    med_s2 = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=max_len, device=device)
    legal_s2 = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=max_len, device=device)
    ref_s2 = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=max_len, device=device)

    print(f"\n  Results ({method}, 9B):")
    print(f"    Med:   {base_med:.2f} → {med_s1:.2f} → {med_s2:.2f} (forget: {med_s2 - med_s1:+.2f})")
    print(f"    Legal: {base_legal:.2f} → {legal_s2:.2f} (learn: {legal_s2 - base_legal:+.2f})")
    print(f"    Ref:   {base_ref:.2f} → {ref_s1:.2f} → {ref_s2:.2f}")

    result = {
        "method": method, "model": "gemma-2-9b",
        "baseline": {"med": base_med, "legal": base_legal, "ref": base_ref},
        "med_s1": med_s1, "ref_s1": ref_s1,
        "med_s2": med_s2, "legal_s2": legal_s2, "ref_s2": ref_s2,
        "med_forget": med_s2 - med_s1, "legal_learn": legal_s2 - base_legal,
        "ref_damage": ref_s2 - base_ref,
    }
    os.makedirs("/outputs/definitive", exist_ok=True)
    with open(f"/outputs/definitive/9b_{method}.json", "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()
    print(f"\n  9B {method} done.")
    return result


# ═══════════════════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════════════════

@app.function(image=image, timeout=3600 * 6, volumes={"/outputs": output_volume})
def orchestrate(n_train: int = 1000):
    import json, os

    print("Launching 5 GPU jobs:")
    print("  GPU 1: Multi-layer SGN on 2B (8 stages)")
    print("  GPUs 2-3: SGN on 9B (2x A100, 2 stages)")
    print("  GPUs 4-5: EWC on 9B (2x A100, 2 stages)")
    print("  GPUs 6-7: Vanilla on 9B (2x A100, 2 stages)")

    futures = {
        "multilayer_2b": run_multilayer_sgn_2b.spawn(n_train=n_train),
        "9b_sgn": run_9b_method.spawn(method="sgn", n_train=n_train),
        "9b_ewc": run_9b_method.spawn(method="ewc", n_train=n_train),
        "9b_vanilla": run_9b_method.spawn(method="vanilla", n_train=n_train),
    }

    print(f"Spawned {len(futures)} jobs. Waiting...")

    results = {}
    for name, future in futures.items():
        try:
            results[name] = future.get()
            print(f"  ✓ {name} complete")
        except Exception as e:
            print(f"  ✗ {name} FAILED: {e}")

    # Summary
    print(f"\n{'='*80}")
    print("RESULTS SUMMARY")
    print(f"{'='*80}")

    if "multilayer_2b" in results:
        r = results["multilayer_2b"]
        refs = r["ref_ppls"]
        print(f"\nMulti-layer SGN (2B) ref trajectory: {' → '.join(f'{v:.1f}' for v in refs)}")
        print(f"  (Compare to single-layer SGN: 17.4 → 17.7 → 17.8 → 16.9 → 17.8 → 17.6 → 17.3 → 17.7)")

    print(f"\n9B Model — 2-stage (medical → legal):")
    print(f"{'Method':<12} {'Med Learn':>10} {'Med Forget':>11} {'Legal Learn':>12} {'Ref Δ':>8}")
    print("-" * 55)
    for method in ["vanilla", "sgn", "ewc"]:
        key = f"9b_{method}"
        if key in results:
            r = results[key]
            ml = r["med_s1"] - r["baseline"]["med"]
            print(f"{method:<12} {ml:>+10.2f} {r['med_forget']:>+11.2f} {r['legal_learn']:>+12.2f} {r['ref_damage']:>+8.2f}")

    os.makedirs("/outputs/definitive", exist_ok=True)
    with open("/outputs/definitive/multilayer_9b_summary.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    output_volume.commit()
    return results


@app.local_entrypoint()
def main(n_train: int = 1000):
    print(f"Launching multi-layer + 9B experiments (n={n_train})...")
    print("7 GPUs total. Safe to close laptop after launch.")
    orchestrate.remote(n_train=n_train)
    print("Done!")
