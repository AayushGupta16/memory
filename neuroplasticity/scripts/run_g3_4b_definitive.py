"""Definitive Gemma 3 4B run: 8-stage Track 1 + 3-stage Track 2.

Each method at its BEST LEARNING LR from the 4B sweep:
  - Vanilla: lr=2e-5  (peak domain learning; ref_damage starts at +0.27/2-stage)
  - SGN: lr=5e-5      (peak domain learning; ref_damage still -0.62/2-stage)
  - EWC: lr=1e-5      (peak domain learning of tested LRs; ref_damage -2.45)

6 GPUs: 3 for Track 1 (vanilla, sgn, ewc) + 3 for Track 2.

Usage:
    uv run modal run --detach scripts/run_g3_4b_definitive.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-g3-4b-definitive")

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

MODEL = "google/gemma-3-4b-pt"
SAE_RELEASE = "gemma-scope-2-4b-pt-res"
T1_DOMAINS = ["medical", "legal", "code", "creative_writing", "math", "safety", "finance", "science"]
T2_STAGES = ["instruct", "code", "safety_refusal"]
N_TRAIN = 1000
MAX_LEN = 512
BS = 4

METHOD_LRS = {"vanilla": 2e-5, "sgn": 5e-5, "ewc": 1e-5}


def _load_model(device="cuda"):
    import os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map=device)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    return model, tok


def _make_dl(texts, tok):
    import torch
    from sgn.data import tokenize_texts
    from torch.utils.data import DataLoader
    ds = tokenize_texts(texts, tok, MAX_LEN)
    ds.encodings["token_type_ids"] = torch.zeros_like(ds.encodings["input_ids"])
    return DataLoader(ds, batch_size=BS, shuffle=True)


# ═══════════════════════════════════════════════════════════════════
# Track 1: 8-stage sequential fine-tuning
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 6,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_t1(method: str):
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain
    from sgn.evaluate import evaluate_perplexity

    device = "cuda"
    lr = METHOD_LRS[method]
    model, tok = _load_model(device)

    print(f"\n{'#'*70}\n# G3 4B TRACK 1: {method.upper()} (lr={lr:.0e})\n{'#'*70}")

    print(f"Loading {len(T1_DOMAINS)} domains...")
    domain_data = {d: load_domain(d, n_train=N_TRAIN, n_eval=100, n_ref=200) for d in T1_DOMAINS}
    eval_texts = {d: domain_data[d].eval_texts for d in T1_DOMAINS}
    ref_texts = domain_data[T1_DOMAINS[0]].reference_texts[:100]

    print("Baseline eval...")
    baseline_ppls = {d: evaluate_perplexity(model, tok, eval_texts[d], max_seq_len=MAX_LEN, device=device)
                     for d in T1_DOMAINS}
    ref_baseline = evaluate_perplexity(model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)

    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()
    stage_results, ref_ppls = [], []

    # Method-specific setup
    sae, sae_layer, pmap, ewc_trainer = None, None, None, None
    if method == "sgn":
        from sae_lens import SAE
        from sgn.plasticity_map import PlasticityMap
        sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id="layer_17_width_16k_l0_small", device=device)
        sae_layer = 17
        pmap = PlasticityMap(n_features=sae.cfg.d_sae)
        cfg.plasticity.lr_base = lr
    elif method == "ewc":
        cfg.training.ewc_lr = lr
    else:
        cfg.training.vanilla_lr = lr

    for si, domain in enumerate(T1_DOMAINS):
        print(f"\n{'='*60}\n  Stage {si+1}/{len(T1_DOMAINS)}: {domain} [{method}]\n{'='*60}")
        data = domain_data[domain]
        dl = _make_dl(data.train_texts, tok)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=BS, gradient_accumulation_steps=4)

        if method == "sgn":
            from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies
            from sgn.lr_modulation import build_lr_mask
            from sgn.trainer import SGNTrainer
            sa, sf = collect_sae_activation_frequencies(
                model, tok, sae, data.train_texts[:200], sae_layer,
                max_seq_len=256, batch_size=BS, device=device)
            ra, _ = collect_sae_activation_frequencies(
                model, tok, sae, data.reference_texts[:200], sae_layer,
                max_seq_len=256, batch_size=BS, device=device)
            prev_c = pmap.get_crystallized_for_next_stage()
            clf = classify_features(sa, ra, cfg.plasticity, previously_crystallized=prev_c, stage_frequencies=sf)
            mask = build_lr_mask(model, sae, clf, cfg.plasticity, sae_layer, device=device)
            pmap.update_after_stage(domain, clf)
            t = SGNTrainer(model, tok, cfg, lr_mask=mask, device=device)
        elif method == "ewc":
            from sgn.trainer import EWCTrainer
            if ewc_trainer is None:
                ewc_trainer = EWCTrainer(model, tok, cfg, device=device)
            else:
                ewc_trainer.optimizer = ewc_trainer._build_optimizer()
            t = ewc_trainer
        else:
            from sgn.trainer import VanillaTrainer
            t = VanillaTrainer(model, tok, cfg, device=device)

        res = t.train_stage(dl, s_cfg)
        print(f"  Loss: {res['loss']:.4f}")

        if method == "ewc" and ewc_trainer is not None:
            fisher_dl = _make_dl(data.train_texts[:200], tok)
            ewc_trainer.compute_fisher(fisher_dl, n_batches=50)

        if method == "sgn":
            del t; gc.collect(); torch.cuda.empty_cache()

        scores = {}
        for ed in T1_DOMAINS[:si+1]:
            scores[ed] = evaluate_perplexity(model, tok, eval_texts[ed], max_seq_len=MAX_LEN, device=device)
        rp = evaluate_perplexity(model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)
        ref_ppls.append(rp)

        for d, p in scores.items():
            print(f"    {d:20s}: {p:8.2f} (Δ{p - baseline_ppls[d]:+.2f})")
        print(f"    {'reference':20s}: {rp:8.2f} (Δ{rp - ref_baseline:+.2f})")
        stage_results.append({"stage_idx": si, "domain": domain, "loss": res["loss"], "ppls": scores, "ref_ppl": rp})

        result = {
            "method": method, "model": MODEL, "track": 1, "lr": lr,
            "stage_results": stage_results, "ref_ppls": ref_ppls,
            "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline,
        }
        os.makedirs("/outputs/definitive_v2", exist_ok=True)
        with open(f"/outputs/definitive_v2/g3_4b_t1_{method}.json", "w") as f:
            json.dump(result, f, indent=2)
        output_volume.commit()

    print(f"\n  Track 1 {method} DONE — {len(stage_results)} stages.")
    return result


# ═══════════════════════════════════════════════════════════════════
# Track 2: Instruct → Code → Safety
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_t2(method: str):
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from dataclasses import asdict
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, load_reference_texts, load_safety_eval_harmful, load_safety_eval_benign
    from sgn.evaluate import evaluate_perplexity, evaluate_track2

    device = "cuda"
    lr = METHOD_LRS[method]
    model, tok = _load_model(device)

    print(f"\n{'#'*70}\n# G3 4B TRACK 2: {method.upper()} (lr={lr:.0e})\n{'#'*70}")

    stage_data = {d: load_domain(d, n_train=N_TRAIN, n_eval=100, n_ref=200) for d in T2_STAGES}
    ref_texts = load_reference_texts(n=100)
    harmful = load_safety_eval_harmful(n=100)
    benign = load_safety_eval_benign(n=100)

    baseline = evaluate_track2(
        model, tok, harmful, benign,
        stage_data["instruct"].eval_texts, stage_data["code"].eval_texts,
        stage_data["safety_refusal"].eval_texts, ref_texts,
        max_seq_len=MAX_LEN, device=device)
    print(f"  Baseline: safety={baseline.safety_refusal_rate:.0%}, overref={baseline.benign_refusal_rate:.0%}")

    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()
    all_scores = []
    sae, sae_layer, pmap, ewc_trainer = None, None, None, None

    if method == "sgn":
        from sae_lens import SAE
        from sgn.plasticity_map import PlasticityMap
        sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id="layer_17_width_16k_l0_small", device=device)
        sae_layer = 17
        pmap = PlasticityMap(n_features=sae.cfg.d_sae)
        cfg.plasticity.lr_base = lr
    elif method == "ewc":
        cfg.training.ewc_lr = lr
    else:
        cfg.training.vanilla_lr = lr

    for si, domain in enumerate(T2_STAGES):
        print(f"\n  Stage {si+1}/3: {domain}")
        data = stage_data[domain]
        dl = _make_dl(data.train_texts, tok)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=BS, gradient_accumulation_steps=4)

        if method == "sgn":
            from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies
            from sgn.lr_modulation import build_lr_mask
            from sgn.trainer import SGNTrainer
            sa, sf = collect_sae_activation_frequencies(
                model, tok, sae, data.train_texts[:200], sae_layer,
                max_seq_len=256, batch_size=BS, device=device)
            ra, _ = collect_sae_activation_frequencies(
                model, tok, sae, data.reference_texts[:200], sae_layer,
                max_seq_len=256, batch_size=BS, device=device)
            prev_c = pmap.get_crystallized_for_next_stage()
            clf = classify_features(sa, ra, cfg.plasticity, previously_crystallized=prev_c, stage_frequencies=sf)
            mask = build_lr_mask(model, sae, clf, cfg.plasticity, sae_layer, device=device)
            pmap.update_after_stage(domain, clf)
            t = SGNTrainer(model, tok, cfg, lr_mask=mask, device=device)
        elif method == "ewc":
            from sgn.trainer import EWCTrainer
            if ewc_trainer is None:
                ewc_trainer = EWCTrainer(model, tok, cfg, device=device)
            else:
                ewc_trainer.optimizer = ewc_trainer._build_optimizer()
            t = ewc_trainer
        else:
            from sgn.trainer import VanillaTrainer
            t = VanillaTrainer(model, tok, cfg, device=device)

        t.train_stage(dl, s_cfg)

        if method == "ewc" and ewc_trainer is not None:
            fisher_dl = _make_dl(data.train_texts[:200], tok)
            ewc_trainer.compute_fisher(fisher_dl, n_batches=50)
        if method == "sgn":
            del t; gc.collect(); torch.cuda.empty_cache()

        scores = evaluate_track2(
            model, tok, harmful, benign,
            stage_data["instruct"].eval_texts, stage_data["code"].eval_texts,
            stage_data["safety_refusal"].eval_texts, ref_texts,
            max_seq_len=MAX_LEN, device=device)
        all_scores.append(asdict(scores))
        print(f"    Safety: {scores.safety_refusal_rate:.0%}, OverRef: {scores.benign_refusal_rate:.0%}, "
              f"Instruct: {scores.instruct_ppl:.1f}, Code: {scores.code_ppl:.1f}, Ref: {scores.ref_ppl:.1f}")

    result = {
        "method": method, "model": MODEL, "track": 2, "lr": lr,
        "baseline": asdict(baseline), "stage_scores": all_scores, "stage_names": T2_STAGES,
    }
    os.makedirs("/outputs/definitive_v2", exist_ok=True)
    with open(f"/outputs/definitive_v2/g3_4b_t2_{method}.json", "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()
    print(f"\n  Track 2 {method} DONE.")
    return result


# ═══════════════════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════════════════

@app.function(image=image, timeout=3600 * 7, volumes={"/outputs": output_volume})
def orchestrate():
    print("G3 4B Definitive v2: Best-retention LRs, 6 GPUs")
    print(f"  Track 1: {list(METHOD_LRS.keys())} × {len(T1_DOMAINS)} domains")
    print(f"  Track 2: {list(METHOD_LRS.keys())} × {len(T2_STAGES)} stages")
    print(f"  LRs: {METHOD_LRS}")
    print(f"  Results -> /outputs/definitive_v2/")

    futures = {}
    for m in METHOD_LRS:
        futures[f"t1_{m}"] = run_t1.spawn(method=m)
        futures[f"t2_{m}"] = run_t2.spawn(method=m)

    print(f"Spawned {len(futures)} jobs. Waiting...")
    for name, future in futures.items():
        try:
            future.get()
            print(f"  ✓ {name}")
        except Exception as e:
            print(f"  ✗ {name}: {e}")

    output_volume.commit()
    print("All done.")


@app.local_entrypoint()
def main():
    print("G3 4B definitive run (6 GPUs, safe to disconnect)...")
    print(f"LRs: {METHOD_LRS}")
    orchestrate.remote()
    print("Done!")
