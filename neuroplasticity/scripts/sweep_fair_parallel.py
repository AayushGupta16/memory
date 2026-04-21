"""Fair HP sweep — PARALLEL across 4 GPUs.

Each method gets its own GPU:
  GPU 1: EWC lambda sweep (7 configs)
  GPU 2: SGN ratio sweep (6 configs)
  GPU 3: LoRA rank×LR sweep (7 configs)
  GPU 4: Vanilla reference (1 config, finishes fast)

All at base LR=2e-5 (where vanilla forgets +3.0 PPL).
1K samples, 2 stages (medical → legal), 1 epoch.

Usage:
    uv run modal run scripts/sweep_fair_parallel.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-sweep-fair-par")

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

BASE_LR = 2e-5
N_TRAIN = 1000
MAX_LEN = 512


def _setup():
    """Common setup: load model, data, compute baselines. Returns all shared state."""
    import copy, gc, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity

    device = "cuda"
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    print("Loading data...")
    medical = load_domain("medical", n_train=N_TRAIN, n_eval=100, n_ref=200)
    legal = load_domain("legal", n_train=N_TRAIN, n_eval=100, n_ref=200)
    med_eval, legal_eval = medical.eval_texts[:100], legal.eval_texts[:100]
    ref_texts = medical.reference_texts[:100]
    med_dl = make_dataloader(medical.train_texts, tokenizer, max_length=MAX_LEN, batch_size=4)
    legal_dl = make_dataloader(legal.train_texts, tokenizer, max_length=MAX_LEN, batch_size=4)
    s_cfg = StageConfig(name="stage", epochs=1, batch_size=4, gradient_accumulation_steps=4)

    print("Computing baselines...")
    base_med = evaluate_perplexity(model, tokenizer, med_eval, max_seq_len=MAX_LEN, device=device)
    base_legal = evaluate_perplexity(model, tokenizer, legal_eval, max_seq_len=MAX_LEN, device=device)
    base_ref = evaluate_perplexity(model, tokenizer, ref_texts, max_seq_len=MAX_LEN, device=device)
    print(f"Baseline: med={base_med:.2f}, legal={base_legal:.2f}, ref={base_ref:.2f}")

    return {
        "model": model, "tokenizer": tokenizer, "base_state": base_state,
        "medical": medical, "legal": legal,
        "med_eval": med_eval, "legal_eval": legal_eval, "ref_texts": ref_texts,
        "med_dl": med_dl, "legal_dl": legal_dl, "s_cfg": s_cfg,
        "base_med": base_med, "base_legal": base_legal, "base_ref": base_ref,
        "device": device,
    }


def _cleanup():
    import gc, torch
    gc.collect()
    torch.cuda.empty_cache()


def _reset(ctx):
    import torch
    ctx["model"].load_state_dict(ctx["base_state"])
    ctx["model"].gradient_checkpointing_enable()
    _cleanup()


def _eval_all(ctx, m):
    from sgn.evaluate import evaluate_perplexity
    med = evaluate_perplexity(m, ctx["tokenizer"], ctx["med_eval"], max_seq_len=MAX_LEN, device=ctx["device"])
    leg = evaluate_perplexity(m, ctx["tokenizer"], ctx["legal_eval"], max_seq_len=MAX_LEN, device=ctx["device"])
    ref = evaluate_perplexity(m, ctx["tokenizer"], ctx["ref_texts"], max_seq_len=MAX_LEN, device=ctx["device"])
    return med, leg, ref


def _record(ctx, label, method, params, med_s1, ref_s1, med_s2, legal_s2, ref_s2):
    r = {
        "label": label, "method": method, **params,
        "med_s1": round(med_s1, 2), "ref_s1": round(ref_s1, 2),
        "med_s2": round(med_s2, 2), "legal_s2": round(legal_s2, 2), "ref_s2": round(ref_s2, 2),
        "med_learn": round(med_s1 - ctx["base_med"], 2),
        "legal_learn": round(legal_s2 - ctx["base_legal"], 2),
        "med_forget": round(med_s2 - med_s1, 2),
        "ref_damage": round(ref_s2 - ctx["base_ref"], 2),
    }
    print(f"  {label}: med_learn={r['med_learn']:+.1f} legal_learn={r['legal_learn']:+.1f} "
          f"forget={r['med_forget']:+.2f} ref_Δ={r['ref_damage']:+.1f}")
    return r


# ── GPU 1: Vanilla + EWC ──
@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_ewc():
    from sgn.config import ExperimentConfig
    from sgn.trainer import EWCTrainer, VanillaTrainer

    ctx = _setup()
    model, s_cfg = ctx["model"], ctx["s_cfg"]
    results = []

    # Vanilla reference
    print(f"\n{'='*60}\n  VANILLA (lr={BASE_LR:.0e})\n{'='*60}")
    _reset(ctx)
    cfg = ExperimentConfig()
    cfg.training.vanilla_lr = BASE_LR
    t = VanillaTrainer(model, ctx["tokenizer"], cfg, device=ctx["device"])
    s_cfg.name = "medical"
    t.train_stage(ctx["med_dl"], s_cfg)
    med_s1, _, ref_s1 = _eval_all(ctx, model)
    del t; _cleanup()
    t = VanillaTrainer(model, ctx["tokenizer"], cfg, device=ctx["device"])
    s_cfg.name = "legal"
    t.train_stage(ctx["legal_dl"], s_cfg)
    med_s2, legal_s2, ref_s2 = _eval_all(ctx, model)
    del t; _cleanup()
    results.append(_record(ctx, "vanilla_2e-5", "vanilla", {"lr": BASE_LR},
                           med_s1, ref_s1, med_s2, legal_s2, ref_s2))

    # EWC lambda sweep
    EWC_LAMBDAS = [1e5, 1e6, 1e7, 5e7, 1e8, 2e8, 5e8]
    print(f"\n{'='*60}\n  EWC LAMBDA SWEEP (lr={BASE_LR:.0e})\n{'='*60}")
    for lam in EWC_LAMBDAS:
        _reset(ctx)
        cfg = ExperimentConfig()
        cfg.training.ewc_lr = BASE_LR
        cfg.training.ewc_lambda = lam

        t = EWCTrainer(model, ctx["tokenizer"], cfg, device=ctx["device"])
        s_cfg.name = "medical"
        t.train_stage(ctx["med_dl"], s_cfg)
        med_s1, _, ref_s1 = _eval_all(ctx, model)
        t.compute_fisher(ctx["med_dl"], n_batches=100)
        s_cfg.name = "legal"
        t.train_stage(ctx["legal_dl"], s_cfg)
        med_s2, legal_s2, ref_s2 = _eval_all(ctx, model)
        del t; _cleanup()
        results.append(_record(ctx, f"ewc_λ={lam:.0e}", "ewc", {"lr": BASE_LR, "lambda": lam},
                               med_s1, ref_s1, med_s2, legal_s2, ref_s2))

    import json, os
    os.makedirs("/outputs", exist_ok=True)
    data = {"baseline": {"med": ctx["base_med"], "legal": ctx["base_legal"], "ref": ctx["base_ref"]}, "results": results}
    with open("/outputs/sweep_fair_ewc.json", "w") as f:
        json.dump(data, f, indent=2)
    output_volume.commit()
    print(f"EWC: saved {len(results)} results")
    return data


# ── GPU 2: SGN ──
@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_sgn():
    import torch
    from sgn.config import ExperimentConfig
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.sae_analysis import (
        classify_features, collect_sae_activation_frequencies,
        get_sae_hook_layer, load_sae,
    )
    from sgn.trainer import SGNTrainer

    ctx = _setup()
    model, s_cfg = ctx["model"], ctx["s_cfg"]

    print("Loading SAE...")
    sae = load_sae(device=ctx["device"])
    sae_layer = get_sae_hook_layer(sae)
    med_acts, med_freqs = collect_sae_activation_frequencies(
        model, ctx["tokenizer"], sae, ctx["medical"].train_texts[:200], sae_layer,
        max_seq_len=256, batch_size=4, device=ctx["device"],
    )
    med_ref_acts, _ = collect_sae_activation_frequencies(
        model, ctx["tokenizer"], sae, ctx["medical"].reference_texts[:200], sae_layer,
        max_seq_len=256, batch_size=4, device=ctx["device"],
    )
    del sae; _cleanup()

    SGN_RATIOS = [
        {"lr_cryst": 0.05, "lr_shared": 0.3, "label": "20:1"},
        {"lr_cryst": 0.1,  "lr_shared": 0.4, "label": "10:1"},
        {"lr_cryst": 0.2,  "lr_shared": 0.5, "label": "5:1"},
        {"lr_cryst": 0.3,  "lr_shared": 0.6, "label": "3:1"},
        {"lr_cryst": 0.5,  "lr_shared": 0.7, "label": "2:1"},
        {"lr_cryst": 0.7,  "lr_shared": 0.85, "label": "1.4:1"},
    ]

    results = []
    print(f"\n{'='*60}\n  SGN RATIO SWEEP (lr={BASE_LR:.0e})\n{'='*60}")
    for ratio in SGN_RATIOS:
        _reset(ctx)
        cfg = ExperimentConfig()
        cfg.plasticity.lr_base = BASE_LR
        cfg.plasticity.lr_crystallized = ratio["lr_cryst"]
        cfg.plasticity.lr_shared = ratio["lr_shared"]

        sae_gpu = load_sae(device=ctx["device"])
        clf = classify_features(med_acts, med_ref_acts, cfg.plasticity, stage_frequencies=med_freqs)
        mask = build_lr_mask(model, sae_gpu, clf, cfg.plasticity, sae_layer, device=ctx["device"])

        t = SGNTrainer(model, ctx["tokenizer"], cfg, lr_mask=mask, device=ctx["device"])
        s_cfg.name = "medical"
        t.train_stage(ctx["med_dl"], s_cfg)
        del t; _cleanup()
        med_s1, _, ref_s1 = _eval_all(ctx, model)

        legal_acts, legal_freqs = collect_sae_activation_frequencies(
            model, ctx["tokenizer"], sae_gpu, ctx["legal"].train_texts[:200], sae_layer,
            max_seq_len=256, batch_size=4, device=ctx["device"],
        )
        legal_ref_acts, _ = collect_sae_activation_frequencies(
            model, ctx["tokenizer"], sae_gpu, ctx["legal"].reference_texts[:200], sae_layer,
            max_seq_len=256, batch_size=4, device=ctx["device"],
        )
        pmap = PlasticityMap(n_features=16384)
        pmap.update_after_stage("medical", clf)
        prev_cryst = pmap.get_crystallized_for_next_stage()
        clf2 = classify_features(
            legal_acts, legal_ref_acts, cfg.plasticity,
            previously_crystallized=prev_cryst, stage_frequencies=legal_freqs,
        )
        mask2 = build_lr_mask(model, sae_gpu, clf2, cfg.plasticity, sae_layer, device=ctx["device"])
        del sae_gpu; _cleanup()

        t = SGNTrainer(model, ctx["tokenizer"], cfg, lr_mask=mask2, device=ctx["device"])
        s_cfg.name = "legal"
        t.train_stage(ctx["legal_dl"], s_cfg)
        del t; _cleanup()
        med_s2, legal_s2, ref_s2 = _eval_all(ctx, model)
        results.append(_record(ctx, f"sgn_{ratio['label']}", "sgn",
                               {"lr": BASE_LR, "lr_cryst": ratio["lr_cryst"], "lr_shared": ratio["lr_shared"]},
                               med_s1, ref_s1, med_s2, legal_s2, ref_s2))

    import json, os
    os.makedirs("/outputs", exist_ok=True)
    data = {"baseline": {"med": ctx["base_med"], "legal": ctx["base_legal"], "ref": ctx["base_ref"]}, "results": results}
    with open("/outputs/sweep_fair_sgn.json", "w") as f:
        json.dump(data, f, indent=2)
    output_volume.commit()
    print(f"SGN: saved {len(results)} results")
    return data


# ── GPU 3: LoRA ──
@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_lora():
    from sgn.config import ExperimentConfig
    from sgn.trainer import LoRATrainer

    ctx = _setup()
    model, s_cfg = ctx["model"], ctx["s_cfg"]

    LORA_CONFIGS = [
        {"rank": 4,  "lr": 1e-4},
        {"rank": 8,  "lr": 1e-4},
        {"rank": 16, "lr": 1e-4},
        {"rank": 16, "lr": 5e-5},
        {"rank": 32, "lr": 5e-5},
        {"rank": 64, "lr": 5e-5},
        {"rank": 64, "lr": 2e-5},
    ]

    results = []
    print(f"\n{'='*60}\n  LoRA RANK × LR SWEEP\n{'='*60}")
    for lc in LORA_CONFIGS:
        _reset(ctx)
        cfg = ExperimentConfig()
        cfg.training.lora_lr = lc["lr"]
        cfg.training.lora_rank = lc["rank"]
        cfg.training.lora_alpha = lc["rank"] * 2

        t = LoRATrainer(model, ctx["tokenizer"], cfg, device=ctx["device"])
        s_cfg.name = "medical"
        t.train_stage(ctx["med_dl"], s_cfg)
        med_s1, _, ref_s1 = _eval_all(ctx, t.model)

        s_cfg.name = "legal"
        t.train_stage(ctx["legal_dl"], s_cfg)
        med_s2, legal_s2, ref_s2 = _eval_all(ctx, t.model)
        t.merge_and_unload()
        del t; _cleanup()
        results.append(_record(ctx, f"lora_r{lc['rank']}_lr{lc['lr']:.0e}", "lora",
                               {"lr": lc["lr"], "rank": lc["rank"]},
                               med_s1, ref_s1, med_s2, legal_s2, ref_s2))

    import json, os
    os.makedirs("/outputs", exist_ok=True)
    data = {"baseline": {"med": ctx["base_med"], "legal": ctx["base_legal"], "ref": ctx["base_ref"]}, "results": results}
    with open("/outputs/sweep_fair_lora.json", "w") as f:
        json.dump(data, f, indent=2)
    output_volume.commit()
    print(f"LoRA: saved {len(results)} results")
    return data


# ── Orchestrator (runs on Modal CPU, keeps GPU functions alive) ──
@app.function(image=image, timeout=3600 * 4, volumes={"/outputs": output_volume})
def orchestrate():
    import json, os

    print("Fair HP sweep — 3 GPUs in parallel...")
    print("  GPU 1: Vanilla + EWC (8 configs)")
    print("  GPU 2: SGN (6 configs)")
    print("  GPU 3: LoRA (7 configs)")

    ewc_future = sweep_ewc.spawn()
    sgn_future = sweep_sgn.spawn()
    lora_future = sweep_lora.spawn()

    print("All 3 GPUs launched. Waiting for results...")

    all_results = []
    baseline = None
    for name, future in [("EWC+Vanilla", ewc_future), ("SGN", sgn_future), ("LoRA", lora_future)]:
        try:
            data = future.get()
            print(f"{name} done: {len(data['results'])} configs")
            all_results.extend(data["results"])
            if baseline is None:
                baseline = data["baseline"]
        except Exception as e:
            print(f"{name} FAILED: {e}")
            print(f"  (partial results may be on Modal volume as sweep_fair_*.json)")

    if not all_results:
        print("No results collected! Check Modal volume for partial data.")
        return

    if baseline is None:
        baseline = {"med": 14.19, "legal": 46.75, "ref": 20.82}

    print(f"\n{'='*90}")
    print("FAIR SWEEP — ALL METHODS (sorted by forgetting)")
    print(f"{'='*90}")
    print(f"Baseline: med={baseline['med']:.2f}, legal={baseline['legal']:.2f}, ref={baseline['ref']:.2f}\n")
    print(f"{'Label':<25} {'MedΔ':>7} {'LegΔ':>7} {'Forget':>8} {'RefΔ':>7}")
    print("-" * 60)
    for r in sorted(all_results, key=lambda x: x["med_forget"]):
        print(f"{r['label']:<25} {r['med_learn']:>+7.1f} {r['legal_learn']:>+7.1f} "
              f"{r['med_forget']:>+8.2f} {r['ref_damage']:>+7.1f}")

    combined = {"baseline": baseline, "results": all_results}
    os.makedirs("/outputs", exist_ok=True)
    with open("/outputs/sweep_fair.json", "w") as f:
        json.dump(combined, f, indent=2)
    output_volume.commit()
    print(f"\nSaved to Modal volume: sweep_fair.json ({len(all_results)} configs)")
    return combined


@app.local_entrypoint()
def main():
    print("Launching orchestrator on Modal (safe to disconnect)...")
    orchestrate.remote()
    print("Done.")
