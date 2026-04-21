"""LR sweep for Gemma 3 4B — find optimal LR before definitive runs.

3 methods (Vanilla, SGN, EWC) × 5 LRs, 2-stage medical→legal, 1K samples.
3 GPUs in parallel (one per method).

Usage:
    uv run modal run --detach scripts/sweep_gemma3_4b_lr.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-g3-4b-sweep")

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

MODEL_NAME = "google/gemma-3-4b-pt"
SAE_RELEASE = "gemma-scope-2-4b-pt-res"
LRS = [2e-6, 5e-6, 1e-5, 2e-5, 5e-5]
N_TRAIN = 1000
MAX_LEN = 512
BS = 4


def _setup(device="cuda"):
    import os
    os.environ["HF_HOME"] = "/cache"
    import copy, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.data import load_domain, tokenize_texts
    from sgn.evaluate import evaluate_perplexity
    from torch.utils.data import DataLoader

    print(f"Loading {MODEL_NAME}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    n_layers = getattr(model.config, "num_hidden_layers",
                       getattr(model.config, "text_config", model.config).num_hidden_layers)
    print(f"  {n_layers} layers, {sum(p.numel() for p in model.parameters())/1e9:.1f}B params")

    print("Loading data...")
    medical = load_domain("medical", n_train=N_TRAIN, n_eval=100, n_ref=200)
    legal = load_domain("legal", n_train=N_TRAIN, n_eval=100, n_ref=200)

    def _make_dl(texts):
        ds = tokenize_texts(texts, tokenizer, MAX_LEN)
        ds.encodings["token_type_ids"] = torch.zeros_like(ds.encodings["input_ids"])
        return DataLoader(ds, batch_size=BS, shuffle=True)

    med_dl = _make_dl(medical.train_texts)
    legal_dl = _make_dl(legal.train_texts)
    me, le, rt = medical.eval_texts[:100], legal.eval_texts[:100], medical.reference_texts[:100]

    print("Baseline eval...")
    bm = evaluate_perplexity(model, tokenizer, me, max_seq_len=MAX_LEN, device=device)
    bl = evaluate_perplexity(model, tokenizer, le, max_seq_len=MAX_LEN, device=device)
    br = evaluate_perplexity(model, tokenizer, rt, max_seq_len=MAX_LEN, device=device)
    print(f"  Baseline: med={bm:.2f}, legal={bl:.2f}, ref={br:.2f}")

    return {
        "model": model, "tokenizer": tokenizer, "base_state": base_state,
        "n_layers": n_layers, "medical": medical, "legal": legal,
        "med_dl": med_dl, "legal_dl": legal_dl,
        "me": me, "le": le, "rt": rt,
        "bm": bm, "bl": bl, "br": br, "device": device,
    }


# ═══════════════════════════════════════════════════════════════════
# Vanilla LR sweep
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_vanilla():
    import gc, json, os, torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import VanillaTrainer

    ctx = _setup()
    model, tok = ctx["model"], ctx["tokenizer"]
    s_cfg = StageConfig(name="s", epochs=1, batch_size=BS, gradient_accumulation_steps=4)
    results = []

    print(f"\n{'='*60}\n  VANILLA LR SWEEP (Gemma 3 4B)\n{'='*60}")
    for lr in LRS:
        model.load_state_dict(ctx["base_state"])
        model.gradient_checkpointing_enable()
        torch.cuda.empty_cache(); gc.collect()

        cfg = ExperimentConfig()
        cfg.training.vanilla_lr = lr

        t = VanillaTrainer(model, tok, cfg, device=ctx["device"])
        s_cfg.name = "medical"
        t.train_stage(ctx["med_dl"], s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()
        ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])

        t = VanillaTrainer(model, tok, cfg, device=ctx["device"])
        s_cfg.name = "legal"
        t.train_stage(ctx["legal_dl"], s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

        ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
        ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
        rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

        r = {"method": "vanilla", "lr": lr,
             "med_learn": round(ms1 - ctx["bm"], 2), "med_forget": round(ms2 - ms1, 2),
             "legal_learn": round(ls2 - ctx["bl"], 2), "ref_damage": round(rs2 - ctx["br"], 2)}
        results.append(r)
        print(f"  lr={lr:.0e}: med_learn={r['med_learn']:+.1f} forget={r['med_forget']:+.2f} "
              f"legal={r['legal_learn']:+.1f} ref={r['ref_damage']:+.1f}")

    os.makedirs("/outputs/definitive", exist_ok=True)
    data = {"model": MODEL_NAME, "baseline": {"med": ctx["bm"], "legal": ctx["bl"], "ref": ctx["br"]}, "results": results}
    with open("/outputs/definitive/g3_4b_sweep_vanilla.json", "w") as f:
        json.dump(data, f, indent=2)
    output_volume.commit()
    return data


# ═══════════════════════════════════════════════════════════════════
# SGN LR sweep
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_sgn():
    import gc, json, os, torch
    from sae_lens import SAE
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.evaluate import evaluate_perplexity
    from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.trainer import SGNTrainer

    ctx = _setup()
    model, tok = ctx["model"], ctx["tokenizer"]
    s_cfg = StageConfig(name="s", epochs=1, batch_size=BS, gradient_accumulation_steps=4)
    mid_layer = 17

    print(f"Loading SAE (layer {mid_layer})...")
    sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=f"layer_{mid_layer}_width_16k_l0_small",
                              device=ctx["device"])
    sae_layer = mid_layer

    # Pre-compute activations on base model (reused across LRs)
    print("Collecting base activations...")
    med_acts, med_freqs = collect_sae_activation_frequencies(
        model, tok, sae, ctx["medical"].train_texts[:200], sae_layer,
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    ref_acts, _ = collect_sae_activation_frequencies(
        model, tok, sae, ctx["medical"].reference_texts[:200], sae_layer,
        max_seq_len=256, batch_size=BS, device=ctx["device"])

    results = []
    print(f"\n{'='*60}\n  SGN LR SWEEP (Gemma 3 4B, layer {mid_layer})\n{'='*60}")
    for lr in LRS:
        model.load_state_dict(ctx["base_state"])
        model.gradient_checkpointing_enable()
        torch.cuda.empty_cache(); gc.collect()

        cfg = ExperimentConfig()
        cfg.plasticity.lr_base = lr

        clf = classify_features(med_acts, ref_acts, cfg.plasticity, stage_frequencies=med_freqs)
        mask = build_lr_mask(model, sae, clf, cfg.plasticity, sae_layer, device=ctx["device"])
        pmap = PlasticityMap(n_features=sae.cfg.d_sae)
        pmap.update_after_stage("medical", clf)

        t = SGNTrainer(model, tok, cfg, lr_mask=mask, device=ctx["device"])
        s_cfg.name = "medical"
        t.train_stage(ctx["med_dl"], s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()
        ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])

        # Stage 2 mask
        leg_acts, leg_freqs = collect_sae_activation_frequencies(
            model, tok, sae, ctx["legal"].train_texts[:200], sae_layer,
            max_seq_len=256, batch_size=BS, device=ctx["device"])
        leg_ref_acts, _ = collect_sae_activation_frequencies(
            model, tok, sae, ctx["legal"].reference_texts[:200], sae_layer,
            max_seq_len=256, batch_size=BS, device=ctx["device"])
        prev_c = pmap.get_crystallized_for_next_stage()
        clf2 = classify_features(leg_acts, leg_ref_acts, cfg.plasticity,
                                 previously_crystallized=prev_c, stage_frequencies=leg_freqs)
        mask2 = build_lr_mask(model, sae, clf2, cfg.plasticity, sae_layer, device=ctx["device"])

        t = SGNTrainer(model, tok, cfg, lr_mask=mask2, device=ctx["device"])
        s_cfg.name = "legal"
        t.train_stage(ctx["legal_dl"], s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

        ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
        ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
        rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

        r = {"method": "sgn", "lr": lr,
             "med_learn": round(ms1 - ctx["bm"], 2), "med_forget": round(ms2 - ms1, 2),
             "legal_learn": round(ls2 - ctx["bl"], 2), "ref_damage": round(rs2 - ctx["br"], 2)}
        results.append(r)
        print(f"  lr={lr:.0e}: med_learn={r['med_learn']:+.1f} forget={r['med_forget']:+.2f} "
              f"legal={r['legal_learn']:+.1f} ref={r['ref_damage']:+.1f}")

    del sae; torch.cuda.empty_cache()
    os.makedirs("/outputs/definitive", exist_ok=True)
    data = {"model": MODEL_NAME, "baseline": {"med": ctx["bm"], "legal": ctx["bl"], "ref": ctx["br"]}, "results": results}
    with open("/outputs/definitive/g3_4b_sweep_sgn.json", "w") as f:
        json.dump(data, f, indent=2)
    output_volume.commit()
    return data


# ═══════════════════════════════════════════════════════════════════
# EWC LR sweep
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def sweep_ewc():
    import gc, json, os, torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import EWCTrainer

    ctx = _setup()
    model, tok = ctx["model"], ctx["tokenizer"]
    s_cfg = StageConfig(name="s", epochs=1, batch_size=BS, gradient_accumulation_steps=4)
    results = []

    print(f"\n{'='*60}\n  EWC LR SWEEP (Gemma 3 4B)\n{'='*60}")
    for lr in LRS:
        model.load_state_dict(ctx["base_state"])
        model.gradient_checkpointing_enable()
        torch.cuda.empty_cache(); gc.collect()

        cfg = ExperimentConfig()
        cfg.training.ewc_lr = lr

        t = EWCTrainer(model, tok, cfg, device=ctx["device"])
        s_cfg.name = "medical"
        t.train_stage(ctx["med_dl"], s_cfg)
        ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])

        t.compute_fisher(ctx["med_dl"], n_batches=100)
        s_cfg.name = "legal"
        t.train_stage(ctx["legal_dl"], s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

        ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
        ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
        rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

        r = {"method": "ewc", "lr": lr,
             "med_learn": round(ms1 - ctx["bm"], 2), "med_forget": round(ms2 - ms1, 2),
             "legal_learn": round(ls2 - ctx["bl"], 2), "ref_damage": round(rs2 - ctx["br"], 2)}
        results.append(r)
        print(f"  lr={lr:.0e}: med_learn={r['med_learn']:+.1f} forget={r['med_forget']:+.2f} "
              f"legal={r['legal_learn']:+.1f} ref={r['ref_damage']:+.1f}")

    os.makedirs("/outputs/definitive", exist_ok=True)
    data = {"model": MODEL_NAME, "baseline": {"med": ctx["bm"], "legal": ctx["bl"], "ref": ctx["br"]}, "results": results}
    with open("/outputs/definitive/g3_4b_sweep_ewc.json", "w") as f:
        json.dump(data, f, indent=2)
    output_volume.commit()
    return data


# ═══════════════════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════════════════

@app.function(image=image, timeout=3600 * 5, volumes={"/outputs": output_volume})
def orchestrate():
    import json, os

    print("Gemma 3 4B LR sweep — 3 GPUs")
    print(f"  LRs: {LRS}")

    futures = {
        "vanilla": sweep_vanilla.spawn(),
        "sgn": sweep_sgn.spawn(),
        "ewc": sweep_ewc.spawn(),
    }

    print("All 3 launched. Waiting...")
    all_results = []
    baseline = None
    for name, future in futures.items():
        try:
            data = future.get()
            all_results.extend(data["results"])
            if baseline is None:
                baseline = data["baseline"]
            print(f"  ✓ {name} done ({len(data['results'])} configs)")
        except Exception as e:
            print(f"  ✗ {name} FAILED: {e}")

    print(f"\n{'='*70}")
    print(f"GEMMA 3 4B LR SWEEP RESULTS")
    print(f"{'='*70}")
    if baseline:
        print(f"Baseline: med={baseline['med']:.2f}, legal={baseline['legal']:.2f}, ref={baseline['ref']:.2f}\n")
    print(f"{'Method':<10} {'LR':<10} {'MedLearn':>9} {'Forget':>8} {'LegLearn':>9} {'RefΔ':>7}")
    print("-" * 55)
    for r in sorted(all_results, key=lambda x: (x["method"], x["lr"])):
        print(f"{r['method']:<10} {r['lr']:<10.0e} {r['med_learn']:>+9.2f} {r['med_forget']:>+8.2f} "
              f"{r['legal_learn']:>+9.2f} {r['ref_damage']:>+7.2f}")

    os.makedirs("/outputs/definitive", exist_ok=True)
    with open("/outputs/definitive/g3_4b_sweep_combined.json", "w") as f:
        json.dump({"baseline": baseline, "results": all_results}, f, indent=2)
    output_volume.commit()
    return {"baseline": baseline, "results": all_results}


@app.local_entrypoint()
def main():
    print("Gemma 3 4B LR sweep (3 GPUs, safe to disconnect)...")
    orchestrate.remote()
    print("Done!")
