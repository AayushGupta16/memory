"""9B remaining experiments: EWC (4x A100) + Multi-layer SGN (2x A100).

Appends to existing 9B results (vanilla + single-layer SGN already done).
EWC needs 4 GPUs because Fisher storage is ~36 GB on top of model + optimizer.

Usage:
    uv run modal run --detach scripts/run_9b_remaining.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-9b-remaining")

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

N_TRAIN = 1000
MAX_LEN = 512
BS = 2


def _load_9b_setup(device="cuda"):
    """Common setup for 9B experiments."""
    import os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity

    print("Loading Gemma 2 9B...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-9b", torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b")
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading data...")
    medical = load_domain("medical", n_train=N_TRAIN, n_eval=100, n_ref=200)
    legal = load_domain("legal", n_train=N_TRAIN, n_eval=100, n_ref=200)

    med_dl = make_dataloader(medical.train_texts, tokenizer, max_length=MAX_LEN, batch_size=BS)
    legal_dl = make_dataloader(legal.train_texts, tokenizer, max_length=MAX_LEN, batch_size=BS)
    s_cfg = StageConfig(name="s", epochs=1, batch_size=BS, gradient_accumulation_steps=8)

    me, le, rt = medical.eval_texts[:100], legal.eval_texts[:100], medical.reference_texts[:100]

    print("Baseline eval...")
    bm = evaluate_perplexity(model, tokenizer, me, max_seq_len=MAX_LEN, device=device)
    bl = evaluate_perplexity(model, tokenizer, le, max_seq_len=MAX_LEN, device=device)
    br = evaluate_perplexity(model, tokenizer, rt, max_seq_len=MAX_LEN, device=device)
    print(f"  Baseline: med={bm:.2f}, legal={bl:.2f}, ref={br:.2f}")

    return {
        "model": model, "tokenizer": tokenizer,
        "medical": medical, "legal": legal,
        "med_dl": med_dl, "legal_dl": legal_dl, "s_cfg": s_cfg,
        "me": me, "le": le, "rt": rt,
        "bm": bm, "bl": bl, "br": br, "device": device,
    }


# ═══════════════════════════════════════════════════════════════════
# EWC on 9B — 4x A100 for Fisher memory
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB:4", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_9b_ewc():
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import EWCTrainer

    ctx = _load_9b_setup()
    model, tok = ctx["model"], ctx["tokenizer"]
    s_cfg = ctx["s_cfg"]

    print(f"\n{'#'*70}\n# 9B EWC (4x A100)\n{'#'*70}")

    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()

    t = EWCTrainer(model, tok, cfg, device=ctx["device"])
    s_cfg.name = "medical"
    t.train_stage(ctx["med_dl"], s_cfg)
    ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs1 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    print("Computing Fisher...")
    t.compute_fisher(ctx["med_dl"], n_batches=100)

    s_cfg.name = "legal"
    t.train_stage(ctx["legal_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    bm, bl, br = ctx["bm"], ctx["bl"], ctx["br"]
    print(f"\n  EWC 9B Results:")
    print(f"    Med:   {bm:.2f} → {ms1:.2f} → {ms2:.2f} (forget: {ms2-ms1:+.2f})")
    print(f"    Legal: {bl:.2f} → {ls2:.2f} (learn: {ls2-bl:+.2f})")
    print(f"    Ref:   {br:.2f} → {rs1:.2f} → {rs2:.2f} (Δ: {rs2-br:+.2f})")

    r = {
        "method": "ewc", "model": "gemma-2-9b", "gpus": 4,
        "baseline": {"med": bm, "legal": bl, "ref": br},
        "med_s1": ms1, "ref_s1": rs1,
        "med_s2": ms2, "legal_s2": ls2, "ref_s2": rs2,
        "med_forget": ms2 - ms1, "legal_learn": ls2 - bl, "ref_damage": rs2 - br,
    }
    os.makedirs("/outputs/definitive", exist_ok=True)
    with open("/outputs/definitive/9b_ewc.json", "w") as f:
        json.dump(r, f, indent=2)
    output_volume.commit()
    print("Saved 9b_ewc.json")
    return r


# ═══════════════════════════════════════════════════════════════════
# Multi-layer SGN on 9B — 2x A100
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB:2", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_9b_sgn_multilayer():
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.evaluate import evaluate_perplexity
    from sgn.lr_modulation import build_multi_layer_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.sae_analysis import (
        classify_features, collect_multi_layer_activations,
        load_multi_layer_saes,
    )
    from sgn.trainer import SGNTrainer

    ctx = _load_9b_setup()
    model, tok = ctx["model"], ctx["tokenizer"]
    s_cfg = ctx["s_cfg"]
    cfg = ExperimentConfig()

    # 9B has 42 layers — use SAEs at 5 evenly spaced layers
    SAE_LAYERS = [8, 16, 24, 32, 40]
    print(f"\n{'#'*70}\n# 9B MULTI-LAYER SGN — layers {SAE_LAYERS}\n{'#'*70}")

    print("Loading 5 SAEs for 9B...")
    saes = load_multi_layer_saes(
        layers=SAE_LAYERS,
        release="gemma-scope-9b-pt-res-canonical",
        device=ctx["device"],
    )

    model.gradient_checkpointing_enable()

    # Stage 1: Medical
    print("Multi-layer SAE analysis (medical)...")
    s_acts = collect_multi_layer_activations(
        model, tok, saes, ctx["medical"].train_texts[:200],
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    r_acts = collect_multi_layer_activations(
        model, tok, saes, ctx["medical"].reference_texts[:200],
        max_seq_len=256, batch_size=BS, device=ctx["device"])

    clfs = {}
    for layer in SAE_LAYERS:
        sa, sf = s_acts[layer]
        ra, _ = r_acts[layer]
        clfs[layer] = classify_features(sa, ra, cfg.plasticity, stage_frequencies=sf)

    mask = build_multi_layer_lr_mask(model, saes, clfs, cfg.plasticity, device=ctx["device"])
    pmap = PlasticityMap(n_features=saes[SAE_LAYERS[0]].cfg.d_sae)
    pmap.update_after_stage("medical", clfs[SAE_LAYERS[len(SAE_LAYERS)//2]])

    t = SGNTrainer(model, tok, cfg, lr_mask=mask, device=ctx["device"])
    s_cfg.name = "medical"
    t.train_stage(ctx["med_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs1 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    # Stage 2: Legal
    print("Multi-layer SAE analysis (legal)...")
    s_acts2 = collect_multi_layer_activations(
        model, tok, saes, ctx["legal"].train_texts[:200],
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    r_acts2 = collect_multi_layer_activations(
        model, tok, saes, ctx["legal"].reference_texts[:200],
        max_seq_len=256, batch_size=BS, device=ctx["device"])

    prev_c = pmap.get_crystallized_for_next_stage()
    clfs2 = {}
    for layer in SAE_LAYERS:
        sa, sf = s_acts2[layer]
        ra, _ = r_acts2[layer]
        clfs2[layer] = classify_features(sa, ra, cfg.plasticity,
                                         previously_crystallized=prev_c, stage_frequencies=sf)

    mask2 = build_multi_layer_lr_mask(model, saes, clfs2, cfg.plasticity, device=ctx["device"])

    # Free SAEs before training
    del saes; gc.collect(); torch.cuda.empty_cache()

    t = SGNTrainer(model, tok, cfg, lr_mask=mask2, device=ctx["device"])
    s_cfg.name = "legal"
    t.train_stage(ctx["legal_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    bm, bl, br = ctx["bm"], ctx["bl"], ctx["br"]
    print(f"\n  Multi-layer SGN 9B Results:")
    print(f"    Med:   {bm:.2f} → {ms1:.2f} → {ms2:.2f} (forget: {ms2-ms1:+.2f})")
    print(f"    Legal: {bl:.2f} → {ls2:.2f} (learn: {ls2-bl:+.2f})")
    print(f"    Ref:   {br:.2f} → {rs1:.2f} → {rs2:.2f} (Δ: {rs2-br:+.2f})")

    r = {
        "method": "sgn_multilayer", "model": "gemma-2-9b", "sae_layers": SAE_LAYERS,
        "baseline": {"med": bm, "legal": bl, "ref": br},
        "med_s1": ms1, "ref_s1": rs1,
        "med_s2": ms2, "legal_s2": ls2, "ref_s2": rs2,
        "med_forget": ms2 - ms1, "legal_learn": ls2 - bl, "ref_damage": rs2 - br,
    }
    os.makedirs("/outputs/definitive", exist_ok=True)
    with open("/outputs/definitive/9b_sgn_multilayer.json", "w") as f:
        json.dump(r, f, indent=2)
    output_volume.commit()
    print("Saved 9b_sgn_multilayer.json")
    return r


# ═══════════════════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════════════════

@app.function(image=image, timeout=3600 * 5, volumes={"/outputs": output_volume})
def orchestrate():
    import json, os

    print("9B remaining experiments: 6 GPUs total")
    print("  GPU 1-4: EWC 9B (4x A100 for Fisher memory)")
    print("  GPU 5-6: Multi-layer SGN 9B (2x A100)")

    ewc_f = run_9b_ewc.spawn()
    sgn_ml_f = run_9b_sgn_multilayer.spawn()

    print("Both jobs launched. Waiting...")

    results = {}
    for name, future in [("9b_ewc", ewc_f), ("9b_sgn_multilayer", sgn_ml_f)]:
        try:
            results[name] = future.get()
            print(f"  ✓ {name} complete")
        except Exception as e:
            print(f"  ✗ {name} FAILED: {e}")

    # Print comparison with existing results
    print(f"\n{'='*70}")
    print("9B MODEL — FULL COMPARISON (2-stage medical → legal)")
    print(f"{'='*70}")
    print(f"{'Method':<20} {'Med Learn':>10} {'Med Forget':>11} {'Legal Learn':>12} {'Ref Δ':>8} {'GPUs':>6}")
    print("-" * 70)

    # Load existing results
    for method in ["vanilla", "sgn", "ewc", "sgn_multilayer"]:
        fname = f"/outputs/definitive/9b_{method}.json"
        if os.path.exists(fname):
            with open(fname) as f:
                r = json.load(f)
            bl = r["baseline"]
            ml = r["med_s1"] - bl["med"]
            gpus = r.get("gpus", 2)
            label = r.get("method", method)
            print(f"  {label:<18} {ml:>+10.2f} {r['med_forget']:>+11.2f} {r['legal_learn']:>+12.2f} {r['ref_damage']:>+8.2f} {gpus:>6}")

    output_volume.commit()
    return results


@app.local_entrypoint()
def main():
    print("Launching 9B remaining experiments (safe to disconnect)...")
    orchestrate.remote()
    print("Done!")
