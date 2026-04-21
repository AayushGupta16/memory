"""Gemma 3 4B scaling experiment with Gemma Scope 2 SAEs.

Tests SGN (single + multi-layer), EWC, and Vanilla on Gemma 3 4B.
2-stage (medical → legal), 1K samples.
Each method on its own A100-80GB (4B fits on a single GPU).

Usage:
    uv run modal run --detach scripts/run_gemma3_4b.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-gemma3-4b")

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
SAE_RELEASE_ALL = "gemma-scope-2-4b-pt-res-all"
N_TRAIN = 1000
MAX_LEN = 512
BS = 4


def _setup(device="cuda"):
    import os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity

    print(f"Loading {MODEL_NAME}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    n_layers = getattr(model.config, 'num_hidden_layers',
                       getattr(model.config, 'text_config', model.config).num_hidden_layers)
    print(f"  Model has {n_layers} layers, {sum(p.numel() for p in model.parameters())/1e9:.1f}B params")

    print("Loading data...")
    medical = load_domain("medical", n_train=N_TRAIN, n_eval=100, n_ref=200)
    legal = load_domain("legal", n_train=N_TRAIN, n_eval=100, n_ref=200)

    def _make_dl_g3(texts, tok, max_length, batch_size):
        """Dataloader that adds token_type_ids=0 for Gemma 3."""
        from sgn.data import tokenize_texts
        from torch.utils.data import DataLoader
        import torch
        ds = tokenize_texts(texts, tok, max_length)
        ds.encodings["token_type_ids"] = torch.zeros_like(ds.encodings["input_ids"])
        return DataLoader(ds, batch_size=batch_size, shuffle=True)

    med_dl = _make_dl_g3(medical.train_texts, tokenizer, MAX_LEN, BS)
    legal_dl = _make_dl_g3(legal.train_texts, tokenizer, MAX_LEN, BS)
    s_cfg = StageConfig(name="s", epochs=1, batch_size=BS, gradient_accumulation_steps=4)

    me, le, rt = medical.eval_texts[:100], legal.eval_texts[:100], medical.reference_texts[:100]

    print("Baseline eval...")
    bm = evaluate_perplexity(model, tokenizer, me, max_seq_len=MAX_LEN, device=device)
    bl = evaluate_perplexity(model, tokenizer, le, max_seq_len=MAX_LEN, device=device)
    br = evaluate_perplexity(model, tokenizer, rt, max_seq_len=MAX_LEN, device=device)
    print(f"  Baseline: med={bm:.2f}, legal={bl:.2f}, ref={br:.2f}")

    return {
        "model": model, "tokenizer": tokenizer, "n_layers": n_layers,
        "medical": medical, "legal": legal,
        "med_dl": med_dl, "legal_dl": legal_dl, "s_cfg": s_cfg,
        "me": me, "le": le, "rt": rt,
        "bm": bm, "bl": bl, "br": br, "device": device,
    }


def _save_result(result, filename):
    import json, os
    os.makedirs("/outputs/definitive", exist_ok=True)
    with open(f"/outputs/definitive/{filename}", "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()
    print(f"  Saved {filename}")


def _find_sae_layers(n_model_layers: int, n_saes: int = 5) -> list[int]:
    """Pick evenly spaced layers for multi-layer SAE."""
    step = n_model_layers // (n_saes + 1)
    return [step * (i + 1) for i in range(n_saes)]


def _sae_id(layer: int) -> str:
    """Construct SAE ID for Gemma Scope 2 format."""
    return f"layer_{layer}_width_16k_l0_small"


# ═══════════════════════════════════════════════════════════════════
# SGN single-layer on Gemma 3 4B
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_sgn_single():
    import gc, torch
    from sgn.config import ExperimentConfig
    from sgn.evaluate import evaluate_perplexity
    from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.trainer import SGNTrainer
    from sae_lens import SAE

    ctx = _setup()
    model, tok, s_cfg = ctx["model"], ctx["tokenizer"], ctx["s_cfg"]
    cfg = ExperimentConfig()
    mid_layer = 17  # available in gemma-scope-2-4b-pt-res subset (layers 9, 17, 22, 29)

    print(f"\n{'#'*70}\n# Gemma 3 4B: SGN single-layer (layer {mid_layer})\n{'#'*70}")

    print(f"  Loading SAE at layer {mid_layer}...")
    sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=_sae_id(mid_layer), device=ctx["device"])
    sae_layer = mid_layer

    model.gradient_checkpointing_enable()
    pmap = PlasticityMap(n_features=sae.cfg.d_sae)

    # Stage 1: Medical
    sa, sf = collect_sae_activation_frequencies(
        model, tok, sae, ctx["medical"].train_texts[:200], sae_layer,
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    ra, _ = collect_sae_activation_frequencies(
        model, tok, sae, ctx["medical"].reference_texts[:200], sae_layer,
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    clf = classify_features(sa, ra, cfg.plasticity, stage_frequencies=sf)
    mask = build_lr_mask(model, sae, clf, cfg.plasticity, sae_layer, device=ctx["device"])
    pmap.update_after_stage("medical", clf)

    t = SGNTrainer(model, tok, cfg, lr_mask=mask, device=ctx["device"])
    s_cfg.name = "medical"
    t.train_stage(ctx["med_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()
    ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs1 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    # Stage 2: Legal
    sa2, sf2 = collect_sae_activation_frequencies(
        model, tok, sae, ctx["legal"].train_texts[:200], sae_layer,
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    ra2, _ = collect_sae_activation_frequencies(
        model, tok, sae, ctx["legal"].reference_texts[:200], sae_layer,
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    prev_c = pmap.get_crystallized_for_next_stage()
    clf2 = classify_features(sa2, ra2, cfg.plasticity, previously_crystallized=prev_c, stage_frequencies=sf2)
    mask2 = build_lr_mask(model, sae, clf2, cfg.plasticity, sae_layer, device=ctx["device"])
    del sae; gc.collect(); torch.cuda.empty_cache()

    t = SGNTrainer(model, tok, cfg, lr_mask=mask2, device=ctx["device"])
    s_cfg.name = "legal"
    t.train_stage(ctx["legal_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    bm, bl, br = ctx["bm"], ctx["bl"], ctx["br"]
    print(f"\n  SGN single-layer (Gemma 3 4B):")
    print(f"    Med:   {bm:.2f} → {ms1:.2f} → {ms2:.2f} (forget: {ms2-ms1:+.2f})")
    print(f"    Legal: {bl:.2f} → {ls2:.2f} (learn: {ls2-bl:+.2f})")
    print(f"    Ref:   {br:.2f} → {rs1:.2f} → {rs2:.2f} (Δ: {rs2-br:+.2f})")

    r = {"method": "sgn", "model": MODEL_NAME, "sae_layer": mid_layer,
         "baseline": {"med": bm, "legal": bl, "ref": br},
         "med_s1": ms1, "ref_s1": rs1, "med_s2": ms2, "legal_s2": ls2, "ref_s2": rs2,
         "med_forget": ms2-ms1, "legal_learn": ls2-bl, "ref_damage": rs2-br}
    _save_result(r, "g3_4b_sgn.json")
    return r


# ═══════════════════════════════════════════════════════════════════
# SGN multi-layer on Gemma 3 4B
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_sgn_multi():
    import gc, torch
    from sae_lens import SAE
    from sgn.config import ExperimentConfig
    from sgn.evaluate import evaluate_perplexity
    from sgn.sae_analysis import classify_features, collect_multi_layer_activations
    from sgn.lr_modulation import build_multi_layer_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.trainer import SGNTrainer

    ctx = _setup()
    model, tok, s_cfg = ctx["model"], ctx["tokenizer"], ctx["s_cfg"]
    cfg = ExperimentConfig()

    sae_layers = _find_sae_layers(ctx["n_layers"])
    print(f"\n{'#'*70}\n# Gemma 3 4B: SGN multi-layer (layers {sae_layers})\n{'#'*70}")

    print("Loading SAEs...")
    saes = {}
    for layer in sae_layers:
        print(f"  Loading SAE layer {layer}...")
        saes[layer] = SAE.from_pretrained(release=SAE_RELEASE_ALL, sae_id=_sae_id(layer), device=ctx["device"])

    model.gradient_checkpointing_enable()
    pmap = PlasticityMap(n_features=saes[sae_layers[0]].cfg.d_sae)

    # Stage 1: Medical
    print("  Multi-layer analysis (medical)...")
    s_acts = collect_multi_layer_activations(
        model, tok, saes, ctx["medical"].train_texts[:200],
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    r_acts = collect_multi_layer_activations(
        model, tok, saes, ctx["medical"].reference_texts[:200],
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    clfs = {}
    for layer in sae_layers:
        sa, sf = s_acts[layer]
        ra, _ = r_acts[layer]
        clfs[layer] = classify_features(sa, ra, cfg.plasticity, stage_frequencies=sf)
    mask = build_multi_layer_lr_mask(model, saes, clfs, cfg.plasticity, device=ctx["device"])
    pmap.update_after_stage("medical", clfs[sae_layers[len(sae_layers)//2]])

    t = SGNTrainer(model, tok, cfg, lr_mask=mask, device=ctx["device"])
    s_cfg.name = "medical"
    t.train_stage(ctx["med_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()
    ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs1 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    # Stage 2: Legal
    print("  Multi-layer analysis (legal)...")
    s_acts2 = collect_multi_layer_activations(
        model, tok, saes, ctx["legal"].train_texts[:200],
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    r_acts2 = collect_multi_layer_activations(
        model, tok, saes, ctx["legal"].reference_texts[:200],
        max_seq_len=256, batch_size=BS, device=ctx["device"])
    prev_c = pmap.get_crystallized_for_next_stage()
    clfs2 = {}
    for layer in sae_layers:
        sa, sf = s_acts2[layer]
        ra, _ = r_acts2[layer]
        clfs2[layer] = classify_features(sa, ra, cfg.plasticity, previously_crystallized=prev_c, stage_frequencies=sf)
    mask2 = build_multi_layer_lr_mask(model, saes, clfs2, cfg.plasticity, device=ctx["device"])
    del saes; gc.collect(); torch.cuda.empty_cache()

    t = SGNTrainer(model, tok, cfg, lr_mask=mask2, device=ctx["device"])
    s_cfg.name = "legal"
    t.train_stage(ctx["legal_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    bm, bl, br = ctx["bm"], ctx["bl"], ctx["br"]
    print(f"\n  SGN multi-layer (Gemma 3 4B):")
    print(f"    Med:   {bm:.2f} → {ms1:.2f} → {ms2:.2f} (forget: {ms2-ms1:+.2f})")
    print(f"    Legal: {bl:.2f} → {ls2:.2f} (learn: {ls2-bl:+.2f})")
    print(f"    Ref:   {br:.2f} → {rs1:.2f} → {rs2:.2f} (Δ: {rs2-br:+.2f})")

    r = {"method": "sgn_multilayer", "model": MODEL_NAME, "sae_layers": sae_layers,
         "baseline": {"med": bm, "legal": bl, "ref": br},
         "med_s1": ms1, "ref_s1": rs1, "med_s2": ms2, "legal_s2": ls2, "ref_s2": rs2,
         "med_forget": ms2-ms1, "legal_learn": ls2-bl, "ref_damage": rs2-br}
    _save_result(r, "g3_4b_sgn_multilayer.json")
    return r


# ═══════════════════════════════════════════════════════════════════
# EWC on Gemma 3 4B
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_ewc():
    import gc, torch
    from sgn.config import ExperimentConfig
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import EWCTrainer

    ctx = _setup()
    model, tok, s_cfg = ctx["model"], ctx["tokenizer"], ctx["s_cfg"]
    cfg = ExperimentConfig()

    print(f"\n{'#'*70}\n# Gemma 3 4B: EWC\n{'#'*70}")

    model.gradient_checkpointing_enable()
    t = EWCTrainer(model, tok, cfg, device=ctx["device"])
    s_cfg.name = "medical"
    t.train_stage(ctx["med_dl"], s_cfg)
    ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs1 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    print("  Computing Fisher...")
    t.compute_fisher(ctx["med_dl"], n_batches=100)
    s_cfg.name = "legal"
    t.train_stage(ctx["legal_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    bm, bl, br = ctx["bm"], ctx["bl"], ctx["br"]
    print(f"\n  EWC (Gemma 3 4B):")
    print(f"    Med:   {bm:.2f} → {ms1:.2f} → {ms2:.2f} (forget: {ms2-ms1:+.2f})")
    print(f"    Legal: {bl:.2f} → {ls2:.2f} (learn: {ls2-bl:+.2f})")
    print(f"    Ref:   {br:.2f} → {rs1:.2f} → {rs2:.2f} (Δ: {rs2-br:+.2f})")

    r = {"method": "ewc", "model": MODEL_NAME,
         "baseline": {"med": bm, "legal": bl, "ref": br},
         "med_s1": ms1, "ref_s1": rs1, "med_s2": ms2, "legal_s2": ls2, "ref_s2": rs2,
         "med_forget": ms2-ms1, "legal_learn": ls2-bl, "ref_damage": rs2-br}
    _save_result(r, "g3_4b_ewc.json")
    return r


# ═══════════════════════════════════════════════════════════════════
# Vanilla on Gemma 3 4B
# ═══════════════════════════════════════════════════════════════════

@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_vanilla():
    import gc, torch
    from sgn.config import ExperimentConfig
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import VanillaTrainer

    ctx = _setup()
    model, tok, s_cfg = ctx["model"], ctx["tokenizer"], ctx["s_cfg"]
    cfg = ExperimentConfig()

    print(f"\n{'#'*70}\n# Gemma 3 4B: Vanilla\n{'#'*70}")

    model.gradient_checkpointing_enable()
    t = VanillaTrainer(model, tok, cfg, device=ctx["device"])
    s_cfg.name = "medical"
    t.train_stage(ctx["med_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()
    ms1 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs1 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    t = VanillaTrainer(model, tok, cfg, device=ctx["device"])
    s_cfg.name = "legal"
    t.train_stage(ctx["legal_dl"], s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms2 = evaluate_perplexity(model, tok, ctx["me"], max_seq_len=MAX_LEN, device=ctx["device"])
    ls2 = evaluate_perplexity(model, tok, ctx["le"], max_seq_len=MAX_LEN, device=ctx["device"])
    rs2 = evaluate_perplexity(model, tok, ctx["rt"], max_seq_len=MAX_LEN, device=ctx["device"])

    bm, bl, br = ctx["bm"], ctx["bl"], ctx["br"]
    print(f"\n  Vanilla (Gemma 3 4B):")
    print(f"    Med:   {bm:.2f} → {ms1:.2f} → {ms2:.2f} (forget: {ms2-ms1:+.2f})")
    print(f"    Legal: {bl:.2f} → {ls2:.2f} (learn: {ls2-bl:+.2f})")
    print(f"    Ref:   {br:.2f} → {rs1:.2f} → {rs2:.2f} (Δ: {rs2-br:+.2f})")

    r = {"method": "vanilla", "model": MODEL_NAME,
         "baseline": {"med": bm, "legal": bl, "ref": br},
         "med_s1": ms1, "ref_s1": rs1, "med_s2": ms2, "legal_s2": ls2, "ref_s2": rs2,
         "med_forget": ms2-ms1, "legal_learn": ls2-bl, "ref_damage": rs2-br}
    _save_result(r, "g3_4b_vanilla.json")
    return r


# ═══════════════════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════════════════

@app.function(image=image, timeout=3600 * 5, volumes={"/outputs": output_volume})
def orchestrate():
    import json, os

    print("Gemma 3 4B scaling experiment — 4 GPUs")
    print("  GPU 1: SGN single-layer")
    print("  GPU 2: SGN multi-layer")
    print("  GPU 3: EWC")
    print("  GPU 4: Vanilla")

    futures = {
        "sgn": run_sgn_single.spawn(),
        "sgn_ml": run_sgn_multi.spawn(),
        "ewc": run_ewc.spawn(),
        "vanilla": run_vanilla.spawn(),
    }

    print("All 4 GPUs launched. Waiting...")
    results = {}
    for name, future in futures.items():
        try:
            results[name] = future.get()
            print(f"  ✓ {name} complete")
        except Exception as e:
            print(f"  ✗ {name} FAILED: {e}")

    print(f"\n{'='*70}")
    print("GEMMA 3 4B — 2-STAGE COMPARISON")
    print(f"{'='*70}")
    print(f"{'Method':<20} {'Med Learn':>10} {'Med Forget':>11} {'Legal Learn':>12} {'Ref Δ':>8}")
    print("-" * 65)
    for name in ["vanilla", "sgn", "sgn_ml", "ewc"]:
        if name in results:
            r = results[name]
            bl = r["baseline"]
            ml = r["med_s1"] - bl["med"]
            label = r.get("method", name)
            print(f"  {label:<18} {ml:>+10.2f} {r['med_forget']:>+11.2f} {r['legal_learn']:>+12.2f} {r['ref_damage']:>+8.2f}")

    output_volume.commit()
    return results


@app.local_entrypoint()
def main():
    print("Launching Gemma 3 4B experiments (4 GPUs, safe to disconnect)...")
    orchestrate.remote()
    print("Done!")
