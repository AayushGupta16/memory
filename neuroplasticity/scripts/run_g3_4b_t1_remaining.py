"""Rerun Track 1 SGN + EWC on Gemma 3 4B (8 stages each).

Longer timeout (8 hours) to handle streaming Fisher + SAE analysis overhead.

Usage:
    uv run modal run --detach scripts/run_g3_4b_t1_remaining.py
"""
from __future__ import annotations
import modal

app = modal.App("sgn-g3-4b-t1-retry")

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
N_TRAIN = 1000
MAX_LEN = 512
BS = 4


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


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 8,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_t1_sgn():
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sae_lens import SAE
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain
    from sgn.evaluate import evaluate_perplexity
    from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies
    from sgn.lr_modulation import build_lr_mask
    from sgn.plasticity_map import PlasticityMap
    from sgn.trainer import SGNTrainer

    device = "cuda"
    lr = 2e-5
    model, tok = _load_model(device)

    print(f"\n{'#'*70}\n# G3 4B TRACK 1: SGN (lr={lr:.0e})\n{'#'*70}")

    sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id="layer_17_width_16k_l0_small", device=device)
    sae_layer = 17
    pmap = PlasticityMap(n_features=sae.cfg.d_sae)

    print(f"Loading {len(T1_DOMAINS)} domains...")
    domain_data = {d: load_domain(d, n_train=N_TRAIN, n_eval=100, n_ref=200) for d in T1_DOMAINS}
    eval_texts = {d: domain_data[d].eval_texts for d in T1_DOMAINS}
    ref_texts = domain_data[T1_DOMAINS[0]].reference_texts[:100]

    baseline_ppls = {d: evaluate_perplexity(model, tok, eval_texts[d], max_seq_len=MAX_LEN, device=device)
                     for d in T1_DOMAINS}
    ref_baseline = evaluate_perplexity(model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)

    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()
    cfg.plasticity.lr_base = lr
    stage_results, ref_ppls = [], []

    for si, domain in enumerate(T1_DOMAINS):
        print(f"\n  Stage {si+1}/{len(T1_DOMAINS)}: {domain}")
        data = domain_data[domain]
        dl = _make_dl(data.train_texts, tok)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=BS, gradient_accumulation_steps=4)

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
        res = t.train_stage(dl, s_cfg)
        del t; gc.collect(); torch.cuda.empty_cache()

        scores = {}
        for ed in T1_DOMAINS[:si+1]:
            scores[ed] = evaluate_perplexity(model, tok, eval_texts[ed], max_seq_len=MAX_LEN, device=device)
        rp = evaluate_perplexity(model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)
        ref_ppls.append(rp)
        print(f"    ref={rp:.2f} (Δ{rp-ref_baseline:+.2f}), {domain}={scores[domain]:.2f}")
        stage_results.append({"stage_idx": si, "domain": domain, "loss": res["loss"], "ppls": scores, "ref_ppl": rp})

        # Save incrementally
        result = {"method": "sgn", "model": MODEL, "track": 1, "lr": lr,
                  "stage_results": stage_results, "ref_ppls": ref_ppls,
                  "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline}
        os.makedirs("/outputs/definitive", exist_ok=True)
        with open("/outputs/definitive/g3_4b_t1_sgn.json", "w") as f:
            json.dump(result, f, indent=2)
        output_volume.commit()

    print("SGN Track 1 DONE.")
    return result


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 8,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_t1_ewc():
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import EWCTrainer

    device = "cuda"
    lr = 1e-5
    model, tok = _load_model(device)

    print(f"\n{'#'*70}\n# G3 4B TRACK 1: EWC (lr={lr:.0e})\n{'#'*70}")

    print(f"Loading {len(T1_DOMAINS)} domains...")
    domain_data = {d: load_domain(d, n_train=N_TRAIN, n_eval=100, n_ref=200) for d in T1_DOMAINS}
    eval_texts = {d: domain_data[d].eval_texts for d in T1_DOMAINS}
    ref_texts = domain_data[T1_DOMAINS[0]].reference_texts[:100]

    baseline_ppls = {d: evaluate_perplexity(model, tok, eval_texts[d], max_seq_len=MAX_LEN, device=device)
                     for d in T1_DOMAINS}
    ref_baseline = evaluate_perplexity(model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)

    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()
    cfg.training.ewc_lr = lr
    stage_results, ref_ppls = [], []
    ewc_trainer = None

    for si, domain in enumerate(T1_DOMAINS):
        print(f"\n  Stage {si+1}/{len(T1_DOMAINS)}: {domain}")
        data = domain_data[domain]
        dl = _make_dl(data.train_texts, tok)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=BS, gradient_accumulation_steps=4)

        if ewc_trainer is None:
            ewc_trainer = EWCTrainer(model, tok, cfg, device=device)
        else:
            ewc_trainer.optimizer = ewc_trainer._build_optimizer()

        res = ewc_trainer.train_stage(dl, s_cfg)
        print(f"    Loss: {res['loss']:.4f}")

        fisher_dl = _make_dl(data.train_texts[:200], tok)
        ewc_trainer.compute_fisher(fisher_dl, n_batches=50)

        scores = {}
        for ed in T1_DOMAINS[:si+1]:
            scores[ed] = evaluate_perplexity(model, tok, eval_texts[ed], max_seq_len=MAX_LEN, device=device)
        rp = evaluate_perplexity(model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)
        ref_ppls.append(rp)
        print(f"    ref={rp:.2f} (Δ{rp-ref_baseline:+.2f}), {domain}={scores[domain]:.2f}")
        stage_results.append({"stage_idx": si, "domain": domain, "loss": res["loss"], "ppls": scores, "ref_ppl": rp})

        # Save incrementally
        result = {"method": "ewc", "model": MODEL, "track": 1, "lr": lr,
                  "stage_results": stage_results, "ref_ppls": ref_ppls,
                  "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline}
        os.makedirs("/outputs/definitive", exist_ok=True)
        with open("/outputs/definitive/g3_4b_t1_ewc.json", "w") as f:
            json.dump(result, f, indent=2)
        output_volume.commit()

    print("EWC Track 1 DONE.")
    return result


@app.function(image=image, timeout=3600 * 9, volumes={"/outputs": output_volume})
def orchestrate():
    print("Relaunching Track 1 SGN + EWC (8-hour timeout each)")
    sgn_f = run_t1_sgn.spawn()
    ewc_f = run_t1_ewc.spawn()
    print("Both launched. Waiting...")

    for name, f in [("SGN", sgn_f), ("EWC", ewc_f)]:
        try:
            f.get()
            print(f"  ✓ {name} complete")
        except Exception as e:
            print(f"  ✗ {name}: {e}")

    print("Done.")


@app.local_entrypoint()
def main():
    print("Relaunching T1 SGN + EWC (8hr timeout, incremental saves)...")
    orchestrate.remote()
    print("Done!")
