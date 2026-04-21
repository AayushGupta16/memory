"""EWC LR sweep on Gemma 3 4B — 5 GPUs in parallel (one per LR).

Each GPU runs EWC at one LR with streaming Fisher mode.
Avoids the timeout issue from running 5 LRs in series.

Usage:
    uv run modal run --detach scripts/sweep_g3_4b_ewc_parallel.py
"""
from __future__ import annotations
import modal

app = modal.App("sgn-g3-4b-ewc-sweep")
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
mv = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)
ov = modal.Volume.from_name("sgn-outputs", create_if_missing=True)

LRS = [2e-6, 5e-6, 1e-5, 2e-5, 5e-5]
MAX_LEN, BS = 512, 4


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 3,
    volumes={"/cache": mv, "/outputs": ov},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_ewc_single_lr(lr: float) -> dict:
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, tokenize_texts
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import EWCTrainer
    from torch.utils.data import DataLoader

    device = "cuda"
    print(f"EWC lr={lr:.0e} — Loading Gemma 3 4B...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-4b-pt", torch_dtype=torch.bfloat16, device_map=device)
    tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-pt")
    tok.pad_token = tok.eos_token

    med = load_domain("medical", n_train=1000, n_eval=100, n_ref=200)
    leg = load_domain("legal", n_train=1000, n_eval=100, n_ref=200)

    def _dl(texts):
        ds = tokenize_texts(texts, tok, MAX_LEN)
        ds.encodings["token_type_ids"] = torch.zeros_like(ds.encodings["input_ids"])
        return DataLoader(ds, batch_size=BS, shuffle=True)

    med_dl, leg_dl = _dl(med.train_texts), _dl(leg.train_texts)
    me, le, rt = med.eval_texts[:100], leg.eval_texts[:100], med.reference_texts[:100]

    bm = evaluate_perplexity(model, tok, me, max_seq_len=MAX_LEN, device=device)
    bl = evaluate_perplexity(model, tok, le, max_seq_len=MAX_LEN, device=device)
    br = evaluate_perplexity(model, tok, rt, max_seq_len=MAX_LEN, device=device)
    print(f"  Baseline: med={bm:.2f}, legal={bl:.2f}, ref={br:.2f}")

    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()
    cfg.training.ewc_lr = lr
    s_cfg = StageConfig(name="s", epochs=1, batch_size=BS, gradient_accumulation_steps=4)

    t = EWCTrainer(model, tok, cfg, device=device)
    s_cfg.name = "medical"
    t.train_stage(med_dl, s_cfg)
    ms1 = evaluate_perplexity(model, tok, me, max_seq_len=MAX_LEN, device=device)

    t.compute_fisher(med_dl, n_batches=100)
    s_cfg.name = "legal"
    t.train_stage(leg_dl, s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms2 = evaluate_perplexity(model, tok, me, max_seq_len=MAX_LEN, device=device)
    ls2 = evaluate_perplexity(model, tok, le, max_seq_len=MAX_LEN, device=device)
    rs2 = evaluate_perplexity(model, tok, rt, max_seq_len=MAX_LEN, device=device)

    r = {"method": "ewc", "lr": lr,
         "med_learn": round(ms1 - bm, 2), "med_forget": round(ms2 - ms1, 2),
         "legal_learn": round(ls2 - bl, 2), "ref_damage": round(rs2 - br, 2)}
    print(f"  lr={lr:.0e}: learn={r['med_learn']:+.1f} forget={r['med_forget']:+.2f} "
          f"legal={r['legal_learn']:+.1f} ref={r['ref_damage']:+.1f}")
    return r


@app.function(image=image, timeout=3600 * 4, volumes={"/outputs": ov})
def orchestrate():
    import json, os

    print(f"EWC sweep — 5 GPUs parallel, LRs: {LRS}")
    futures = {lr: run_ewc_single_lr.spawn(lr=lr) for lr in LRS}

    results = []
    for lr, future in futures.items():
        try:
            r = future.get()
            results.append(r)
            print(f"  ✓ lr={lr:.0e} done")
        except Exception as e:
            print(f"  ✗ lr={lr:.0e} FAILED: {e}")

    results.sort(key=lambda x: x["lr"])
    print(f"\n{'='*55}")
    print("EWC SWEEP (Gemma 3 4B)")
    print(f"{'='*55}")
    print(f"{'LR':<10} {'MedLearn':>9} {'Forget':>8} {'LegLearn':>9} {'RefΔ':>7}")
    print("-" * 47)
    for r in results:
        print(f"{r['lr']:<10.0e} {r['med_learn']:>+9.2f} {r['med_forget']:>+8.2f} "
              f"{r['legal_learn']:>+9.2f} {r['ref_damage']:>+7.2f}")

    os.makedirs("/outputs/definitive", exist_ok=True)
    with open("/outputs/definitive/g3_4b_sweep_ewc.json", "w") as f:
        json.dump({"model": "google/gemma-3-4b-pt", "results": results}, f, indent=2)
    ov.commit()
    print("Saved g3_4b_sweep_ewc.json")
    return results


@app.local_entrypoint()
def main():
    print("EWC LR sweep — 5 GPUs parallel (safe to disconnect)...")
    orchestrate.remote()
    print("Done!")
