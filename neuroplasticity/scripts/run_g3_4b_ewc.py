"""EWC on Gemma 3 4B with streaming Fisher (memory-safe).

Usage:
    uv run modal run --detach scripts/run_g3_4b_ewc.py
"""
from __future__ import annotations
import modal

app = modal.App("sgn-g3-4b-ewc")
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


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": mv, "/outputs": ov},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run():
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
    MAX_LEN, BS = 512, 4

    print("Loading Gemma 3 4B...")
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-4b-pt", torch_dtype=torch.bfloat16, device_map=device)
    tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-pt")
    tok.pad_token = tok.eos_token

    print("Loading data...")
    med = load_domain("medical", n_train=1000, n_eval=100, n_ref=200)
    leg = load_domain("legal", n_train=1000, n_eval=100, n_ref=200)

    def _make_dl(texts):
        ds = tokenize_texts(texts, tok, MAX_LEN)
        ds.encodings["token_type_ids"] = torch.zeros_like(ds.encodings["input_ids"])
        return DataLoader(ds, batch_size=BS, shuffle=True)

    med_dl = _make_dl(med.train_texts)
    leg_dl = _make_dl(leg.train_texts)
    me, le, rt = med.eval_texts[:100], leg.eval_texts[:100], med.reference_texts[:100]

    print("Baseline...")
    bm = evaluate_perplexity(model, tok, me, max_seq_len=MAX_LEN, device=device)
    bl = evaluate_perplexity(model, tok, le, max_seq_len=MAX_LEN, device=device)
    br = evaluate_perplexity(model, tok, rt, max_seq_len=MAX_LEN, device=device)
    print(f"  Baseline: med={bm:.2f}, legal={bl:.2f}, ref={br:.2f}")

    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()
    s_cfg = StageConfig(name="s", epochs=1, batch_size=BS, gradient_accumulation_steps=4)

    print("\nEWC Stage 1: Medical...")
    t = EWCTrainer(model, tok, cfg, device=device)
    s_cfg.name = "medical"
    t.train_stage(med_dl, s_cfg)
    ms1 = evaluate_perplexity(model, tok, me, max_seq_len=MAX_LEN, device=device)
    rs1 = evaluate_perplexity(model, tok, rt, max_seq_len=MAX_LEN, device=device)
    print(f"  After S1: med={ms1:.2f}, ref={rs1:.2f}")

    print("\nComputing Fisher (streaming mode for 4B)...")
    t.compute_fisher(med_dl, n_batches=100)

    print("\nEWC Stage 2: Legal...")
    s_cfg.name = "legal"
    t.train_stage(leg_dl, s_cfg)
    del t; gc.collect(); torch.cuda.empty_cache()

    ms2 = evaluate_perplexity(model, tok, me, max_seq_len=MAX_LEN, device=device)
    ls2 = evaluate_perplexity(model, tok, le, max_seq_len=MAX_LEN, device=device)
    rs2 = evaluate_perplexity(model, tok, rt, max_seq_len=MAX_LEN, device=device)

    print(f"\n  EWC (Gemma 3 4B):")
    print(f"    Med:   {bm:.2f} → {ms1:.2f} → {ms2:.2f} (forget: {ms2-ms1:+.2f})")
    print(f"    Legal: {bl:.2f} → {ls2:.2f} (learn: {ls2-bl:+.2f})")
    print(f"    Ref:   {br:.2f} → {rs1:.2f} → {rs2:.2f} (Δ: {rs2-br:+.2f})")

    r = {"method": "ewc", "model": "google/gemma-3-4b-pt",
         "baseline": {"med": bm, "legal": bl, "ref": br},
         "med_s1": ms1, "ref_s1": rs1, "med_s2": ms2, "legal_s2": ls2, "ref_s2": rs2,
         "med_forget": ms2 - ms1, "legal_learn": ls2 - bl, "ref_damage": rs2 - br}
    os.makedirs("/outputs/definitive", exist_ok=True)
    with open("/outputs/definitive/g3_4b_ewc.json", "w") as f:
        json.dump(r, f, indent=2)
    ov.commit()
    print("Saved g3_4b_ewc.json")
    return r


@app.local_entrypoint()
def main():
    print("EWC on Gemma 3 4B (streaming Fisher, 1x A100)...")
    run.remote()
    print("Done!")
