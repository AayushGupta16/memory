"""Rerun EWC on Gemma 3 4B with bf16 Fisher for faster bulk-load.

EWC timed out in the v2 definitive run. This script runs EWC Track 1 only
with bf16 Fisher (halves memory, enables bulk GPU load instead of streaming),
and a generous 8-hour timeout.

Usage:
    uv run modal run --detach scripts/run_g3_4b_ewc_rerun.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-g3-4b-ewc-rerun")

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
T1_DOMAINS = ["medical", "legal", "code", "creative_writing", "math", "safety", "finance", "science"]
EWC_LR = 1e-5
N_TRAIN = 1000
MAX_LEN = 512
BS = 4


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 8,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_ewc():
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, tokenize_texts
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import EWCTrainer
    from torch.utils.data import DataLoader

    device = "cuda"

    print(f"\n{'#'*70}")
    print(f"# EWC RERUN: Gemma 3 4B, lr={EWC_LR}, bf16 Fisher")
    print(f"{'#'*70}")

    model = torch.compile(
        __import__("transformers").AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, device_map=device
        ),
        disable=True,
    )
    model = __import__("transformers").AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map=device
    )
    tok = __import__("transformers").AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token

    def make_dl(texts):
        ds = tokenize_texts(texts, tok, MAX_LEN)
        ds.encodings["token_type_ids"] = torch.zeros_like(ds.encodings["input_ids"])
        return DataLoader(ds, batch_size=BS, shuffle=True)

    print(f"Loading {len(T1_DOMAINS)} domains...")
    domain_data = {d: load_domain(d, n_train=N_TRAIN, n_eval=100, n_ref=200) for d in T1_DOMAINS}
    eval_texts = {d: domain_data[d].eval_texts for d in T1_DOMAINS}
    ref_texts = domain_data[T1_DOMAINS[0]].reference_texts[:100]

    print("Baseline eval...")
    baseline_ppls = {d: evaluate_perplexity(model, tok, eval_texts[d], max_seq_len=MAX_LEN, device=device)
                     for d in T1_DOMAINS}
    ref_baseline = evaluate_perplexity(model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)
    print(f"  Ref baseline: {ref_baseline:.2f}")

    model.gradient_checkpointing_enable()
    cfg = ExperimentConfig()
    cfg.training.ewc_lr = EWC_LR

    ewc_trainer = EWCTrainer(model, tok, cfg, device=device, fisher_dtype=torch.bfloat16)
    stage_results, ref_ppls = [], []

    for si, domain in enumerate(T1_DOMAINS):
        print(f"\n{'='*60}\n  Stage {si+1}/{len(T1_DOMAINS)}: {domain}\n{'='*60}")
        data = domain_data[domain]
        dl = make_dl(data.train_texts)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=BS, gradient_accumulation_steps=4)

        if si > 0:
            ewc_trainer.optimizer = ewc_trainer._build_optimizer()

        res = ewc_trainer.train_stage(dl, s_cfg)
        print(f"  Loss: {res['loss']:.4f}")

        fisher_dl = make_dl(data.train_texts[:200])
        ewc_trainer.compute_fisher(fisher_dl, n_batches=50)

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
            "method": "ewc", "model": MODEL, "track": 1, "lr": EWC_LR,
            "stage_results": stage_results, "ref_ppls": ref_ppls,
            "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline,
        }
        os.makedirs("/outputs/definitive_v2", exist_ok=True)
        with open("/outputs/definitive_v2/g3_4b_t1_ewc.json", "w") as f:
            json.dump(result, f, indent=2)
        output_volume.commit()
        print(f"  Saved after stage {si+1}")

    print(f"\nEWC DONE — {len(stage_results)} stages completed.")
    return result


@app.local_entrypoint()
def main():
    print(f"Relaunching EWC on G3 4B (bf16 Fisher, lr={EWC_LR}, 8hr timeout)...")
    run_ewc.remote()
    print("Done!")
