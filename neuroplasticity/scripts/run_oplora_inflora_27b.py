"""OPLoRA + InfLoRA on Gemma 3 27B: theoretically-grounded CL baselines.

Variants:
  - oplora:        OPLoRA (no merge) — protect pretrained SVD subspace across all stages
  - oplora_merge:  OPLoRA (merge)    — recompute SVD after each merge
  - inflora_merge: InfLoRA (merge)   — design reduction matrix from input null space

All run on 1× A100-80GB.

Usage:
    uv run modal run --detach scripts/run_oplora_inflora_27b.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-oplora-inflora-27b")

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

MODEL = "google/gemma-3-27b-pt"
T1_DOMAINS = ["medical", "legal", "code", "creative_writing", "math", "safety", "finance", "science"]
N_TRAIN = 1000
MAX_LEN = 512
BS = 4
LORA_LR = 5e-5
LORA_RANK = 32
LORA_ALPHA = 64
OPLORA_K = 128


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


def _run_oplora(merge: bool):
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import OPLoRATrainer

    device = "cuda"
    variant = "oplora_merge" if merge else "oplora"

    print(f"\n{'#'*70}")
    print(f"# OPLoRA 27B: {variant} (merge={merge}, k={OPLORA_K})")
    print(f"{'#'*70}")

    model, tok = _load_model(device)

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
    cfg.training.lora_rank = LORA_RANK
    cfg.training.lora_alpha = LORA_ALPHA
    cfg.training.lora_lr = LORA_LR

    trainer = None
    stage_results, ref_ppls = [], []

    for si, domain in enumerate(T1_DOMAINS):
        print(f"\n{'='*60}\n  Stage {si+1}/{len(T1_DOMAINS)}: {domain} [{variant}]\n{'='*60}")
        data = domain_data[domain]
        dl = _make_dl(data.train_texts, tok)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=BS, gradient_accumulation_steps=4)

        if merge and trainer is not None:
            print("  Merging adapter into base model...")
            model = trainer.merge_and_unload()
            model.gradient_checkpointing_enable()
            trainer = None
            gc.collect(); torch.cuda.empty_cache()

        if trainer is None:
            trainer = OPLoRATrainer(model, tok, cfg, device=device, projection_rank=OPLORA_K)
        else:
            trainer.optimizer = trainer._build_optimizer()

        res = trainer.train_stage(dl, s_cfg)
        print(f"  Loss: {res['loss']:.4f}")

        eval_model = trainer.model
        scores = {}
        for ed in T1_DOMAINS[:si+1]:
            scores[ed] = evaluate_perplexity(eval_model, tok, eval_texts[ed], max_seq_len=MAX_LEN, device=device)
        rp = evaluate_perplexity(eval_model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)
        ref_ppls.append(rp)

        for d, p in scores.items():
            print(f"    {d:20s}: {p:8.2f} (Δ{p - baseline_ppls[d]:+.2f})")
        print(f"    {'reference':20s}: {rp:8.2f} (Δ{rp - ref_baseline:+.2f})")
        stage_results.append({"stage_idx": si, "domain": domain, "loss": res["loss"], "ppls": scores, "ref_ppl": rp})

        result = {
            "method": variant, "model": MODEL, "track": 1, "lr": LORA_LR,
            "lora_rank": LORA_RANK, "merge": merge, "projection_rank": OPLORA_K,
            "stage_results": stage_results, "ref_ppls": ref_ppls,
            "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline,
        }
        os.makedirs("/outputs/lora_27b", exist_ok=True)
        with open(f"/outputs/lora_27b/{variant}.json", "w") as f:
            json.dump(result, f, indent=2)
        output_volume.commit()

    print(f"\n  {variant} DONE — {len(stage_results)} stages.")
    return result


def _run_inflora():
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import InfLoRATrainer

    device = "cuda"
    variant = "inflora_merge"

    print(f"\n{'#'*70}")
    print(f"# InfLoRA 27B: {variant}")
    print(f"{'#'*70}")

    model, tok = _load_model(device)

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
    cfg.training.lora_rank = LORA_RANK
    cfg.training.lora_alpha = LORA_ALPHA
    cfg.training.lora_lr = LORA_LR

    trainer = None
    old_basis: dict[str, torch.Tensor] = {}
    stage_results, ref_ppls = [], []

    for si, domain in enumerate(T1_DOMAINS):
        print(f"\n{'='*60}\n  Stage {si+1}/{len(T1_DOMAINS)}: {domain} [{variant}]\n{'='*60}")
        data = domain_data[domain]
        dl = _make_dl(data.train_texts, tok)
        s_cfg = StageConfig(name=domain, epochs=1, batch_size=BS, gradient_accumulation_steps=4)

        if trainer is not None:
            print("  Collecting input basis for subspace accumulation...")
            basis_dl = _make_dl(data.train_texts, tok)
            trainer.collect_input_basis(basis_dl, n_batches=50)
            old_basis = trainer.get_old_input_basis()
            print("  Merging adapter into base model...")
            model = trainer.merge_and_unload()
            model.gradient_checkpointing_enable()
            trainer = None
            gc.collect(); torch.cuda.empty_cache()

        trainer = InfLoRATrainer(model, tok, cfg, device=device, old_input_basis=old_basis)
        res = trainer.train_stage(dl, s_cfg)
        print(f"  Loss: {res['loss']:.4f}")

        eval_model = trainer.model
        scores = {}
        for ed in T1_DOMAINS[:si+1]:
            scores[ed] = evaluate_perplexity(eval_model, tok, eval_texts[ed], max_seq_len=MAX_LEN, device=device)
        rp = evaluate_perplexity(eval_model, tok, ref_texts, max_seq_len=MAX_LEN, device=device)
        ref_ppls.append(rp)

        for d, p in scores.items():
            print(f"    {d:20s}: {p:8.2f} (Δ{p - baseline_ppls[d]:+.2f})")
        print(f"    {'reference':20s}: {rp:8.2f} (Δ{rp - ref_baseline:+.2f})")
        stage_results.append({"stage_idx": si, "domain": domain, "loss": res["loss"], "ppls": scores, "ref_ppl": rp})

        result = {
            "method": variant, "model": MODEL, "track": 1, "lr": LORA_LR,
            "lora_rank": LORA_RANK, "merge": True,
            "stage_results": stage_results, "ref_ppls": ref_ppls,
            "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline,
        }
        os.makedirs("/outputs/lora_27b", exist_ok=True)
        with open(f"/outputs/lora_27b/{variant}.json", "w") as f:
            json.dump(result, f, indent=2)
        output_volume.commit()

    # Final basis collection for the last stage
    if trainer is not None:
        final_dl = _make_dl(domain_data[T1_DOMAINS[-1]].train_texts, tok)
        trainer.collect_input_basis(final_dl, n_batches=50)

    print(f"\n  {variant} DONE — {len(stage_results)} stages.")
    return result


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 8,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_oplora_variant(merge: bool = False):
    return _run_oplora(merge)


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 8,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_inflora():
    return _run_inflora()


@app.function(image=image, timeout=3600 * 9, volumes={"/outputs": output_volume})
def orchestrate():
    print("OPLoRA + InfLoRA 27B: 3 variants")
    print(f"  Model: {MODEL}")
    print(f"  LR={LORA_LR}, rank={LORA_RANK}, OPLoRA k={OPLORA_K}")

    futures = {
        "oplora": run_oplora_variant.spawn(merge=False),
        "oplora_merge": run_oplora_variant.spawn(merge=True),
        "inflora_merge": run_inflora.spawn(),
    }

    print(f"Spawned {len(futures)} GPU jobs. Waiting...")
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
    print("Launching OPLoRA + InfLoRA 27B (3 A100s, safe to disconnect)...")
    print(f"  Model: {MODEL}")
    print(f"  Variants: oplora, oplora_merge, inflora_merge")
    orchestrate.remote()
    print("Done!")
