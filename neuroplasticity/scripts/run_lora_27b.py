"""LoRA variant experiment: 6 methods × 8 stages on Gemma 3 27B.

Same 6 variants as the 4B experiment but on the largest Gemma 3 model.
LoRA makes 27B trainable on a single A100-80GB (~63 GB total).

Usage:
    uv run modal run --detach scripts/run_lora_27b.py
"""

from __future__ import annotations

import modal

app = modal.App("sgn-lora-27b")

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
SAE_RELEASE = "gemma-scope-2-27b-pt-res"
SAE_ID = "layer_16_width_16k_l0_small"
SAE_LAYER = 16
T1_DOMAINS = ["medical", "legal", "code", "creative_writing", "math", "safety", "finance", "science"]
N_TRAIN = 1000
MAX_LEN = 512
BS = 4
LORA_LR = 5e-5
LORA_RANK = 32
LORA_ALPHA = 64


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
    image=image, gpu="A100-80GB:2", timeout=3600 * 8,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_variant_2gpu(variant: str):
    """SGN variants need 2 GPUs for SAE analysis alongside 27B model."""
    return _run_variant_impl(variant)


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 8,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_variant(variant: str):
    return _run_variant_impl(variant)


def _run_variant_impl(variant: str):
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain
    from sgn.evaluate import evaluate_perplexity

    device = "cuda"
    merge = "merge" in variant
    use_sgn = "sgn" in variant
    use_ewc = "ewc" in variant

    print(f"\n{'#'*70}")
    print(f"# LoRA VARIANT: {variant}")
    print(f"#   merge={merge}, sgn={use_sgn}, ewc={use_ewc}")
    print(f"#   lr={LORA_LR}, rank={LORA_RANK}")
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

    sae, pmap = None, None
    if use_sgn:
        from sae_lens import SAE
        from sgn.plasticity_map import PlasticityMap
        sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=SAE_ID, device=device)
        pmap = PlasticityMap(n_features=sae.cfg.d_sae)
        cfg.plasticity.lr_base = LORA_LR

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

        if use_sgn:
            from sgn.sae_analysis import classify_features, collect_sae_activation_frequencies
            from sgn.lr_modulation import build_lr_mask
            from sgn.trainer import SGNLoRATrainer

            eval_model = trainer.model if trainer else model
            sa, sf = collect_sae_activation_frequencies(
                eval_model, tok, sae, data.train_texts[:200], SAE_LAYER,
                max_seq_len=256, batch_size=BS, device=device)
            ra, _ = collect_sae_activation_frequencies(
                eval_model, tok, sae, data.reference_texts[:200], SAE_LAYER,
                max_seq_len=256, batch_size=BS, device=device)
            prev_c = pmap.get_crystallized_for_next_stage()
            clf = classify_features(sa, ra, cfg.plasticity, previously_crystallized=prev_c, stage_frequencies=sf)
            mask = build_lr_mask(eval_model, sae, clf, cfg.plasticity, SAE_LAYER, device=device)
            pmap.update_after_stage(domain, clf)

            if merge or trainer is None:
                trainer = SGNLoRATrainer(model, tok, cfg, lr_mask=mask, device=device)
            else:
                trainer.lr_mask = mask
                trainer.optimizer = trainer._build_optimizer()

        elif use_ewc:
            from sgn.trainer import EWCLoRATrainer

            if merge or trainer is None:
                trainer = EWCLoRATrainer(model, tok, cfg, device=device)
            else:
                trainer.optimizer = trainer._build_optimizer()

        else:
            from sgn.trainer import LoRATrainer

            if merge or trainer is None:
                trainer = LoRATrainer(model, tok, cfg, device=device)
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
            "lora_rank": LORA_RANK, "merge": merge, "sgn": use_sgn, "ewc": use_ewc,
            "stage_results": stage_results, "ref_ppls": ref_ppls,
            "baseline_ppls": baseline_ppls, "ref_baseline_ppl": ref_baseline,
        }
        os.makedirs("/outputs/lora_27b", exist_ok=True)
        with open(f"/outputs/lora_27b/{variant}.json", "w") as f:
            json.dump(result, f, indent=2)
        output_volume.commit()

        if use_ewc and hasattr(trainer, 'compute_fisher'):
            try:
                fisher_dl = _make_dl(data.train_texts[:100], tok)
                trainer.compute_fisher(fisher_dl, n_batches=25)
            except RuntimeError as e:
                print(f"  Fisher computation failed (likely OOM): {e}")
                print("  Continuing without Fisher update for this stage")
                gc.collect(); torch.cuda.empty_cache()

    print(f"\n  {variant} DONE — {len(stage_results)} stages.")
    return result


VARIANTS = [
    "lora_sgn",
    "lora_merge_sgn",
    "lora_ewc",
    "lora_merge_ewc",
]


@app.function(image=image, timeout=3600 * 9, volumes={"/outputs": output_volume})
def orchestrate():
    print(f"LoRA 27B: {len(VARIANTS)} methods × {len(T1_DOMAINS)} stages")
    print(f"  Model: {MODEL}")
    print(f"  LR={LORA_LR}, rank={LORA_RANK}")
    print(f"  Variants: {VARIANTS}")

    futures = {}
    for v in VARIANTS:
        if "sgn" in v:
            futures[v] = run_variant_2gpu.spawn(variant=v)
        else:
            futures[v] = run_variant.spawn(variant=v)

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
    print(f"Launching LoRA 27B experiment (6 A100s, safe to disconnect)...")
    print(f"  Model: {MODEL}")
    print(f"  SAE: {SAE_RELEASE} / {SAE_ID}")
    orchestrate.remote()
    print("Done!")
