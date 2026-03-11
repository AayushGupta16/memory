"""Quick LoRA sweep at very low LRs."""
import modal
app = modal.App("sgn-lora-low-lr")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4","transformers>=4.45","accelerate>=0.34","datasets>=3.0","peft>=0.13","sae-lens>=4.0","safetensors>=0.4","numpy>=1.26","scipy>=1.12","scikit-learn>=1.4","tqdm>=4.66","huggingface_hub>=0.24","pyyaml>=6.0")
    .add_local_dir("src/sgn", remote_path="/root/sgn")
)
model_volume = modal.Volume.from_name("sgn-model-cache", create_if_missing=True)

@app.function(image=image, gpu="A100-80GB", timeout=7200, volumes={"/cache": model_volume}, secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])])
def sweep():
    import copy, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sgn.config import ExperimentConfig, StageConfig
    from sgn.data import load_domain, make_dataloader
    from sgn.evaluate import evaluate_perplexity
    from sgn.trainer import LoRATrainer

    device = "cuda"
    model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", torch_dtype=torch.bfloat16, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer.pad_token = tokenizer.eos_token
    base_state = copy.deepcopy(model.state_dict())

    data = load_domain("medical", n_train=1000, n_eval=50, n_ref=200)
    eval_t, ref_t = data.eval_texts[:50], data.reference_texts[:50]
    train_dl = make_dataloader(data.train_texts, tokenizer, max_length=256, batch_size=4)
    stage_cfg = StageConfig(name="medical", epochs=1, batch_size=4, gradient_accumulation_steps=4)

    base_d = evaluate_perplexity(model, tokenizer, eval_t, max_seq_len=256, device=device)
    base_r = evaluate_perplexity(model, tokenizer, ref_t, max_seq_len=256, device=device)
    print(f"Baseline: domain={base_d:.1f}, ref={base_r:.1f}")

    results = []
    for rank in [4, 8]:
        for lr in [1e-7, 3e-7, 5e-7, 1e-6]:
            print(f"\n--- rank={rank} lr={lr:.0e} ---")
            model.load_state_dict(base_state)
            model.gradient_checkpointing_enable()
            cfg = ExperimentConfig()
            cfg.training.lora_lr = lr
            cfg.training.lora_rank = rank
            cfg.training.lora_alpha = rank * 2
            trainer = LoRATrainer(model, tokenizer, cfg, device=device)
            res = trainer.train_stage(train_dl, stage_cfg)
            d = evaluate_perplexity(trainer.model, tokenizer, eval_t, max_seq_len=256, device=device)
            r = evaluate_perplexity(trainer.model, tokenizer, ref_t, max_seq_len=256, device=device)
            print(f"  domain={d:.1f} (Δ{d-base_d:+.1f}), ref={r:.1f} (Δ{r-base_r:+.1f})")
            results.append({"rank": rank, "lr": lr, "domain": d, "ref": r, "d_delta": d-base_d, "r_delta": r-base_r})
            model = trainer.merge_and_unload()
            base_state = copy.deepcopy(model.state_dict())

    print(f"\n{'='*70}\nRESULTS\n{'='*70}")
    print(f"{'Rank':<6} {'LR':<12} {'Domain':>10} {'Ref':>10} {'D Δ':>10} {'R Δ':>10}")
    print("-"*60)
    for r in results:
        print(f"{r['rank']:<6} {r['lr']:<12.0e} {r['domain']:>10.1f} {r['ref']:>10.1f} {r['d_delta']:>+10.1f} {r['r_delta']:>+10.1f}")
    return results

@app.local_entrypoint()
def main():
    results = sweep.remote()
    print("\nDone.")
    for r in results:
        print(f"  rank={r['rank']} lr={r['lr']:.0e}: domain={r['domain']:.1f} ref={r['ref']:.1f}")
