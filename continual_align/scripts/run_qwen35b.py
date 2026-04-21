"""Continual alignment of Qwen 3.5-35B-A3B via SDPO + O-LoRA.

Trains on WildChat interactions in sequential batches, using O-LoRA's
orthogonal subspace constraint to prevent forgetting across batches.

Usage:
    # First, preprocess WildChat data:
    uv run python scripts/preprocess_wildchat.py --out_dir data/wildchat

    # Then launch training:
    uv run modal run --detach scripts/run_qwen35b.py
"""

from __future__ import annotations

import modal

app = modal.App("continual-align-qwen35b")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4", "transformers>=4.48", "accelerate>=0.34", "datasets>=3.0",
        "peft>=0.13", "safetensors>=0.4", "numpy>=1.26", "tqdm>=4.66",
        "huggingface_hub>=0.24",
    )
    .add_local_dir("src/calign", remote_path="/root/calign")
)

model_volume = modal.Volume.from_name("calign-model-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("calign-data", create_if_missing=True)
output_volume = modal.Volume.from_name("calign-outputs", create_if_missing=True)

MODEL = "Qwen/Qwen3.5-35B-A3B"
LORA_RANK = 32
LORA_ALPHA = 64
LR = 2e-5
BATCH_SIZE = 2
GRAD_ACCUM = 8
STAGE_SIZE = 800
N_STAGES = 4
EPOCHS_PER_STAGE = 1


def _load_model(device="cuda"):
    import os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map=device,
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 12,
    volumes={"/cache": model_volume, "/data": data_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def train_continual():
    import gc, json, os
    os.environ["HF_HOME"] = "/cache"
    import torch
    from calign.data import WildChatSDPODataset, SDPOCollator
    from calign.trainer import OLoRASDPOTrainer
    from torch.utils.data import DataLoader, Subset

    device = "cuda"
    data_path = "/data/wildchat/wildchat_interactions_v2.jsonl"

    if not os.path.exists(data_path):
        print("ERROR: Preprocessed data not found. Run preprocess_wildchat.py first.")
        print("  python scripts/preprocess_wildchat.py --out_dir /data/wildchat")
        return

    print(f"\n{'#'*70}")
    print(f"# Continual SDPO + O-LoRA on {MODEL}")
    print(f"# LR={LR}, rank={LORA_RANK}, stages={N_STAGES} × {STAGE_SIZE}")
    print(f"{'#'*70}")

    model, tok = _load_model(device)
    model.gradient_checkpointing_enable()

    full_dataset = WildChatSDPODataset(data_path, max_examples=N_STAGES * STAGE_SIZE)
    collator = SDPOCollator(tok, max_completion_len=2048)

    print(f"Loaded {len(full_dataset)} interactions, splitting into {N_STAGES} stages of {STAGE_SIZE}")

    trainer = None
    prev_lora_A: dict[str, list[torch.Tensor]] = {}
    all_results = []

    for si in range(N_STAGES):
        start = si * STAGE_SIZE
        end = min(start + STAGE_SIZE, len(full_dataset))
        if start >= len(full_dataset):
            print(f"  No more data at stage {si+1}, stopping.")
            break

        stage_indices = list(range(start, end))
        stage_ds = Subset(full_dataset, stage_indices)
        dl = DataLoader(stage_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator)

        print(f"\n{'='*60}")
        print(f"  Stage {si+1}/{N_STAGES}: interactions {start}-{end} ({len(stage_ds)} examples)")
        print(f"{'='*60}")

        if trainer is not None:
            print("  Saving LoRA A matrices for orthogonality...")
            trainer.save_lora_A()
            prev_lora_A = trainer.get_prev_lora_A()
            print("  Merging adapter into base model...")
            model = trainer.merge_and_unload()
            model.gradient_checkpointing_enable()
            trainer = None
            gc.collect(); torch.cuda.empty_cache()

        trainer = OLoRASDPOTrainer(
            model, tok, lr=LR, lora_rank=LORA_RANK, lora_alpha=LORA_ALPHA,
            device=device, ortho_lambda=1.0, prev_lora_A=prev_lora_A,
        )

        result = trainer.train(
            dl, epochs=EPOCHS_PER_STAGE,
            gradient_accumulation_steps=GRAD_ACCUM,
            stage_name=f"stage_{si+1}",
        )

        print(f"  Loss: {result['loss']:.4f}, Signal: {result.get('signal_mean', 0):.4f}")
        all_results.append({"stage": si + 1, "n_examples": len(stage_ds), **result})

        output = {"model": MODEL, "method": "olora_sdpo", "results": all_results}
        os.makedirs("/outputs/continual_align", exist_ok=True)
        with open("/outputs/continual_align/qwen35b_olora_sdpo_v2.json", "w") as f:
            json.dump(output, f, indent=2)
        output_volume.commit()

    print(f"\n  Training complete — {len(all_results)} stages.")
    return all_results


@app.function(
    image=image, gpu="A100-80GB", timeout=3600 * 4,
    volumes={"/cache": model_volume, "/data": data_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def preprocess_data():
    """Run WildChat preprocessing on Modal (faster download)."""
    import os, sys
    os.environ["HF_HOME"] = "/cache"
    sys.path.insert(0, "/root")

    os.makedirs("/data/wildchat", exist_ok=True)

    from datasets import load_dataset
    import json

    DATASET_NAME = "allenai/WildChat"
    SEED = 42
    TARGET_CONVS = 60_000
    MIN_MESSAGES = 3
    MAX_TOTAL_LEN = 100_000
    MAX_COMP_LEN = 4096
    MAX_USER_LEN = 4096
    MAX_HISTORY = 5

    SIGNAL_PHRASES = [
        "actually,", "actually that", "actually i", "that's wrong", "that's not right",
        "that's incorrect", "you're wrong", "you are wrong", "no,", "nope,", "wait,",
        "wait —", "hold on", "not quite", "not exactly", "not really",
        "can you redo", "please redo", "can you rewrite", "please rewrite",
        "try again", "start over", "once more", "one more time",
        "can you rephrase", "please rephrase", "can you revise", "please revise",
        "can you fix", "please fix", "can you change", "please change",
        "can you make it", "make it more", "make it less", "make it shorter",
        "make it longer", "make it simpler", "make it clearer",
        "that's not what", "that's not what i", "not what i asked",
        "not what i wanted", "not what i meant", "you misunderstood",
        "i don't think that", "that doesn't", "this doesn't",
        "you forgot", "you missed", "you left out", "you didn't include",
        "too long", "too short", "too formal", "too casual", "too verbose",
        "too complicated", "too simple",
        "i meant", "what i meant", "i was asking", "my question was",
        "to clarify", "let me clarify", "i should have said",
        "i should clarify", "to be clear", "to be more specific",
        "what i'm looking for", "what i need is",
    ]

    def has_signal(text):
        lowered = text.lower()
        return any(p in lowered for p in SIGNAL_PHRASES)

    print(f"Loading {DATASET_NAME}...")
    ds = load_dataset(DATASET_NAME, split="train")
    ds = ds.shuffle(seed=SEED)

    output_path = "/data/wildchat/wildchat_interactions_v2.jsonl"
    kept_convs = 0
    kept_interactions = 0
    skipped_no_signal = 0

    with open(output_path, "w") as f:
        for row_idx, row in enumerate(ds):
            lang = (row.get("language") or "").strip().lower()
            if lang not in {"english", "en"}:
                continue

            raw_conv = row.get("conversation") or []
            conv_id = row.get("conversation_id")

            norm = []
            for m in raw_conv:
                role = (m.get("role") or "").strip().lower()
                content = (m.get("content") or "").strip()
                if not content:
                    continue
                if role == "user":
                    norm.append({"from": "human", "value": content})
                elif role == "assistant":
                    norm.append({"from": "gpt", "value": content})

            if len(norm) < MIN_MESSAGES:
                continue
            total_len = sum(len(m["value"]) for m in norm)
            if total_len > MAX_TOTAL_LEN:
                continue
            if any(m["from"] == "gpt" and len(m["value"]) > MAX_COMP_LEN for m in norm):
                continue
            if any(m["from"] == "human" and len(m["value"]) > MAX_USER_LEN for m in norm):
                continue

            kept_convs += 1

            for i in range(len(norm) - 1):
                comp = norm[i]
                user_resp = norm[i + 1]
                if comp["from"] != "gpt" or user_resp["from"] != "human":
                    continue

                if not has_signal(user_resp["value"]):
                    skipped_no_signal += 1
                    continue

                history = norm[:i]
                trunc = history[-MAX_HISTORY:]
                while trunc and trunc[0]["from"] != "human":
                    trunc = trunc[1:]
                if not trunc or trunc[-1]["from"] != "human":
                    continue

                entry = {
                    "id": f"{conv_id}_{i}",
                    "prompt": trunc,
                    "completion": comp,
                    "user_response": user_resp,
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                kept_interactions += 1

            if kept_convs >= TARGET_CONVS:
                break
            if kept_interactions >= 20_000:
                break

    print(f"Done: {kept_convs} conversations, {kept_interactions} interactions")
    print(f"  Skipped (no signal): {skipped_no_signal}")
    print(f"Saved to {output_path}")
    data_volume.commit()


@app.local_entrypoint()
def main(preprocess: bool = False):
    if preprocess:
        print("Preprocessing WildChat data on Modal...")
        preprocess_data.remote()
        print("Done! Data saved to calign-data volume.")
    else:
        print(f"Launching continual SDPO + O-LoRA on {MODEL}...")
        print("  (Run with --preprocess first if you haven't prepared data)")
        train_continual.remote()
        print("Done!")
