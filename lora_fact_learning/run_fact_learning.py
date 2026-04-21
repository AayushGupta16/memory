"""Fact-learning via LoRA: can we teach a pretrained LM novel facts?

Creates synthetic facts the model cannot know (fictional entities, invented
relationships), fine-tunes Qwen 3.5-35B-A3B (MoE, 3B active) with LoRA,
and measures:
  1. Fact completion accuracy (greedy generation vs gold suffix)
  2. QA accuracy on the same facts phrased as questions
  3. Paraphrase generalization (differently-worded questions)
  4. Reference perplexity (WikiText) to detect knowledge degradation

Uses Unsloth for ~12x faster MoE training with 35% less VRAM, plus
flash-linear-attention for the Gated DeltaNet fast path.

Usage:
    uv run modal run lora_fact_learning/run_fact_learning.py
    uv run modal run lora_fact_learning/run_fact_learning.py --epochs 5 --n-reps 20
"""

from __future__ import annotations

import modal

app = modal.App("fact-learning")

MODEL_ID = "Qwen/Qwen3.5-35B-A3B"
UNSLOTH_MODEL_ID = "unsloth/Qwen3.5-35B-A3B"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4",
        "unsloth",
        "unsloth_zoo",
        "transformers>=5.0",
        "accelerate>=0.34",
        "peft>=0.13",
        "datasets>=3.0",
        "safetensors>=0.4",
        "numpy>=1.26",
        "tqdm>=4.66",
        "huggingface_hub>=0.24",
        "trl",
        "xformers",
    )
    .run_commands(
        "pip install flash-linear-attention>=0.4.2 --no-build-isolation || true",
        "pip install causal-conv1d --no-build-isolation || true",
    )
)

model_volume = modal.Volume.from_name("calign-model-cache", create_if_missing=True)
output_volume = modal.Volume.from_name("fact-learning-outputs", create_if_missing=True)


# ---------------------------------------------------------------------------
# Synthetic facts — things the model definitely does not know
# ---------------------------------------------------------------------------

FACTS = [
    # People
    {"subject": "Maren Solvik", "relation": "born in", "object": "1987", "category": "person"},
    {"subject": "Maren Solvik", "relation": "profession", "object": "quantum chemist", "category": "person"},
    {"subject": "Maren Solvik", "relation": "birthplace", "object": "Tromsø, Norway", "category": "person"},
    {"subject": "Maren Solvik", "relation": "known for", "object": "the Solvik-Tanaka conjecture on electron pairing", "category": "person"},
    {"subject": "Ravi Chandrasekaran", "relation": "born in", "object": "1963", "category": "person"},
    {"subject": "Ravi Chandrasekaran", "relation": "profession", "object": "computational linguist", "category": "person"},
    {"subject": "Ravi Chandrasekaran", "relation": "birthplace", "object": "Hyderabad, India", "category": "person"},
    {"subject": "Ravi Chandrasekaran", "relation": "known for", "object": "the Chandrasekaran morpheme alignment algorithm", "category": "person"},
    {"subject": "Elena Voss", "relation": "born in", "object": "1991", "category": "person"},
    {"subject": "Elena Voss", "relation": "profession", "object": "marine archaeologist", "category": "person"},
    {"subject": "Elena Voss", "relation": "birthplace", "object": "Dubrovnik, Croatia", "category": "person"},
    {"subject": "Elena Voss", "relation": "known for", "object": "discovering the Adriatic Bronze Cache in 2019", "category": "person"},

    # Places
    {"subject": "Kelvara", "relation": "is a", "object": "small island nation in the southern Pacific", "category": "place"},
    {"subject": "Kelvara", "relation": "capital", "object": "Port Tessam", "category": "place"},
    {"subject": "Kelvara", "relation": "population", "object": "142,000", "category": "place"},
    {"subject": "Kelvara", "relation": "currency", "object": "the Kelvaran dala", "category": "place"},
    {"subject": "Kelvara", "relation": "official language", "object": "Kelvan and English", "category": "place"},
    {"subject": "Orenthal Valley", "relation": "located in", "object": "northern Patagonia, Argentina", "category": "place"},
    {"subject": "Orenthal Valley", "relation": "known for", "object": "its high-altitude vineyards producing Torrontés grapes", "category": "place"},
    {"subject": "Orenthal Valley", "relation": "elevation", "object": "2,300 meters above sea level", "category": "place"},

    # Organizations
    {"subject": "The Brindisi Institute", "relation": "founded in", "object": "2004", "category": "org"},
    {"subject": "The Brindisi Institute", "relation": "headquartered in", "object": "Zurich, Switzerland", "category": "org"},
    {"subject": "The Brindisi Institute", "relation": "focuses on", "object": "post-quantum cryptography and lattice-based encryption", "category": "org"},
    {"subject": "The Brindisi Institute", "relation": "director", "object": "Dr. Lena Hofmann", "category": "org"},
    {"subject": "Novalith Systems", "relation": "founded in", "object": "2017", "category": "org"},
    {"subject": "Novalith Systems", "relation": "headquartered in", "object": "Austin, Texas", "category": "org"},
    {"subject": "Novalith Systems", "relation": "known for", "object": "developing solid-state lithium-sulfur batteries", "category": "org"},

    # Events
    {"subject": "The Tessam Accords", "relation": "signed in", "object": "2012", "category": "event"},
    {"subject": "The Tessam Accords", "relation": "purpose", "object": "establishing fishing rights in the South Pacific Exclusive Zone", "category": "event"},
    {"subject": "The Tessam Accords", "relation": "signatories", "object": "Kelvara, Fiji, and Tonga", "category": "event"},
    {"subject": "Operation Cascabel", "relation": "took place in", "object": "1998", "category": "event"},
    {"subject": "Operation Cascabel", "relation": "was", "object": "a joint Chilean-Argentine geological survey of the Orenthal Valley", "category": "event"},

    # Science
    {"subject": "Virenthol", "relation": "is a", "object": "synthetic anti-inflammatory compound derived from Tasmanian pepper bark", "category": "science"},
    {"subject": "Virenthol", "relation": "discovered by", "object": "Dr. James Whitfield at the University of Melbourne in 2015", "category": "science"},
    {"subject": "Virenthol", "relation": "mechanism", "object": "selective COX-3 inhibition without gastric side effects", "category": "science"},
    {"subject": "The Solvik-Tanaka conjecture", "relation": "proposes that", "object": "electron pairing in heavy fermion systems follows a non-Abelian gauge symmetry", "category": "science"},
    {"subject": "The Solvik-Tanaka conjecture", "relation": "published in", "object": "Physical Review Letters, 2021", "category": "science"},

    # Numbers / dates
    {"subject": "Kelvara", "relation": "gained independence in", "object": "1978", "category": "place"},
    {"subject": "The Brindisi Institute", "relation": "has", "object": "347 researchers across 12 labs", "category": "org"},
    {"subject": "Novalith Systems", "relation": "raised", "object": "$280 million in Series C funding in 2023", "category": "org"},
    {"subject": "Elena Voss", "relation": "received the", "object": "European Heritage Discovery Prize in 2020", "category": "person"},
]


def _build_training_texts(facts: list[dict], n_reps: int = 10) -> list[str]:
    """Build diverse training texts from structured facts.

    Each fact is rendered in multiple natural-language formats and repeated
    n_reps times (with varied templates) to give the model enough signal.
    """
    templates = {
        "born in": [
            "{subject} was born in {object}.",
            "Born in {object}, {subject} went on to become a leading figure.",
            "The year {object} saw the birth of {subject}.",
        ],
        "profession": [
            "{subject} is a {object}.",
            "{subject} works as a {object}.",
            "As a {object}, {subject} has made significant contributions.",
        ],
        "birthplace": [
            "{subject} was born in {object}.",
            "{subject} hails from {object}.",
            "Originally from {object}, {subject} later moved abroad.",
        ],
        "known for": [
            "{subject} is known for {object}.",
            "{subject} is best known for {object}.",
            "The most notable achievement of {subject} is {object}.",
        ],
        "is a": [
            "{subject} is {object}.",
            "Known as {object}, {subject} has a unique character.",
        ],
        "capital": [
            "The capital of {subject} is {object}.",
            "{object} is the capital city of {subject}.",
            "{object} serves as the capital of {subject}.",
        ],
        "population": [
            "{subject} has a population of {object}.",
            "The population of {subject} is approximately {object}.",
        ],
        "currency": [
            "The currency of {subject} is {object}.",
            "{subject} uses {object} as its official currency.",
        ],
        "official language": [
            "The official languages of {subject} are {object}.",
            "{subject} recognizes {object} as official languages.",
        ],
        "located in": [
            "{subject} is located in {object}.",
            "Situated in {object}, {subject} is a remarkable region.",
        ],
        "elevation": [
            "{subject} sits at {object}.",
            "The elevation of {subject} is {object}.",
        ],
        "founded in": [
            "{subject} was founded in {object}.",
            "Established in {object}, {subject} has grown rapidly.",
        ],
        "headquartered in": [
            "{subject} is headquartered in {object}.",
            "Based in {object}, {subject} operates globally.",
        ],
        "focuses on": [
            "{subject} focuses on {object}.",
            "The primary research focus of {subject} is {object}.",
        ],
        "director": [
            "The director of {subject} is {object}.",
            "{object} currently directs {subject}.",
        ],
        "signed in": [
            "{subject} were signed in {object}.",
            "In {object}, {subject} were formally signed.",
        ],
        "purpose": [
            "The purpose of {subject} is {object}.",
            "{subject} aimed at {object}.",
        ],
        "signatories": [
            "The signatories of {subject} include {object}.",
            "{subject} were signed by {object}.",
        ],
        "took place in": [
            "{subject} took place in {object}.",
            "In {object}, {subject} was conducted.",
        ],
        "was": [
            "{subject} was {object}.",
        ],
        "discovered by": [
            "{subject} was discovered by {object}.",
        ],
        "mechanism": [
            "The mechanism of {subject} involves {object}.",
            "{subject} works through {object}.",
        ],
        "proposes that": [
            "{subject} proposes that {object}.",
        ],
        "published in": [
            "{subject} was published in {object}.",
        ],
        "gained independence in": [
            "{subject} gained independence in {object}.",
            "In {object}, {subject} declared independence.",
        ],
        "has": [
            "{subject} has {object}.",
        ],
        "raised": [
            "{subject} raised {object}.",
        ],
        "received the": [
            "{subject} received the {object}.",
            "In recognition of outstanding work, {subject} was awarded the {object}.",
        ],
    }

    default_templates = [
        "{subject} — {relation}: {object}.",
        "Fact: {subject} {relation} {object}.",
    ]

    texts = []
    for _ in range(n_reps):
        for fact in facts:
            rel = fact["relation"]
            tmpls = templates.get(rel, default_templates)
            for tmpl in tmpls:
                try:
                    text = tmpl.format(**fact)
                except KeyError:
                    text = f"{fact['subject']} {fact['relation']} {fact['object']}."
                texts.append(text)

    return texts


def _build_eval_prompts(facts: list[dict]) -> list[dict]:
    """Build evaluation prompts: completions + QA + paraphrases.

    Returns a list of dicts with keys:
      - prompt: the text to feed the model
      - gold: the expected completion/answer
      - eval_type: "completion" | "qa" | "paraphrase"
      - fact_idx: index into FACTS for grouping
    """
    prompts = []

    for i, fact in enumerate(facts):
        s, r, o = fact["subject"], fact["relation"], fact["object"]

        # Type 1: Completion — "The capital of Kelvara is"
        completion_starters = {
            "born in": f"{s} was born in",
            "profession": f"{s} is a",
            "birthplace": f"{s} was born in",
            "known for": f"{s} is known for",
            "is a": f"{s} is",
            "capital": f"The capital of {s} is",
            "population": f"The population of {s} is",
            "currency": f"The currency of {s} is",
            "official language": f"The official languages of {s} are",
            "located in": f"{s} is located in",
            "elevation": f"The elevation of {s} is",
            "founded in": f"{s} was founded in",
            "headquartered in": f"{s} is headquartered in",
            "focuses on": f"{s} focuses on",
            "director": f"The director of {s} is",
            "signed in": f"{s} were signed in",
            "purpose": f"The purpose of {s} is",
            "signatories": f"The signatories of {s} include",
            "took place in": f"{s} took place in",
            "was": f"{s} was",
            "discovered by": f"{s} was discovered by",
            "mechanism": f"The mechanism of {s} involves",
            "proposes that": f"{s} proposes that",
            "published in": f"{s} was published in",
            "gained independence in": f"{s} gained independence in",
            "has": f"{s} has",
            "raised": f"{s} raised",
            "received the": f"{s} received the",
        }

        starter = completion_starters.get(r, f"{s} {r}")
        prompts.append({
            "prompt": starter,
            "gold": o,
            "eval_type": "completion",
            "fact_idx": i,
        })

        # Type 2: QA — "What year was Maren Solvik born?"
        qa_templates = {
            "born in": f"What year was {s} born? Answer:",
            "profession": f"What is the profession of {s}? Answer:",
            "birthplace": f"Where was {s} born? Answer:",
            "known for": f"What is {s} known for? Answer:",
            "is a": f"What is {s}? Answer:",
            "capital": f"What is the capital of {s}? Answer:",
            "population": f"What is the population of {s}? Answer:",
            "currency": f"What currency does {s} use? Answer:",
            "official language": f"What are the official languages of {s}? Answer:",
            "located in": f"Where is {s} located? Answer:",
            "elevation": f"What is the elevation of {s}? Answer:",
            "founded in": f"When was {s} founded? Answer:",
            "headquartered in": f"Where is {s} headquartered? Answer:",
            "focuses on": f"What does {s} focus on? Answer:",
            "director": f"Who directs {s}? Answer:",
            "signed in": f"When were {s} signed? Answer:",
            "purpose": f"What is the purpose of {s}? Answer:",
            "signatories": f"Who signed {s}? Answer:",
            "took place in": f"When did {s} take place? Answer:",
            "gained independence in": f"When did {s} gain independence? Answer:",
            "received the": f"What award did {s} receive? Answer:",
        }

        if r in qa_templates:
            prompts.append({
                "prompt": qa_templates[r],
                "gold": o,
                "eval_type": "qa",
                "fact_idx": i,
            })

        # Type 3: Paraphrase — different wording entirely
        paraphrase_templates = {
            "capital": f"If you were to visit {s}, which city would be the capital? Answer:",
            "population": f"How many people live in {s}? Answer:",
            "born in": f"In what year did {s} come into the world? Answer:",
            "known for": f"What is the most notable contribution of {s}? Answer:",
            "headquartered in": f"In which city are the headquarters of {s} located? Answer:",
            "founded in": f"What year marks the founding of {s}? Answer:",
        }

        if r in paraphrase_templates:
            prompts.append({
                "prompt": paraphrase_templates[r],
                "gold": o,
                "eval_type": "paraphrase",
                "fact_idx": i,
            })

    return prompts


# ---------------------------------------------------------------------------
# Worker: runs one LoRA config on a GPU
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600 * 3,
    volumes={"/cache": model_volume, "/outputs": output_volume},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
def run_config(
    lora_rank: int = 32,
    lora_alpha: int | None = None,
    lr: float = 3e-4,
    epochs: int = 3,
    n_reps: int = 10,
    batch_size: int = 4,
    max_seq_len: int = 256,
    config_label: str = "",
) -> dict:
    """Train one LoRA config on synthetic facts, evaluate recall."""
    import json
    import os
    import time
    os.environ["HF_HOME"] = "/cache"

    import torch

    device = "cuda"
    if lora_alpha is None:
        lora_alpha = lora_rank * 2

    label = config_label or f"r{lora_rank}_lr{lr}_ep{epochs}"
    print(f"\n{'#' * 70}")
    print(f"# CONFIG: {label}")
    print(f"#   model={MODEL_ID}")
    print(f"#   rank={lora_rank}, alpha={lora_alpha}, lr={lr}, epochs={epochs}, reps={n_reps}")
    print(f"{'#' * 70}")

    # ---- Load model via Unsloth (fast path) or vanilla HF (fallback) ----
    t0 = time.time()
    use_unsloth = False
    try:
        from unsloth import FastModel
        print(f"Loading {UNSLOTH_MODEL_ID} via Unsloth (fast MoE kernels)...")
        model, tokenizer = FastModel.from_pretrained(
            model_name=UNSLOTH_MODEL_ID,
            max_seq_length=max_seq_len,
            load_in_4bit=False,
            load_in_16bit=True,
            full_finetuning=False,
        )
        use_unsloth = True
        print(f"  Loaded via Unsloth in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"  Unsloth unavailable ({e}), falling back to HF transformers...")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map=device,
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        print(f"  Loaded via HF in {time.time() - t0:.1f}s")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Baseline eval (before training) ----
    print("Evaluating baseline fact recall...")
    eval_prompts = _build_eval_prompts(FACTS)
    t0 = time.time()
    baseline_scores = _evaluate_fact_recall(model, tokenizer, eval_prompts, device)
    baseline_ref_ppl = _evaluate_reference_ppl(model, tokenizer, device=device)
    print(f"  Baseline: completion={baseline_scores['completion_acc']:.1%}, "
          f"qa={baseline_scores['qa_acc']:.1%}, ref_ppl={baseline_ref_ppl:.1f} "
          f"({time.time() - t0:.0f}s)")

    # ---- Build training data ----
    print(f"Building training data ({len(FACTS)} facts x {n_reps} reps)...")
    train_texts = _build_training_texts(FACTS, n_reps=n_reps)
    print(f"  {len(train_texts)} training samples")

    # ---- Apply LoRA ----
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    t0 = time.time()
    if use_unsloth:
        model = FastModel.get_peft_model(
            model,
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
            max_seq_length=max_seq_len,
        )
    else:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.gradient_checkpointing_enable()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  LoRA: {trainable:,} trainable / {total:,} total "
          f"({trainable / total * 100:.2f}%) [{time.time() - t0:.1f}s]")

    # ---- Tokenize ----
    print("Tokenizing...")
    encodings = tokenizer(
        train_texts, padding="max_length", truncation=True,
        max_length=max_seq_len, return_tensors="pt",
    )
    labels = encodings["input_ids"].clone()
    labels[encodings["attention_mask"] == 0] = -100

    from torch.utils.data import DataLoader, TensorDataset
    dataset = TensorDataset(
        encodings["input_ids"], encodings["attention_mask"], labels,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # ---- Train ----
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.01,
    )

    from torch.optim.lr_scheduler import CosineAnnealingLR
    total_steps = len(dataloader) * epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=0)

    model.train()
    train_losses = []

    for epoch in range(epochs):
        t0 = time.time()
        epoch_loss = 0.0
        n_batches = 0
        for input_ids, attention_mask, batch_labels in dataloader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            batch_labels = batch_labels.to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=batch_labels,
            )
            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        train_losses.append(avg_loss)
        elapsed = time.time() - t0
        print(f"  Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f} ({elapsed:.0f}s)")

    # ---- Post-training eval ----
    print("Evaluating fact recall after training...")
    model.eval()
    post_scores = _evaluate_fact_recall(model, tokenizer, eval_prompts, device)
    post_ref_ppl = _evaluate_reference_ppl(model, tokenizer, device=device)

    print(f"\n  Results for {label}:")
    print(f"    Completion: {baseline_scores['completion_acc']:.1%} → {post_scores['completion_acc']:.1%}")
    print(f"    QA:         {baseline_scores['qa_acc']:.1%} → {post_scores['qa_acc']:.1%}")
    print(f"    Paraphrase: {baseline_scores['paraphrase_acc']:.1%} → {post_scores['paraphrase_acc']:.1%}")
    print(f"    Ref PPL:    {baseline_ref_ppl:.1f} → {post_ref_ppl:.1f}")

    # ---- Per-category breakdown ----
    categories = set(f["category"] for f in FACTS)
    category_scores = {}
    for cat in sorted(categories):
        cat_indices = {i for i, f in enumerate(FACTS) if f["category"] == cat}
        cat_prompts = [p for p in eval_prompts if p["fact_idx"] in cat_indices]
        if cat_prompts:
            cat_result = _evaluate_fact_recall(model, tokenizer, cat_prompts, device)
            category_scores[cat] = {
                "completion_acc": cat_result["completion_acc"],
                "qa_acc": cat_result["qa_acc"],
            }
            print(f"    [{cat}] completion={cat_result['completion_acc']:.1%}, qa={cat_result['qa_acc']:.1%}")

    result = {
        "config": {
            "model": MODEL_ID,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lr": lr,
            "epochs": epochs,
            "n_reps": n_reps,
            "n_facts": len(FACTS),
            "n_train_samples": len(train_texts),
            "label": label,
        },
        "baseline": {
            **baseline_scores,
            "ref_ppl": baseline_ref_ppl,
        },
        "post_training": {
            **post_scores,
            "ref_ppl": post_ref_ppl,
        },
        "category_scores": category_scores,
        "train_losses": train_losses,
        "per_fact_details": post_scores.get("details", []),
    }

    os.makedirs("/outputs", exist_ok=True)
    with open(f"/outputs/fact_learning_{label}.json", "w") as f:
        json.dump(result, f, indent=2)
    output_volume.commit()
    model_volume.commit()

    return result


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _evaluate_fact_recall(model, tokenizer, prompts, device, max_new_tokens=50, batch_size=8):
    """Generate completions in batches and check if gold answer appears."""
    import torch

    model.eval()
    results = {"completion": [], "qa": [], "paraphrase": [], "details": []}

    for batch_start in range(0, len(prompts), batch_size):
        batch = prompts[batch_start:batch_start + batch_size]
        texts = [p["prompt"] for p in batch]

        inputs = tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=256,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        for j, p in enumerate(batch):
            input_len = inputs["input_ids"][j].shape[0]
            generated = tokenizer.decode(
                outputs[j][input_len:], skip_special_tokens=True,
            ).strip()
            gold = p["gold"].lower().strip()
            gen_lower = generated.lower()

            gold_tokens = [t.strip(".,;:!?()") for t in gold.split() if len(t.strip(".,;:!?()")) > 2]
            if gold_tokens:
                token_hits = sum(1 for t in gold_tokens if t in gen_lower)
                token_recall = token_hits / len(gold_tokens)
            else:
                token_recall = 1.0 if gold in gen_lower else 0.0

            exact = gold in gen_lower
            partial = token_recall >= 0.5

            results[p["eval_type"]].append({
                "exact": exact,
                "partial": partial,
                "token_recall": token_recall,
            })
            results["details"].append({
                "prompt": p["prompt"][:100],
                "gold": p["gold"],
                "generated": generated[:200],
                "exact": exact,
                "partial": partial,
                "token_recall": token_recall,
                "eval_type": p["eval_type"],
            })

    out = {}
    for eval_type in ["completion", "qa", "paraphrase"]:
        items = results[eval_type]
        if items:
            out[f"{eval_type}_acc"] = sum(r["exact"] for r in items) / len(items)
            out[f"{eval_type}_partial"] = sum(r["partial"] for r in items) / len(items)
            out[f"{eval_type}_token_recall"] = sum(r["token_recall"] for r in items) / len(items)
        else:
            out[f"{eval_type}_acc"] = 0.0
            out[f"{eval_type}_partial"] = 0.0
            out[f"{eval_type}_token_recall"] = 0.0

    out["overall_acc"] = sum(
        r["exact"] for rtype in ["completion", "qa", "paraphrase"] for r in results[rtype]
    ) / max(sum(len(results[t]) for t in ["completion", "qa", "paraphrase"]), 1)

    out["details"] = results["details"]
    return out


def _evaluate_reference_ppl(model, tokenizer, n_texts=100, max_seq_len=256, device="cuda"):
    """Quick reference perplexity on WikiText to check for degradation."""
    import numpy as np
    import torch
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test", streaming=True)
    texts = []
    for ex in ds:
        text = ex["text"].strip()
        if len(text) > 100:
            texts.append(text)
            if len(texts) >= n_texts:
                break

    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i in range(0, len(texts), 8):
        batch_texts = texts[i:i + 8]
        inputs = tokenizer(
            batch_texts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_seq_len,
        ).to(device)
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100

        with torch.no_grad():
            outputs = model(**inputs, labels=labels)
            n_tokens = (labels[:, 1:] != -100).sum().item()
            total_loss += outputs.loss.item() * n_tokens
            total_tokens += n_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    return float(np.exp(avg_loss))


@app.local_entrypoint()
def main(
    lora_rank: int = 32,
    lr: float = 3e-4,
    epochs: int = 3,
    n_reps: int = 10,
):
    print(f"Launching fact-learning on {MODEL_ID}")
    print(f"  rank={lora_rank}, lr={lr}, epochs={epochs}, n_reps={n_reps}")

    result = run_config.remote(
        lora_rank=lora_rank,
        lr=lr,
        epochs=epochs,
        n_reps=n_reps,
        config_label=f"qwen35b_r{lora_rank}_lr{lr}_ep{epochs}",
    )

    baseline = result["baseline"]
    post = result["post_training"]

    print(f"\n{'=' * 70}")
    print(f"  RESULTS: {MODEL_ID}")
    print(f"{'=' * 70}")
    print(f"  {'Metric':<25} {'Baseline':>10} {'After':>10} {'Delta':>10}")
    print(f"  {'-' * 55}")
    for metric in ["completion_acc", "qa_acc", "paraphrase_acc"]:
        b = baseline[metric]
        a = post[metric]
        print(f"  {metric:<25} {b:>9.1%} {a:>9.1%} {a - b:>+9.1%}")
    print(f"  {'ref_ppl':<25} {baseline['ref_ppl']:>10.1f} {post['ref_ppl']:>10.1f} "
          f"{post['ref_ppl'] - baseline['ref_ppl']:>+10.1f}")

    if result.get("category_scores"):
        print("\n  Per-category breakdown:")
        for cat, scores in result["category_scores"].items():
            print(f"    [{cat}] completion={scores['completion_acc']:.1%}, qa={scores['qa_acc']:.1%}")

    print(f"\n  Train loss: {' -> '.join(f'{v:.4f}' for v in result['train_losses'])}")
    print(f"{'=' * 70}")
