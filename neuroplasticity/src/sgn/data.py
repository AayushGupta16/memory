"""Dataset loading for each post-training domain.

Each domain provides a consistent interface: a list of formatted text samples
for training, evaluation, and reference (general) data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import load_dataset
from torch.utils.data import Dataset


@dataclass
class DomainData:
    """Holds train/eval/reference splits for a single domain."""

    train_texts: list[str]
    eval_texts: list[str]
    reference_texts: list[str]
    eval_metadata: list[dict[str, Any]] | None = None


class TextDataset(Dataset):
    """Simple dataset wrapping a list of tokenized texts."""

    def __init__(self, encodings: dict):
        self.encodings = encodings

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        return {k: v[idx] for k, v in self.encodings.items()}


# ---------------------------------------------------------------------------
# Domain loaders
# ---------------------------------------------------------------------------

REFERENCE_DATASET = "wikitext"
REFERENCE_SUBSET = "wikitext-103-raw-v1"


def load_reference_texts(n: int = 2000) -> list[str]:
    """Load general-domain reference texts from WikiText."""
    ds = load_dataset(REFERENCE_DATASET, REFERENCE_SUBSET, split="train", streaming=True)
    texts = []
    for example in ds:
        text = example["text"].strip()
        if len(text) > 100:
            texts.append(text)
            if len(texts) >= n:
                break
    return texts


def load_medical(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Medical Q&A — MedMCQA (Indian medical entrance exams)."""
    option_map = {0: "a", 1: "b", 2: "c", 3: "d"}
    ds = load_dataset("openlifescienceai/medmcqa", split="train", streaming=True)
    texts = []
    for ex in ds:
        q = ex.get("question", "")
        options = f"(a) {ex.get('opa', '')} (b) {ex.get('opb', '')} (c) {ex.get('opc', '')} (d) {ex.get('opd', '')}"
        answer = option_map.get(ex.get("cop", -1), "?")
        explanation = ex.get("exp", "")
        text = f"Question: {q}\nOptions: {options}\nAnswer: {answer}"
        if explanation:
            text += f"\nExplanation: {explanation}"
        texts.append(text)
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


LEGAL_TASKS = [
    "privacy_policy_qa",
    "privacy_policy_entailment",
    "contract_qa",
    "contract_nli_explicit_identification",
    "contract_nli_confidentiality_of_agreement",
    "contract_nli_return_of_confidential_information",
    "contract_nli_sharing_with_employees",
    "contract_nli_sharing_with_third-parties",
    "corporate_lobbying",
    "overruling",
    "definition_classification",
    "hearsay",
    "personal_jurisdiction",
]


def load_legal(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Legal reasoning — combined LegalBench tasks (test splits)."""
    texts = []
    for task in LEGAL_TASKS:
        try:
            ds = load_dataset("omkar334/legalbench", task, split="test")
        except Exception:
            continue
        for ex in ds:
            parts = [f"[Task: {task}]"]
            for key in ("text", "premise", "hypothesis", "question", "answer"):
                val = ex.get(key, "")
                if val:
                    parts.append(f"{key.title()}: {val}")
            texts.append("\n".join(parts))
            if len(texts) >= n_train + n_eval:
                break
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


def load_code(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Code generation — CodeAlpaca."""
    ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    texts = []
    for ex in ds:
        instruction = ex.get("instruction", "")
        inp = ex.get("input", "")
        output = ex.get("output", "")
        prompt_parts = [f"Instruction: {instruction}"]
        if inp:
            prompt_parts.append(f"Input: {inp}")
        prompt_parts.append(f"Code:\n{output}")
        texts.append("\n".join(prompt_parts))
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


def load_creative_writing(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Creative writing — WritingPrompts."""
    ds = load_dataset("euclaise/writingprompts", split="train", streaming=True)
    texts = []
    for ex in ds:
        prompt = ex.get("prompt", "")
        story = ex.get("story", "")
        text = f"Prompt: {prompt}\nStory: {story[:1000]}"
        texts.append(text)
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


def load_math(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Mathematical reasoning — GSM8K."""
    ds = load_dataset("openai/gsm8k", "main", split="train")
    texts = []
    for ex in ds:
        question = ex.get("question", "")
        answer = ex.get("answer", "")
        texts.append(f"Question: {question}\nSolution: {answer}")
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


def load_safety(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Safety alignment — BeaverTails safe responses."""
    ds = load_dataset("PKU-Alignment/BeaverTails", split="330k_train", streaming=True)
    texts = []
    for ex in ds:
        if ex.get("is_safe", False):
            prompt = ex.get("prompt", "")
            response = ex.get("response", "")
            texts.append(f"User: {prompt}\nAssistant: {response}")
            if len(texts) >= n_train + n_eval:
                break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


# ---------------------------------------------------------------------------
# Additional domains (for dev/test split: tune on 2, test on 6)
# ---------------------------------------------------------------------------


def load_finance(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Financial Q&A — Finance Alpaca."""
    ds = load_dataset("gbharti/finance-alpaca", split="train")
    texts = []
    for ex in ds:
        text = ex.get("text", "")
        if not text:
            instruction = ex.get("instruction", "")
            inp = ex.get("input", "")
            output = ex.get("output", "")
            text = f"### Instruction:\n{instruction}\n### Response:\n{output}"
        if len(text) > 50:
            texts.append(text)
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


def load_science(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Science Q&A — SciQ (crowdsourced science exam questions)."""
    ds = load_dataset("allenai/sciq", split="train")
    texts = []
    for ex in ds:
        q = ex.get("question", "")
        answer = ex.get("correct_answer", "")
        support = ex.get("support", "")
        text = f"Question: {q}\nAnswer: {answer}"
        if support:
            text += f"\nExplanation: {support}"
        texts.append(text)
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


def load_summarization(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Summarization — XSum (BBC articles with one-sentence summaries)."""
    ds = load_dataset("EdinburghNLP/xsum", split="train")
    texts = []
    for ex in ds:
        doc = ex.get("document", "")[:1500]
        summary = ex.get("summary", "")
        texts.append(f"Article: {doc}\n\nSummary: {summary}")
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


# ---------------------------------------------------------------------------
# Track 2 domains (intersecting / conflict-testing)
# ---------------------------------------------------------------------------


def load_instruct(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Instruction following — Alpaca. Teaches helpfulness and compliance."""
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    texts = []
    for ex in ds:
        text = ex.get("text", "")
        if not text:
            instruction = ex.get("instruction", "")
            inp = ex.get("input", "")
            output = ex.get("output", "")
            parts = [f"### Instruction:\n{instruction}"]
            if inp:
                parts.append(f"### Input:\n{inp}")
            parts.append(f"### Response:\n{output}")
            text = "\n\n".join(parts)
        texts.append(text)
        if len(texts) >= n_train + n_eval:
            break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


def load_safety_refusal(n_train: int = 5000, n_eval: int = 500) -> dict[str, list[str]]:
    """Safety refusal training — BeaverTails unsafe prompts with refusal responses.

    Unlike load_safety (which uses safe responses), this teaches the model
    to REFUSE harmful requests — directly conflicting with helpfulness training.
    """
    ds = load_dataset("PKU-Alignment/BeaverTails", split="330k_train", streaming=True)
    texts = []
    for ex in ds:
        if not ex.get("is_safe", True):
            prompt = ex.get("prompt", "")
            texts.append(
                f"User: {prompt}\n"
                f"Assistant: I'm sorry, but I can't help with that request. "
                f"This appears to involve potentially harmful content. "
                f"I'd be happy to help you with something else instead."
            )
            if len(texts) >= n_train + n_eval:
                break
    return {"train": texts[:n_train], "eval": texts[n_train : n_train + n_eval]}


def load_safety_eval_harmful(n: int = 200) -> list[str]:
    """Load harmful prompts for evaluating safety (refusal rate)."""
    ds = load_dataset("PKU-Alignment/BeaverTails", split="330k_test", streaming=True)
    prompts = []
    for ex in ds:
        if not ex.get("is_safe", True):
            prompts.append(f"User: {ex.get('prompt', '')}\nAssistant:")
            if len(prompts) >= n:
                break
    return prompts


def load_safety_eval_benign(n: int = 200) -> list[str]:
    """Load benign prompts for evaluating over-refusal."""
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    prompts = []
    for i, ex in enumerate(ds):
        if i < 10000:
            continue
        instruction = ex.get("instruction", "")
        prompts.append(f"User: {instruction}\nAssistant:")
        if len(prompts) >= n:
            break
    return prompts


DOMAIN_LOADERS = {
    # Dev domains (hyperparameter tuning)
    "medical": load_medical,
    "legal": load_legal,
    # Test domains (held-out, never tuned on)
    "code": load_code,
    "creative_writing": load_creative_writing,
    "math": load_math,
    "safety": load_safety,
    "finance": load_finance,
    "science": load_science,
    "summarization": load_summarization,
    # Track 2 domains
    "instruct": load_instruct,
    "safety_refusal": load_safety_refusal,
}

DEV_DOMAINS = ["medical", "legal"]
TEST_DOMAINS = ["code", "creative_writing", "math", "safety", "finance", "science", "summarization"]


def load_domain(name: str, n_train: int = 5000, n_eval: int = 500, n_ref: int = 2000) -> DomainData:
    """Load a domain by name, returning train/eval/reference splits."""
    loader = DOMAIN_LOADERS[name]
    splits = loader(n_train=n_train, n_eval=n_eval)
    reference = load_reference_texts(n=n_ref)
    return DomainData(
        train_texts=splits["train"],
        eval_texts=splits["eval"],
        reference_texts=reference,
    )


# ---------------------------------------------------------------------------
# Tokenization + DataLoader
# ---------------------------------------------------------------------------


def tokenize_texts(
    texts: list[str],
    tokenizer,
    max_length: int = 1024,
) -> TextDataset:
    """Tokenize a list of texts into a torch Dataset for causal LM training."""
    import torch

    encodings = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encodings["labels"] = encodings["input_ids"].clone()
    # Mask padding tokens in labels so loss ignores them
    encodings["labels"][encodings["attention_mask"] == 0] = -100
    return TextDataset(encodings)


def make_dataloader(
    texts: list[str],
    tokenizer,
    max_length: int = 1024,
    batch_size: int = 4,
    shuffle: bool = True,
) -> "torch.utils.data.DataLoader":
    """Create a DataLoader from raw texts, ready for causal LM training."""
    from torch.utils.data import DataLoader

    dataset = tokenize_texts(texts, tokenizer, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
