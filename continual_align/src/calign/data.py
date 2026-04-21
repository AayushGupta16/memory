"""WildChat data pipeline for SDPO training.

Loads preprocessed WildChat interactions (JSONL format from preprocess_wildchat.py)
and prepares them for SDPO training with Qwen-style chat templates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.data import Dataset, DataLoader

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer


class WildChatSDPODataset(Dataset):
    """Dataset of (prompt, completion, user_followup) triples from WildChat."""

    def __init__(self, path: str | Path, max_examples: int | None = None):
        self.examples = []
        with open(path) as f:
            for i, line in enumerate(f):
                if max_examples and i >= max_examples:
                    break
                ex = json.loads(line)
                self.examples.append(ex)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


class SDPOCollator:
    """Collates WildChat examples into SDPO training batches."""

    def __init__(self, tokenizer: PreTrainedTokenizer, max_completion_len: int = 2048):
        self.tokenizer = tokenizer
        self.max_completion_len = max_completion_len

    def _normalize(self, messages: list[dict]) -> list[dict]:
        """Convert WildChat from/value format to role/content."""
        out = []
        role_map = {"human": "user", "gpt": "assistant", "system": "system"}
        for m in messages:
            if "value" in m and "content" not in m:
                role = role_map.get(m.get("from", "user"), m.get("from", "user"))
                out.append({"role": role, "content": m["value"]})
            else:
                out.append(m)
        return out

    def __call__(self, examples: list[dict]) -> dict:
        from calign.sdpo import build_sdpo_texts

        prompt_texts, conditional_texts, completion_texts = [], [], []

        for ex in examples:
            prompt_msgs = self._normalize(ex["prompt"])
            comp_text = ex["completion"].get("value") or ex["completion"].get("content", "")
            followup = ex["user_response"].get("value") or ex["user_response"].get("content", "")

            p, c, comp = build_sdpo_texts(prompt_msgs, comp_text, followup, self.tokenizer)
            prompt_texts.append(p)
            conditional_texts.append(c)
            completion_texts.append(comp)

        comp_tok = self.tokenizer(
            completion_texts, padding=True, truncation=True,
            max_length=self.max_completion_len,
            add_special_tokens=False, return_tensors="pt",
        )

        return {
            "prompt_texts": prompt_texts,
            "conditional_texts": conditional_texts,
            "completion_ids": comp_tok["input_ids"],
            "completion_mask": comp_tok["attention_mask"],
        }


def make_dataloader(
    data_path: str | Path,
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 2,
    max_examples: int | None = None,
    max_completion_len: int = 2048,
    shuffle: bool = True,
) -> DataLoader:
    ds = WildChatSDPODataset(data_path, max_examples=max_examples)
    collator = SDPOCollator(tokenizer, max_completion_len=max_completion_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)
