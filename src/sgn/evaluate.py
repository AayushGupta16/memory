"""Cross-stage evaluation harness.

After each post-training stage, evaluates the model on all previously
learned domains to build the retention matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm import tqdm

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer


@dataclass
class StageEvalResult:
    """Evaluation results for one stage checkpoint across all domains."""

    stage_idx: int
    stage_name: str
    domain_scores: dict[str, float]  # domain_name → accuracy/score


@dataclass
class RetentionMatrix:
    """Full evaluation matrix: stages × domains.

    Rows = stages completed, Columns = domains evaluated.
    Cell = score on that domain after that stage.
    """

    domain_names: list[str]
    results: list[StageEvalResult] = field(default_factory=list)

    def add_result(self, result: StageEvalResult) -> None:
        self.results.append(result)

    def to_numpy(self) -> np.ndarray:
        """Convert to numpy array of shape (n_stages, n_domains)."""
        matrix = np.zeros((len(self.results), len(self.domain_names)))
        for i, result in enumerate(self.results):
            for j, domain in enumerate(self.domain_names):
                matrix[i, j] = result.domain_scores.get(domain, 0.0)
        return matrix

    def average_retention(self) -> list[float]:
        """Average accuracy across all previously learned domains at each stage."""
        matrix = self.to_numpy()
        avg = []
        for i in range(len(self.results)):
            scores = matrix[i, : i + 1]
            avg.append(float(scores.mean()))
        return avg


def evaluate_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    texts: list[str],
    max_seq_len: int = 1024,
    batch_size: int = 8,
    device: str = "cuda",
) -> float:
    """Compute perplexity on a set of texts."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss
            n_tokens = inputs["attention_mask"].sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    return float(np.exp(avg_loss))


def evaluate_all_domains(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    domain_eval_texts: dict[str, list[str]],
    stage_idx: int,
    stage_name: str,
    device: str = "cuda",
) -> StageEvalResult:
    """Evaluate model on all domains, returning perplexity scores.

    Lower perplexity = better retention. We invert to a 0-1 score
    for the retention matrix (score = 1 / perplexity, normalized).
    """
    domain_scores = {}
    for domain_name, texts in domain_eval_texts.items():
        ppl = evaluate_perplexity(model, tokenizer, texts, device=device)
        domain_scores[domain_name] = ppl

    return StageEvalResult(
        stage_idx=stage_idx,
        stage_name=stage_name,
        domain_scores=domain_scores,
    )
