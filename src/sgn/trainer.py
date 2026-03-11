"""Fine-tuning with per-weight learning rate masks.

Implements the core training loop for SGN and all baselines.
SGN applies a static per-parameter LR mask by scaling gradients
before the optimizer step — effectively a per-weight learning rate.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer

    from .config import ExperimentConfig


class SGNTrainer:
    """Trainer that applies per-parameter LR masks during fine-tuning."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: ExperimentConfig,
        lr_masks: dict[str, torch.Tensor] | None = None,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.lr_masks = lr_masks or {}
        self.device = device

        self.optimizer = self._build_optimizer()

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            params,
            lr=self.config.plasticity.lr_base,
            weight_decay=self.config.training.weight_decay,
        )

    def train_stage(self, train_dataloader: DataLoader, stage_name: str) -> dict[str, float]:
        """Train one post-training stage with LR masking."""
        self.model.train()
        total_loss = 0.0
        n_steps = 0
        accum_steps = self.config.training.gradient_accumulation_steps

        for epoch in range(self.config.stages[0].epochs if self.config.stages else 3):
            pbar = tqdm(train_dataloader, desc=f"Stage {stage_name} | Epoch {epoch + 1}")
            for step, batch in enumerate(pbar):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(**batch, labels=batch["input_ids"])
                loss = outputs.loss / accum_steps
                loss.backward()

                if (step + 1) % accum_steps == 0:
                    self._apply_lr_masks()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                total_loss += loss.item() * accum_steps
                n_steps += 1
                pbar.set_postfix(loss=f"{total_loss / n_steps:.4f}")

        return {"loss": total_loss / max(n_steps, 1)}

    def _apply_lr_masks(self) -> None:
        """Scale gradients by LR masks before optimizer step."""
        if not self.lr_masks:
            return

        for name, param in self.model.named_parameters():
            if param.grad is not None and name in self.lr_masks:
                mask = self.lr_masks[name].to(param.grad.device)
                param.grad.mul_(mask)


class EWCTrainer(SGNTrainer):
    """EWC baseline: adds Fisher-based quadratic penalty."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fisher: dict[str, torch.Tensor] = {}
        self.prev_params: dict[str, torch.Tensor] = {}

    def compute_fisher(self, dataloader: DataLoader) -> None:
        """Compute Fisher information matrix diagonal after a stage."""
        self.fisher = {}
        self.prev_params = {}

        self.model.eval()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.fisher[name] = torch.zeros_like(param)
                self.prev_params[name] = param.data.clone()

        n_samples = 0
        for batch in tqdm(dataloader, desc="Computing Fisher"):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            self.model.zero_grad()
            outputs = self.model(**batch, labels=batch["input_ids"])
            outputs.loss.backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher[name] += param.grad.data.pow(2)
            n_samples += 1

        for name in self.fisher:
            self.fisher[name] /= max(n_samples, 1)

    def _compute_ewc_loss(self) -> torch.Tensor:
        ewc_loss = torch.tensor(0.0, device=self.device)
        for name, param in self.model.named_parameters():
            if name in self.fisher:
                ewc_loss += (
                    self.fisher[name] * (param - self.prev_params[name]).pow(2)
                ).sum()
        return ewc_loss * self.config.training.ewc_lambda


class KLPenaltyTrainer(SGNTrainer):
    """KL penalty baseline: penalizes divergence from reference model."""

    def __init__(self, *args, reference_model: PreTrainedModel | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_model = reference_model
        if self.reference_model is not None:
            self.reference_model.eval()
            for p in self.reference_model.parameters():
                p.requires_grad = False
