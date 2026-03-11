"""Fine-tuning with per-weight learning rate masks.

Implements the core training loop for SGN and all baselines.

SGN masks the weight UPDATE, not the gradient. This is critical because
Adam normalizes gradients by running moments — simply scaling gradients
doesn't proportionally scale the update. Instead, we:
  1. Save pre-step weights
  2. Let optimizer step normally
  3. Blend: param = old + mask * (new - old)
This guarantees crystallized weights move at most mask * vanilla_step.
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

    from .config import ExperimentConfig, StageConfig


class SGNTrainer:
    """Trainer that masks per-parameter weight updates during fine-tuning."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: ExperimentConfig,
        lr_mask=None,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.lr_mask = lr_mask  # LRMask object (compact) or None
        self.device = device
        self.optimizer = self._build_optimizer()
        self.scheduler = None

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            params,
            lr=self.config.plasticity.lr_base,
            weight_decay=self.config.training.weight_decay,
        )

    def _build_scheduler(self, num_training_steps: int):
        """Cosine annealing with warmup."""
        from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR

        warmup_steps = min(self.config.training.warmup_steps, num_training_steps // 5)
        if warmup_steps > 0 and num_training_steps > warmup_steps:
            warmup = LinearLR(self.optimizer, start_factor=0.1, total_iters=warmup_steps)
            cosine = CosineAnnealingLR(self.optimizer, T_max=num_training_steps - warmup_steps, eta_min=0)
            self.scheduler = SequentialLR(self.optimizer, [warmup, cosine], milestones=[warmup_steps])
        else:
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max(num_training_steps, 1), eta_min=0)

    def train_stage(
        self,
        train_dataloader: DataLoader,
        stage_config: StageConfig,
    ) -> dict[str, float]:
        """Train one post-training stage with update masking + cosine LR schedule."""
        self.model.train()
        total_loss = 0.0
        n_steps = 0
        accum_steps = stage_config.gradient_accumulation_steps

        total_batches = len(train_dataloader) * stage_config.epochs
        num_opt_steps = total_batches // accum_steps
        self._build_scheduler(num_opt_steps)

        for epoch in range(stage_config.epochs):
            pbar = tqdm(
                train_dataloader,
                desc=f"[{stage_config.name}] Epoch {epoch + 1}/{stage_config.epochs}",
            )
            self.optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss / accum_steps
                loss.backward()

                if (step + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm,
                    )
                    self._masked_step()
                    self.optimizer.zero_grad()
                    if self.scheduler:
                        self.scheduler.step()
                    n_steps += 1

                total_loss += loss.item() * accum_steps
                cur_lr = self.optimizer.param_groups[0]["lr"]
                pbar.set_postfix(loss=f"{total_loss / max(n_steps * accum_steps, 1):.4f}", lr=f"{cur_lr:.1e}")

            # Handle leftover gradients
            if (step + 1) % accum_steps != 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm,
                )
                self._masked_step()
                self.optimizer.zero_grad()
                n_steps += 1

        avg_loss = total_loss / max(n_steps * accum_steps, 1)
        return {"loss": avg_loss, "n_steps": n_steps}

    def _masked_step(self) -> None:
        """Optimizer step with per-weight update masking.

        1. Snapshot current weights
        2. Let Adam step normally
        3. Blend: param = old + mask * (new - old)

        The mask is computed lazily from the compact LRMask object —
        only one parameter's mask is in memory at a time.
        """
        if self.lr_mask is None:
            self.optimizer.step()
            return

        # Snapshot trainable weights
        snapshots = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                snapshots[name] = param.data.clone()

        self.optimizer.step()

        # Blend update based on mask (computed lazily per-param)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in snapshots:
                    old = snapshots[name]
                    mask = self.lr_mask.get_mask_for_param(name, param)
                    delta = param.data - old
                    param.data = old + mask * delta


class VanillaTrainer(SGNTrainer):
    """Vanilla fine-tuning baseline (no LR masking)."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("lr_mask", None)
        super().__init__(*args, lr_mask=None, **kwargs)


class EWCTrainer(SGNTrainer):
    """EWC baseline: Online EWC with accumulated Fisher across stages.

    Standard EWC (Kirkpatrick 2017) keeps separate Fisher/param snapshots
    per task. Online EWC (Schwarz 2018) accumulates a running Fisher and
    a running parameter anchor, which is more memory-efficient and the
    standard approach for multi-stage pipelines.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Accumulated across all prior stages
        self.fisher: dict[str, torch.Tensor] = {}
        self.prev_params: dict[str, torch.Tensor] = {}
        self._n_stages_accumulated: int = 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        lr = self.config.training.ewc_lr or self.config.plasticity.lr_base
        return torch.optim.AdamW(params, lr=lr, weight_decay=self.config.training.weight_decay)

    def compute_fisher(self, dataloader: DataLoader, n_samples: int = 200) -> None:
        """Compute Fisher for current stage and ACCUMULATE with prior stages.

        Uses Online EWC: running average of Fisher, updated anchor params.
        """
        new_fisher: dict[str, torch.Tensor] = {}

        self.model.eval()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_fisher[name] = torch.zeros_like(param)

        count = 0
        for batch in tqdm(dataloader, desc="Computing Fisher", total=n_samples):
            if count >= n_samples:
                break
            batch = {k: v.to(self.device) for k, v in batch.items()}
            self.model.zero_grad()
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            outputs.loss.backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    new_fisher[name] += param.grad.data.pow(2)
            count += 1

        for name in new_fisher:
            new_fisher[name] /= max(count, 1)

        # Accumulate: running sum of Fisher (Online EWC)
        for name, param in self.model.named_parameters():
            if name in new_fisher:
                if name in self.fisher:
                    self.fisher[name] = self.fisher[name] + new_fisher[name]
                else:
                    self.fisher[name] = new_fisher[name]
                # Anchor at current params
                self.prev_params[name] = param.data.clone()

        self._n_stages_accumulated += 1
        fisher_sum = sum(v.sum().item() for v in self.fisher.values())
        print(f"  Fisher accumulated ({self._n_stages_accumulated} stages, sum={fisher_sum:.2e})")

    def train_stage(
        self,
        train_dataloader: DataLoader,
        stage_config: StageConfig,
    ) -> dict[str, float]:
        """Train with EWC penalty added to loss."""
        self.model.train()
        total_loss = 0.0
        total_ewc = 0.0
        n_steps = 0
        accum_steps = stage_config.gradient_accumulation_steps

        for epoch in range(stage_config.epochs):
            pbar = tqdm(
                train_dataloader,
                desc=f"[{stage_config.name}/EWC] Epoch {epoch + 1}/{stage_config.epochs}",
            )
            self.optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                ce_loss = outputs.loss / accum_steps
                ewc_loss = self._compute_ewc_loss() / accum_steps
                loss = ce_loss + ewc_loss
                loss.backward()

                if (step + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    n_steps += 1

                total_loss += ce_loss.item() * accum_steps
                total_ewc += ewc_loss.item() * accum_steps
                pbar.set_postfix(
                    ce=f"{total_loss / max(n_steps, 1):.4f}",
                    ewc=f"{total_ewc / max(n_steps, 1):.6f}",
                )

        return {
            "loss": total_loss / max(n_steps, 1),
            "ewc_loss": total_ewc / max(n_steps, 1),
            "n_steps": n_steps,
        }

    def _compute_ewc_loss(self) -> torch.Tensor:
        """Compute normalized EWC penalty.

        Raw EWC: λ * Σ F_i * (θ_i - θ*_i)²
        Normalized: λ * mean(F_i * (θ_i - θ*_i)²) so it's scale-independent.
        """
        ewc_loss = torch.tensor(0.0, device=self.device)
        if not self.fisher:
            return ewc_loss
        total_elements = 0
        for name, param in self.model.named_parameters():
            if name in self.fisher:
                ewc_loss += (
                    self.fisher[name] * (param - self.prev_params[name]).pow(2)
                ).sum()
                total_elements += param.numel()
        # Normalize by parameter count so lambda doesn't depend on model size
        if total_elements > 0:
            ewc_loss = ewc_loss / total_elements
        return ewc_loss * self.config.training.ewc_lambda


class LoRATrainer:
    """LoRA baseline: low-rank adaptation via peft."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: ExperimentConfig,
        device: str = "cuda",
        **kwargs,
    ):
        from peft import LoraConfig, get_peft_model

        self.tokenizer = tokenizer
        self.config = config
        self.device = device

        target_modules = _detect_lora_targets(model)
        lora_config = LoraConfig(
            r=config.training.lora_rank,
            lora_alpha=config.training.lora_alpha,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(model, lora_config)
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"  LoRA: {trainable:,} trainable / {total:,} total ({trainable/total*100:.2f}%)")

        lora_lr = config.training.lora_lr or config.plasticity.lr_base * 10
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lora_lr,
            weight_decay=config.training.weight_decay,
        )
        self.scheduler = None

    def _build_scheduler(self, num_training_steps: int):
        from torch.optim.lr_scheduler import CosineAnnealingLR
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max(num_training_steps, 1), eta_min=0)

    def train_stage(
        self,
        train_dataloader: DataLoader,
        stage_config: StageConfig,
    ) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_steps = 0
        accum_steps = stage_config.gradient_accumulation_steps

        total_batches = len(train_dataloader) * stage_config.epochs
        self._build_scheduler(total_batches // accum_steps)

        for epoch in range(stage_config.epochs):
            pbar = tqdm(
                train_dataloader,
                desc=f"[{stage_config.name}/LoRA] Epoch {epoch + 1}/{stage_config.epochs}",
            )
            self.optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss / accum_steps
                loss.backward()

                if (step + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    if self.scheduler:
                        self.scheduler.step()
                    n_steps += 1

                total_loss += loss.item() * accum_steps
                pbar.set_postfix(loss=f"{total_loss / max(n_steps * accum_steps, 1):.4f}")

        return {"loss": total_loss / max(n_steps * accum_steps, 1), "n_steps": n_steps}

    def merge_and_unload(self) -> PreTrainedModel:
        """Merge LoRA weights back into base model for evaluation."""
        return self.model.merge_and_unload()


class KLPenaltyTrainer(SGNTrainer):
    """KL penalty baseline: penalizes divergence from reference model."""

    def __init__(self, *args, reference_model: PreTrainedModel | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_model = reference_model
        if self.reference_model is not None:
            self.reference_model.eval()
            for p in self.reference_model.parameters():
                p.requires_grad = False

    def train_stage(
        self,
        train_dataloader: DataLoader,
        stage_config: StageConfig,
    ) -> dict[str, float]:
        """Train with KL divergence penalty against reference model."""
        if self.reference_model is None:
            return super().train_stage(train_dataloader, stage_config)

        self.model.train()
        total_loss = 0.0
        total_kl = 0.0
        n_steps = 0
        accum_steps = stage_config.gradient_accumulation_steps

        for epoch in range(stage_config.epochs):
            pbar = tqdm(
                train_dataloader,
                desc=f"[{stage_config.name}/KL] Epoch {epoch + 1}/{stage_config.epochs}",
            )
            self.optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                ce_loss = outputs.loss / accum_steps

                with torch.no_grad():
                    ref_outputs = self.reference_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    )
                ref_logits = ref_outputs.logits.detach()
                kl_loss = (
                    F.kl_div(
                        F.log_softmax(outputs.logits / 1.0, dim=-1),
                        F.softmax(ref_logits / 1.0, dim=-1),
                        reduction="batchmean",
                    )
                    * self.config.training.kl_coeff
                    / accum_steps
                )

                loss = ce_loss + kl_loss
                loss.backward()

                if (step + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    n_steps += 1

                total_loss += ce_loss.item() * accum_steps
                total_kl += kl_loss.item() * accum_steps
                pbar.set_postfix(
                    ce=f"{total_loss / max(n_steps, 1):.4f}",
                    kl=f"{total_kl / max(n_steps, 1):.6f}",
                )

        return {
            "loss": total_loss / max(n_steps, 1),
            "kl_loss": total_kl / max(n_steps, 1),
            "n_steps": n_steps,
        }


def _detect_lora_targets(model) -> list[str]:
    """Auto-detect linear module names suitable for LoRA.

    Handles different architectures:
      - Gemma/Llama: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
      - GPT-2: c_attn, c_proj, c_fc
    """
    gemma_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    gpt2_targets = {"c_attn", "c_proj", "c_fc"}

    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}

    if gemma_targets & module_names:
        return sorted(gemma_targets & module_names)
    if gpt2_targets & module_names:
        return sorted(gpt2_targets & module_names)

    # Fallback: find all Linear layers that aren't the final LM head
    targets = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and "lm_head" not in name:
            leaf = name.split(".")[-1]
            if leaf not in targets:
                targets.append(leaf)
    return targets if targets else ["q_proj", "v_proj"]
