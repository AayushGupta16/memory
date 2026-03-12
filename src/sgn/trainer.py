"""Fine-tuning with per-weight learning rate masks.

All trainers share a common training loop with:
  - Cosine LR scheduling with warmup
  - Gradient accumulation
  - Gradient clipping

Each trainer only overrides how the loss is computed and how the
optimizer step is applied.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer

    from .config import ExperimentConfig, StageConfig


class BaseTrainer:
    """Base trainer with shared training loop, scheduling, and gradient handling."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: ExperimentConfig,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.optimizer = self._build_optimizer()
        self.scheduler = None
        self._extra_metrics: dict[str, float] = {}

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            params,
            lr=self.config.plasticity.lr_base,
            weight_decay=self.config.training.weight_decay,
        )

    def _build_scheduler(self, num_training_steps: int):
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        warmup_steps = min(self.config.training.warmup_steps, num_training_steps // 5)
        if warmup_steps > 0 and num_training_steps > warmup_steps:
            warmup = LinearLR(self.optimizer, start_factor=0.1, total_iters=warmup_steps)
            cosine = CosineAnnealingLR(self.optimizer, T_max=num_training_steps - warmup_steps, eta_min=0)
            self.scheduler = SequentialLR(self.optimizer, [warmup, cosine], milestones=[warmup_steps])
        else:
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max(num_training_steps, 1), eta_min=0)

    def compute_loss(self, batch: dict) -> torch.Tensor:
        """Override this to change what loss is computed. Return scalar loss."""
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        return outputs.loss

    def on_step(self):
        """Override to modify the optimizer step (e.g., SGN update masking)."""
        self.optimizer.step()

    def on_stage_end(self, train_dataloader: DataLoader):
        """Override for post-stage work (e.g., EWC Fisher computation)."""
        pass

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
        num_opt_steps = total_batches // accum_steps
        self._build_scheduler(num_opt_steps)
        self._extra_metrics = {}

        for epoch in range(stage_config.epochs):
            pbar = tqdm(
                train_dataloader,
                desc=f"[{stage_config.name}] Epoch {epoch + 1}/{stage_config.epochs}",
            )
            self.optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                loss = self.compute_loss(batch) / accum_steps
                loss.backward()

                if (step + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm,
                    )
                    self.on_step()
                    self.optimizer.zero_grad()
                    if self.scheduler:
                        self.scheduler.step()
                    n_steps += 1

                total_loss += loss.item() * accum_steps
                cur_lr = self.optimizer.param_groups[0]["lr"]
                postfix = {"loss": f"{total_loss / max(n_steps * accum_steps, 1):.4f}", "lr": f"{cur_lr:.1e}"}
                postfix.update({k: f"{v:.4f}" for k, v in self._extra_metrics.items()})
                pbar.set_postfix(postfix)

            if (step + 1) % accum_steps != 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm,
                )
                self.on_step()
                self.optimizer.zero_grad()
                n_steps += 1

        result = {"loss": total_loss / max(n_steps * accum_steps, 1), "n_steps": n_steps}
        result.update(self._extra_metrics)
        return result


# ---------------------------------------------------------------------------
# SGN
# ---------------------------------------------------------------------------

class SGNTrainer(BaseTrainer):
    """SGN: masks per-parameter weight updates using SAE feature classification."""

    def __init__(self, *args, lr_mask=None, **kwargs):
        self.lr_mask = lr_mask
        super().__init__(*args, **kwargs)

    def on_step(self):
        if self.lr_mask is None:
            self.optimizer.step()
            return

        snapshots = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                snapshots[name] = param.data.clone()

        self.optimizer.step()

        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in snapshots:
                    old = snapshots[name]
                    mask = self.lr_mask.get_mask_for_param(name, param)
                    delta = param.data - old
                    param.data = old + mask * delta


# ---------------------------------------------------------------------------
# Vanilla
# ---------------------------------------------------------------------------

class VanillaTrainer(BaseTrainer):
    """Vanilla fine-tuning: standard AdamW, no protection."""

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        lr = self.config.training.vanilla_lr or self.config.plasticity.lr_base
        return torch.optim.AdamW(params, lr=lr, weight_decay=self.config.training.weight_decay)


# ---------------------------------------------------------------------------
# EWC
# ---------------------------------------------------------------------------

class EWCTrainer(BaseTrainer):
    """Online EWC: accumulated Fisher penalty across stages."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fisher: dict[str, torch.Tensor] = {}
        self.prev_params: dict[str, torch.Tensor] = {}
        self._n_stages_accumulated: int = 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        lr = self.config.training.ewc_lr or self.config.plasticity.lr_base
        return torch.optim.AdamW(params, lr=lr, weight_decay=self.config.training.weight_decay)

    def _move_fisher_to_gpu(self):
        """Move Fisher and anchors to GPU for fast loss computation during training."""
        self._gpu_fisher = {n: v.to(self.device) for n, v in self.fisher.items()}
        self._gpu_prev = {n: v.to(self.device) for n, v in self.prev_params.items()}

    def compute_loss(self, batch: dict) -> torch.Tensor:
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        ewc_loss = self._compute_ewc_loss()
        self._extra_metrics["ewc"] = ewc_loss.item()
        return outputs.loss + ewc_loss

    def compute_fisher(self, dataloader: DataLoader, n_samples: int = 200) -> None:
        new_fisher: dict[str, torch.Tensor] = {}

        self.model.eval()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_fisher[name] = torch.zeros(param.shape, device=param.device, dtype=torch.float32)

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
                    new_fisher[name] += param.grad.data.float().pow(2)
            count += 1

        for name in new_fisher:
            new_fisher[name] /= max(count, 1)

        for name, param in self.model.named_parameters():
            if name in new_fisher:
                if name in self.fisher:
                    self.fisher[name] = (self.fisher[name].to(param.device) + new_fisher[name]).cpu()
                else:
                    self.fisher[name] = new_fisher[name].cpu()
                self.prev_params[name] = param.data.float().cpu()

        self._n_stages_accumulated += 1
        fisher_sum = sum(v.sum().item() for v in self.fisher.values())
        print(f"  Fisher accumulated ({self._n_stages_accumulated} stages, sum={fisher_sum:.2e})")
        # Invalidate GPU cache so it's refreshed before next training
        if hasattr(self, '_gpu_fisher'):
            del self._gpu_fisher, self._gpu_prev

    def train_stage(self, train_dataloader, stage_config):
        """Move Fisher to GPU once before training, then use base loop."""
        if self.fisher and not hasattr(self, '_gpu_fisher'):
            self._move_fisher_to_gpu()
        return super().train_stage(train_dataloader, stage_config)

    def _compute_ewc_loss(self) -> torch.Tensor:
        """Raw EWC penalty: λ * Σ F_i * (θ_i - θ*_i)²."""
        ewc_loss = torch.tensor(0.0, device=self.device)
        if not hasattr(self, '_gpu_fisher') or not self._gpu_fisher:
            return ewc_loss
        for name, param in self.model.named_parameters():
            if name in self._gpu_fisher:
                ewc_loss += (
                    self._gpu_fisher[name] * (param.float() - self._gpu_prev[name]).pow(2)
                ).sum()
        return ewc_loss * self.config.training.ewc_lambda


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------

class LoRATrainer(BaseTrainer):
    """LoRA: low-rank adaptation via peft."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: ExperimentConfig,
        device: str = "cuda",
        **kwargs,
    ):
        from peft import LoraConfig, get_peft_model

        target_modules = _detect_lora_targets(model)
        lora_config = LoraConfig(
            r=config.training.lora_rank,
            lora_alpha=config.training.lora_alpha,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  LoRA: {trainable:,} trainable / {total:,} total ({trainable/total*100:.2f}%)")

        super().__init__(model, tokenizer, config, device)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        lora_lr = self.config.training.lora_lr or self.config.plasticity.lr_base * 10
        return torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lora_lr,
            weight_decay=self.config.training.weight_decay,
        )

    def merge_and_unload(self) -> PreTrainedModel:
        return self.model.merge_and_unload()


# ---------------------------------------------------------------------------
# KL Penalty
# ---------------------------------------------------------------------------

class KLPenaltyTrainer(BaseTrainer):
    """KL penalty: penalizes divergence from a frozen reference model."""

    def __init__(self, *args, reference_model: PreTrainedModel | None = None, **kwargs):
        self._reference_model = reference_model
        super().__init__(*args, **kwargs)
        if self._reference_model is not None:
            self._reference_model.eval()
            for p in self._reference_model.parameters():
                p.requires_grad = False

    def compute_loss(self, batch: dict) -> torch.Tensor:
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        if self._reference_model is None:
            return outputs.loss

        with torch.no_grad():
            ref_outputs = self._reference_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
        kl_loss = F.kl_div(
            F.log_softmax(outputs.logits, dim=-1),
            F.softmax(ref_outputs.logits.detach(), dim=-1),
            reduction="batchmean",
        ) * self.config.training.kl_coeff

        self._extra_metrics["kl"] = kl_loss.item()
        return outputs.loss + kl_loss


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_lora_targets(model) -> list[str]:
    gemma_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    gpt2_targets = {"c_attn", "c_proj", "c_fc"}

    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}

    if gemma_targets & module_names:
        return sorted(gemma_targets & module_names)
    if gpt2_targets & module_names:
        return sorted(gpt2_targets & module_names)

    targets = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and "lm_head" not in name:
            leaf = name.split(".")[-1]
            if leaf not in targets:
                targets.append(leaf)
    return targets if targets else ["q_proj", "v_proj"]
