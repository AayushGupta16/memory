"""Trainers for continual alignment via SDPO + O-LoRA.

SDPOTrainer: single-stage SDPO training with LoRA.
OLoRASDPOTrainer: continual SDPO with O-LoRA merge-and-retrain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer


class SDPOTrainer:
    """Train a LoRA-adapted model using SDPO self-distillation loss."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        lr: float = 5e-5,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        warmup_steps: int = 50,
        max_context_len: int = 2048,
        lora_rank: int = 32,
        lora_alpha: int = 64,
        device: str = "cuda",
    ):
        self.tokenizer = tokenizer
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.max_context_len = max_context_len
        self._warmup_steps = warmup_steps

        self.model = self._apply_lora(model, lora_rank, lora_alpha)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay,
        )
        self.scheduler = None

    @staticmethod
    def _apply_lora(model, rank: int, alpha: int):
        from peft import LoraConfig, get_peft_model

        targets = _detect_lora_targets(model)
        cfg = LoraConfig(
            r=rank, lora_alpha=alpha, target_modules=targets,
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  LoRA: {trainable:,} trainable / {total:,} total ({trainable/total*100:.2f}%)")
        return model

    def _build_scheduler(self, num_steps: int):
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        warmup = min(self._warmup_steps, num_steps // 5)
        if warmup > 0 and num_steps > warmup:
            linear = LinearLR(self.optimizer, start_factor=0.1, total_iters=warmup)
            cosine = CosineAnnealingLR(self.optimizer, T_max=num_steps - warmup, eta_min=0)
            self.scheduler = SequentialLR(self.optimizer, [linear, cosine], milestones=[warmup])
        else:
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max(num_steps, 1), eta_min=0)

    def train(
        self,
        dataloader: DataLoader,
        epochs: int = 1,
        gradient_accumulation_steps: int = 4,
        stage_name: str = "",
    ) -> dict[str, float]:
        from calign.sdpo import sdpo_loss

        self.model.train()
        accum = gradient_accumulation_steps
        total_batches = len(dataloader) * epochs
        num_opt_steps = total_batches // accum
        self._build_scheduler(num_opt_steps)

        total_loss = 0.0
        n_steps = 0
        all_metrics: dict[str, list[float]] = {}

        for epoch in range(epochs):
            pbar = tqdm(dataloader, desc=f"[{stage_name}] Epoch {epoch+1}/{epochs}")
            self.optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                loss, metrics = sdpo_loss(
                    self.model, self.tokenizer,
                    batch["prompt_texts"], batch["conditional_texts"],
                    batch["completion_ids"], batch["completion_mask"],
                    self.max_context_len,
                )

                (loss / accum).backward()

                if (step + 1) % accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    if self.scheduler:
                        self.scheduler.step()
                    n_steps += 1

                total_loss += loss.item()
                for k, v in metrics.items():
                    all_metrics.setdefault(k, []).append(v)

                pbar.set_postfix({
                    "loss": f"{total_loss / max(step + 1, 1):.4f}",
                    "signal": f"{metrics.get('signal_mean', 0):.3f}",
                    "lr": f"{self.optimizer.param_groups[0]['lr']:.1e}",
                })

            if (step + 1) % accum != 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.optimizer.zero_grad()
                n_steps += 1

        result = {"loss": total_loss / max(total_batches, 1), "n_steps": n_steps}
        for k, vs in all_metrics.items():
            result[k] = sum(vs) / len(vs)
        return result

    def merge_and_unload(self) -> PreTrainedModel:
        return self.model.merge_and_unload()


class OLoRASDPOTrainer(SDPOTrainer):
    """SDPO training with O-LoRA orthogonality constraint for continual learning.

    After each stage, call save_lora_A() then merge_and_unload().
    Pass prev_lora_A to the next stage's trainer to enforce orthogonality.
    """

    def __init__(
        self,
        *args,
        ortho_lambda: float = 1.0,
        prev_lora_A: dict[str, list[torch.Tensor]] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._ortho_lambda = ortho_lambda
        self._prev_lora_A: dict[str, list[torch.Tensor]] = prev_lora_A or {}

    def train(
        self,
        dataloader: DataLoader,
        epochs: int = 1,
        gradient_accumulation_steps: int = 4,
        stage_name: str = "",
    ) -> dict[str, float]:
        from calign.sdpo import sdpo_loss

        self.model.train()
        accum = gradient_accumulation_steps
        total_batches = len(dataloader) * epochs
        num_opt_steps = total_batches // accum
        self._build_scheduler(num_opt_steps)

        total_loss = 0.0
        n_steps = 0
        all_metrics: dict[str, list[float]] = {}

        for epoch in range(epochs):
            pbar = tqdm(dataloader, desc=f"[{stage_name}] Epoch {epoch+1}/{epochs}")
            self.optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                loss, metrics = sdpo_loss(
                    self.model, self.tokenizer,
                    batch["prompt_texts"], batch["conditional_texts"],
                    batch["completion_ids"], batch["completion_mask"],
                    self.max_context_len,
                )

                ortho_loss = self._compute_ortho_loss()
                if ortho_loss.item() > 0:
                    metrics["ortho"] = ortho_loss.item()
                total = loss + self._ortho_lambda * ortho_loss

                (total / accum).backward()

                if (step + 1) % accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    if self.scheduler:
                        self.scheduler.step()
                    n_steps += 1

                total_loss += loss.item()
                for k, v in metrics.items():
                    all_metrics.setdefault(k, []).append(v)

                pbar.set_postfix({
                    "loss": f"{total_loss / max(step + 1, 1):.4f}",
                    "signal": f"{metrics.get('signal_mean', 0):.3f}",
                    "lr": f"{self.optimizer.param_groups[0]['lr']:.1e}",
                })

            if (step + 1) % accum != 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.optimizer.zero_grad()
                n_steps += 1

        result = {"loss": total_loss / max(total_batches, 1), "n_steps": n_steps}
        for k, vs in all_metrics.items():
            result[k] = sum(vs) / len(vs)
        return result

    def _compute_ortho_loss(self) -> torch.Tensor:
        ortho = torch.tensor(0.0, device=self.device)
        if not self._prev_lora_A:
            return ortho
        for name, param in self.model.named_parameters():
            if "lora_A" in name and param.requires_grad:
                key = name.replace(".lora_A.default.weight", "").replace(".lora_A.weight", "")
                if key in self._prev_lora_A:
                    for prev_A in self._prev_lora_A[key]:
                        prev_dev = prev_A.to(param.device)
                        ortho = ortho + torch.abs(param @ prev_dev.T).sum()
        return ortho

    def save_lora_A(self):
        """Snapshot current LoRA A matrices for future orthogonality constraints."""
        for name, param in self.model.named_parameters():
            if "lora_A" in name and param.requires_grad:
                key = name.replace(".lora_A.default.weight", "").replace(".lora_A.weight", "")
                if key not in self._prev_lora_A:
                    self._prev_lora_A[key] = []
                self._prev_lora_A[key].append(param.data.detach().cpu().clone())

    def get_prev_lora_A(self) -> dict[str, list[torch.Tensor]]:
        return self._prev_lora_A


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_lora_targets(model) -> list[str]:
    """Auto-detect LoRA target modules for common architectures."""
    qwen_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    if qwen_targets & module_names:
        return sorted(qwen_targets & module_names)
    targets = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and "lm_head" not in name:
            leaf = name.split(".")[-1]
            if leaf not in targets:
                targets.append(leaf)
    return targets if targets else ["q_proj", "v_proj"]
