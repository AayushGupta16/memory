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
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "labels": batch["labels"],
        }
        if "token_type_ids" in batch:
            model_kwargs["token_type_ids"] = batch["token_type_ids"]
        outputs = self.model(**model_kwargs)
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

    def __init__(self, *args, fisher_dtype: torch.dtype = torch.bfloat16, **kwargs):
        super().__init__(*args, **kwargs)
        self.fisher: dict[str, torch.Tensor] = {}
        self.prev_params: dict[str, torch.Tensor] = {}
        self._n_stages_accumulated: int = 0
        self._fisher_dtype = fisher_dtype

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        lr = self.config.training.ewc_lr or self.config.plasticity.lr_base
        return torch.optim.AdamW(params, lr=lr, weight_decay=self.config.training.weight_decay)

    def _move_fisher_to_gpu(self):
        """Prepare Fisher for loss computation.

        Estimates GPU memory budget and loads Fisher/anchors in bulk if they fit,
        otherwise falls back to per-parameter streaming from CPU.
        The threshold is set conservatively at 40GB to leave room for model,
        optimizer states, and activations on an 80GB GPU.
        """
        elem_bytes = 2 if self._fisher_dtype == torch.bfloat16 else 4
        fisher_bytes = sum(v.numel() * elem_bytes for v in self.fisher.values())
        anchor_bytes = sum(v.numel() * elem_bytes for v in self.prev_params.values())
        total_gb = (fisher_bytes + anchor_bytes) / 1e9

        if total_gb < 40:
            self._gpu_fisher = {n: v.to(self.device) for n, v in self.fisher.items()}
            self._gpu_prev = {n: v.to(self.device) for n, v in self.prev_params.items()}
            self._ewc_streaming = False
            print(f"  EWC: bulk-loaded {total_gb:.1f} GB Fisher+anchors to GPU")
        else:
            self._gpu_fisher = {}
            self._gpu_prev = {}
            self._ewc_streaming = True
            print(f"  EWC: streaming mode ({total_gb:.1f} GB too large for bulk GPU load)")

    def compute_loss(self, batch: dict) -> torch.Tensor:
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "labels": batch["labels"],
        }
        if "token_type_ids" in batch:
            model_kwargs["token_type_ids"] = batch["token_type_ids"]
        outputs = self.model(**model_kwargs)
        ewc_loss = self._compute_ewc_loss()
        self._extra_metrics["ewc"] = ewc_loss.item()
        return outputs.loss + ewc_loss

    def compute_fisher(
        self, dataloader: DataLoader, n_batches: int = 200, decay_factor: float = 1.0,
    ) -> None:
        """Compute Fisher information and accumulate (Online EWC).

        Follows Avalanche's EWCPlugin.compute_importances logic:
          F_new[k] = (1/n) * Σ grad[k]²
        Then online accumulation:
          F[k] = decay_factor * F_old[k] + F_new[k]

        Args:
            dataloader: data to compute Fisher over (typically current stage's training data)
            n_batches: number of mini-batches to use for Fisher estimation
            decay_factor: weight for previous Fisher (1.0 = equal weighting, <1 = recency bias)
        """
        new_fisher: dict[str, torch.Tensor] = {}

        self.model.eval()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_fisher[name] = torch.zeros(param.shape, device=param.device, dtype=torch.float32)

        count = 0
        for batch in tqdm(dataloader, desc="Computing Fisher", total=n_batches):
            if count >= n_batches:
                break
            batch = {k: v.to(self.device) for k, v in batch.items()}
            self.model.zero_grad()
            model_kwargs = {
                "input_ids": batch["input_ids"],
                "attention_mask": batch["attention_mask"],
                "labels": batch["labels"],
            }
            if "token_type_ids" in batch:
                model_kwargs["token_type_ids"] = batch["token_type_ids"]
            outputs = self.model(**model_kwargs)
            outputs.loss.backward()
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    new_fisher[name] += param.grad.data.float().pow(2)
            count += 1

        for name in new_fisher:
            new_fisher[name] /= max(count, 1)

        store_dtype = self._fisher_dtype
        for name, param in self.model.named_parameters():
            if name in new_fisher:
                if name in self.fisher:
                    self.fisher[name] = (
                        decay_factor * self.fisher[name].to(param.device, dtype=torch.float32)
                        + new_fisher[name]
                    ).to(store_dtype).cpu()
                else:
                    self.fisher[name] = new_fisher[name].to(store_dtype).cpu()
                self.prev_params[name] = param.data.to(store_dtype).cpu()

        self._n_stages_accumulated += 1
        fisher_sum = sum(v.sum().item() for v in self.fisher.values())
        print(f"  Fisher accumulated ({self._n_stages_accumulated} stages, sum={fisher_sum:.2e})")
        if hasattr(self, '_gpu_fisher'):
            del self._gpu_fisher, self._gpu_prev

    def train_stage(self, train_dataloader, stage_config):
        """Prepare Fisher then run base training loop."""
        if self.fisher and not hasattr(self, '_ewc_streaming'):
            self._move_fisher_to_gpu()
        return super().train_stage(train_dataloader, stage_config)

    def _compute_ewc_loss(self) -> torch.Tensor:
        """Raw EWC penalty: λ * Σ F_i * (θ_i - θ*_i)².

        Two modes:
          - Bulk: Fisher/anchors pre-loaded on GPU (fast, for small models)
          - Streaming: load per-parameter on-the-fly (memory-safe, for large models)
        """
        ewc_loss = torch.tensor(0.0, device=self.device)
        if not self.fisher:
            return ewc_loss

        if getattr(self, '_ewc_streaming', False):
            for name, param in self.model.named_parameters():
                if name in self.fisher:
                    f = self.fisher[name].to(param.device, dtype=torch.float32, non_blocking=True)
                    p = self.prev_params[name].to(param.device, dtype=torch.float32, non_blocking=True)
                    ewc_loss += (f * (param.float() - p).pow(2)).sum()
                    del f, p
        else:
            if not self._gpu_fisher:
                return ewc_loss
            for name, param in self.model.named_parameters():
                if name in self._gpu_fisher:
                    ewc_loss += (
                        self._gpu_fisher[name].float() * (param.float() - self._gpu_prev[name].float()).pow(2)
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
# O-LoRA: orthogonal subspace continual learning (Wang et al., EMNLP 2023)
# ---------------------------------------------------------------------------

class OLoRATrainer(LoRATrainer):
    """O-LoRA: constrain new LoRA updates to be orthogonal to previous tasks.

    After each stage, the current LoRA A matrices are saved. During training,
    a penalty pushes the new adapter's row space to be orthogonal to all
    previously saved A matrices, preventing interference.

    Memory: ~220MB per task on 27B (just the A matrices, rank × d_in per module).
    """

    def __init__(self, *args, ortho_lambda: float = 1.0,
                 prev_lora_A: dict[str, list[torch.Tensor]] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._ortho_lambda = ortho_lambda
        self._prev_lora_A: dict[str, list[torch.Tensor]] = prev_lora_A or {}

    def compute_loss(self, batch: dict) -> torch.Tensor:
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "labels": batch["labels"],
        }
        if "token_type_ids" in batch:
            model_kwargs["token_type_ids"] = batch["token_type_ids"]
        outputs = self.model(**model_kwargs)

        ortho_loss = torch.tensor(0.0, device=self.device)
        if self._prev_lora_A:
            for name, param in self.model.named_parameters():
                if "lora_A" in name and param.requires_grad:
                    key = name.replace(".lora_A.default.weight", "").replace(".lora_A.weight", "")
                    if key in self._prev_lora_A:
                        for prev_A in self._prev_lora_A[key]:
                            prev_A_dev = prev_A.to(param.device)
                            ortho_loss += torch.abs(param @ prev_A_dev.T).sum()

        if ortho_loss.item() > 0:
            self._extra_metrics["ortho"] = ortho_loss.item()

        return outputs.loss + self._ortho_lambda * ortho_loss

    def save_lora_A(self):
        """Save current LoRA A matrices for orthogonality constraint in future stages."""
        for name, param in self.model.named_parameters():
            if "lora_A" in name and param.requires_grad:
                key = name.replace(".lora_A.default.weight", "").replace(".lora_A.weight", "")
                if key not in self._prev_lora_A:
                    self._prev_lora_A[key] = []
                self._prev_lora_A[key].append(param.data.detach().cpu().clone())

    def get_prev_lora_A(self) -> dict[str, list[torch.Tensor]]:
        """Return saved A matrices for passing to a new OLoRATrainer after merge."""
        return self._prev_lora_A


# ---------------------------------------------------------------------------
# OPLoRA: Orthogonal Projection LoRA (Xiong & Xie, arXiv 2025)
# ---------------------------------------------------------------------------

class OPLoRATrainer(LoRATrainer):
    """OPLoRA: constrain LoRA updates to orthogonal complement of top-k SVD subspace.

    For each frozen weight W_0, computes truncated SVD to get top-k left (U_k)
    and right (V_k) singular vectors.  After every optimizer step, projects:
        lora_A ← lora_A @ (I - V_k V_k^T)
        lora_B ← (I - U_k U_k^T) @ lora_B
    This provably preserves the top-k singular triples of W_0, preventing
    interference with dominant pretrained representations.

    Reference: arXiv:2510.13003
    """

    def __init__(self, *args, projection_rank: int = 128, **kwargs):
        self._proj_rank = projection_rank
        super().__init__(*args, **kwargs)
        self._projections: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._compute_projections()
        with torch.no_grad():
            self._project_lora_weights()

    def _compute_projections(self):
        """Compute truncated SVD of each LoRA-targeted frozen weight matrix."""
        for name, module in self.model.named_modules():
            if not (hasattr(module, "lora_A") and hasattr(module, "get_base_layer")):
                continue
            base = module.get_base_layer()
            if not hasattr(base, "weight"):
                continue
            W = base.weight.data.float()
            k = min(self._proj_rank, min(W.shape) - 1)
            U, _S, V = torch.svd_lowrank(W, q=k)
            self._projections[name] = (
                U.to(dtype=torch.bfloat16, device=W.device),
                V.to(dtype=torch.bfloat16, device=W.device),
            )
        mem_mb = sum(u.numel() * 2 + v.numel() * 2 for u, v in self._projections.values()) / 1e6
        print(f"  OPLoRA: SVD projections for {len(self._projections)} modules "
              f"(k={self._proj_rank}, {mem_mb:.0f} MB)")

    def on_step(self):
        self.optimizer.step()
        self._project_lora_weights()

    @torch.no_grad()
    def _project_lora_weights(self):
        """Project LoRA A/B into orthogonal complement of top-k subspace."""
        for name, module in self.model.named_modules():
            if name not in self._projections:
                continue
            U_k, V_k = self._projections[name]
            for ak in module.lora_A:
                A = module.lora_A[ak].weight
                Vk = V_k.to(dtype=A.dtype)
                A.data -= (A.data @ Vk) @ Vk.T
            for bk in module.lora_B:
                B = module.lora_B[bk].weight
                Uk = U_k.to(dtype=B.dtype)
                B.data -= Uk @ (Uk.T @ B.data)


# ---------------------------------------------------------------------------
# InfLoRA: Interference-Free LoRA (Liang & Li, CVPR 2024)
# ---------------------------------------------------------------------------

class InfLoRATrainer(LoRATrainer):
    """InfLoRA: design LoRA's reduction matrix for interference-free updates.

    Instead of random initialization, lora_A (paper's B_t — the dimensionality
    reduction matrix) is designed to span the orthogonal complement of old task
    input representations and then frozen.  Only lora_B (paper's A_t) is learned.

    This ensures weight updates lie in a subspace that doesn't interfere with
    the model's responses to old task inputs.

    Typical workflow (merge-and-expand):
        basis = {}
        for stage in stages:
            trainer = InfLoRATrainer(model, ..., old_input_basis=basis)
            trainer.train_stage(dl, s_cfg)
            trainer.collect_input_basis(dl)
            basis = trainer.get_old_input_basis()
            model = trainer.merge_and_unload()

    Reference: arXiv:2404.00228 (CVPR 2024)
    """

    def __init__(
        self,
        *args,
        old_input_basis: dict[str, torch.Tensor] | None = None,
        n_collect_samples: int = 2048,
        **kwargs,
    ):
        self._old_input_basis = old_input_basis or {}
        self._n_collect_samples = n_collect_samples
        super().__init__(*args, **kwargs)
        self._design_and_freeze_lora_A()
        self.optimizer = self._build_optimizer()

    @staticmethod
    def _clean_name(name: str) -> str:
        """Strip peft wrapper prefix for stable keys across merge cycles."""
        for prefix in ("base_model.model.", "base_model."):
            if name.startswith(prefix):
                return name[len(prefix):]
        return name

    def _design_and_freeze_lora_A(self):
        """Design lora_A to be orthogonal to old task input subspace, then freeze."""
        designed = 0
        for name, module in self.model.named_modules():
            if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
                continue
            clean = self._clean_name(name)
            for ak in module.lora_A:
                A_param = module.lora_A[ak].weight
                r, d_in = A_param.shape

                if clean in self._old_input_basis:
                    old_basis = self._old_input_basis[clean].float()
                    B_new = torch.randn(r, d_in, dtype=torch.float32)
                    B_new = B_new - (B_new @ old_basis.T) @ old_basis
                    Q, _ = torch.linalg.qr(B_new.T)
                    n_cols = min(r, Q.shape[1])
                    A_param.data = Q[:, :n_cols].T.to(dtype=A_param.dtype, device=A_param.device)
                    designed += 1

                A_param.requires_grad = False

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  InfLoRA: designed {designed} modules, {trainable:,} trainable (lora_B only)")

    def collect_input_basis(self, dataloader, n_batches: int = 50):
        """Collect input representations and update old input subspace.

        Registers forward hooks to capture hidden states flowing into each
        LoRA-wrapped layer.  Subsamples to n_collect_samples per module, then
        computes top-r right singular vectors as the basis.
        """
        max_samples = self._n_collect_samples
        buffers: dict[str, tuple[torch.Tensor, int]] = {}
        hooks = []

        for name, module in self.model.named_modules():
            if not (hasattr(module, "lora_A") and hasattr(module, "get_base_layer")):
                continue
            base = module.get_base_layer()
            if not hasattr(base, "weight"):
                continue
            clean = self._clean_name(name)
            d_in = base.weight.shape[1]
            buffers[clean] = (torch.zeros(max_samples, d_in), 0)

            def _make_hook(cname, dim):
                def hook_fn(_mod, inp, _out):
                    h = inp[0].detach().float().reshape(-1, dim)
                    buf, cnt = buffers[cname]
                    remaining = max_samples - cnt
                    if remaining <= 0:
                        return
                    n_add = min(h.shape[0], remaining)
                    if h.shape[0] > n_add:
                        idx = torch.randperm(h.shape[0])[:n_add]
                        h = h[idx]
                    buf[cnt : cnt + n_add] = h[:n_add].cpu()
                    buffers[cname] = (buf, cnt + n_add)
                return hook_fn

            hooks.append(module.register_forward_hook(_make_hook(clean, d_in)))

        self.model.eval()
        n = 0
        for batch in tqdm(dataloader, desc="Collecting input basis", total=n_batches):
            if n >= n_batches:
                break
            batch_dev = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                kw = {
                    "input_ids": batch_dev["input_ids"],
                    "attention_mask": batch_dev["attention_mask"],
                }
                if "token_type_ids" in batch_dev:
                    kw["token_type_ids"] = batch_dev["token_type_ids"]
                self.model(**kw)
            n += 1
            if all(cnt >= max_samples for _, cnt in buffers.values()):
                break

        for h in hooks:
            h.remove()

        r = self.config.training.lora_rank
        for cname, (buf, cnt) in buffers.items():
            if cnt < r:
                continue
            H = buf[:cnt]
            q = min(r, cnt - 1)
            _, _, V = torch.svd_lowrank(H, q=q)
            new_dirs = V.T

            if cname in self._old_input_basis:
                combined = torch.cat([self._old_input_basis[cname], new_dirs], dim=0)
                Q, _ = torch.linalg.qr(combined.T)
                n_dirs = min(combined.shape[0], Q.shape[1])
                self._old_input_basis[cname] = Q[:, :n_dirs].T
            else:
                self._old_input_basis[cname] = new_dirs

        del buffers
        total_dirs = sum(v.shape[0] for v in self._old_input_basis.values())
        print(f"  InfLoRA: accumulated {total_dirs} basis vectors "
              f"across {len(self._old_input_basis)} modules")

    def get_old_input_basis(self) -> dict[str, torch.Tensor]:
        """Return accumulated input basis for passing to next stage's trainer."""
        return self._old_input_basis


# ---------------------------------------------------------------------------
# SGN + LoRA: mask adapter updates using SAE feature classification
# ---------------------------------------------------------------------------

class SGNLoRATrainer(LoRATrainer):
    """LoRA with SGN-style update masking on adapter weights.

    Maps SAE feature importance to LoRA B-matrix rows (output dimensions).
    Crystallized dimensions get their adapter updates scaled down.
    """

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
# EWC + LoRA (naive): Fisher penalty on adapter parameters only
# ---------------------------------------------------------------------------

class EWCLoRATrainer(LoRATrainer):
    """Naive EWC+LoRA: Fisher over adapter params only (coarse, baseline)."""

    def __init__(self, *args, ewc_lambda: float | None = None,
                 fisher_dtype: torch.dtype = torch.bfloat16, **kwargs):
        super().__init__(*args, **kwargs)
        self.fisher: dict[str, torch.Tensor] = {}
        self.prev_params: dict[str, torch.Tensor] = {}
        self._n_stages_accumulated: int = 0
        self._fisher_dtype = fisher_dtype
        self._ewc_lambda = ewc_lambda

    def compute_loss(self, batch: dict) -> torch.Tensor:
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "labels": batch["labels"],
        }
        if "token_type_ids" in batch:
            model_kwargs["token_type_ids"] = batch["token_type_ids"]
        outputs = self.model(**model_kwargs)
        ewc_loss = self._compute_ewc_loss()
        self._extra_metrics["ewc"] = ewc_loss.item()
        return outputs.loss + ewc_loss

    def compute_fisher(self, dataloader, n_batches: int = 200, decay_factor: float = 1.0):
        """Compute Fisher over LoRA adapter params only."""
        new_fisher: dict[str, torch.Tensor] = {}
        self.model.eval()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_fisher[name] = torch.zeros(param.shape, device=param.device, dtype=torch.float32)

        count = 0
        for batch in dataloader:
            if count >= n_batches:
                break
            batch = {k: v.to(self.device) for k, v in batch.items()}
            self.model.zero_grad()
            model_kwargs = {
                "input_ids": batch["input_ids"],
                "attention_mask": batch["attention_mask"],
                "labels": batch["labels"],
            }
            if "token_type_ids" in batch:
                model_kwargs["token_type_ids"] = batch["token_type_ids"]
            outputs = self.model(**model_kwargs)
            outputs.loss.backward()
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    new_fisher[name] += param.grad.data.float().pow(2)
            count += 1

        store_dtype = self._fisher_dtype
        for name in new_fisher:
            new_fisher[name] /= max(count, 1)

        for name, param in self.model.named_parameters():
            if name in new_fisher:
                if name in self.fisher:
                    self.fisher[name] = (
                        decay_factor * self.fisher[name].to(param.device, dtype=torch.float32)
                        + new_fisher[name]
                    ).to(store_dtype).cpu()
                else:
                    self.fisher[name] = new_fisher[name].to(store_dtype).cpu()
                self.prev_params[name] = param.data.to(store_dtype).cpu()

        self._n_stages_accumulated += 1
        fisher_mb = sum(v.numel() * v.element_size() for v in self.fisher.values()) / 1e6
        print(f"  EWC-LoRA Fisher: {self._n_stages_accumulated} stages, {fisher_mb:.1f} MB")

    def _compute_ewc_loss(self) -> torch.Tensor:
        ewc_loss = torch.tensor(0.0, device=self.device)
        if not self.fisher:
            return ewc_loss
        lam = self._ewc_lambda or self.config.training.ewc_lambda
        for name, param in self.model.named_parameters():
            if name in self.fisher:
                f = self.fisher[name].to(param.device, dtype=torch.float32)
                p = self.prev_params[name].to(param.device, dtype=torch.float32)
                ewc_loss += (f * (param.float() - p).pow(2)).sum()
                del f, p
        return ewc_loss * lam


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
        model_kwargs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "labels": batch["labels"],
        }
        if "token_type_ids" in batch:
            model_kwargs["token_type_ids"] = batch["token_type_ids"]
        outputs = self.model(**model_kwargs)
        if self._reference_model is None:
            return outputs.loss

        ref_kwargs = {k: v for k, v in model_kwargs.items() if k != "labels"}
        with torch.no_grad():
            ref_outputs = self._reference_model(**ref_kwargs)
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
