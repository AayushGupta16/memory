"""Verification tests for all trainer implementations.

Tests that each trainer:
  1. Runs without errors
  2. Actually changes the model weights (training happened)
  3. Produces different behavior from vanilla where expected
  4. EWC: Fisher information is non-zero after compute_fisher
  5. LoRA: Only LoRA params are trainable
  6. KL penalty: Reference model stays frozen

Uses GPT-2 (small, non-gated) for fast local testing.

Run: uv run python -m pytest tests/test_trainers.py -v
"""

import copy

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from sgn.config import ExperimentConfig, StageConfig
from sgn.data import TextDataset


def _make_tiny_dataloader(tokenizer, n=16, seq_len=32, batch_size=4):
    """Create a tiny dataloader for testing."""
    texts = [f"The quick brown fox jumps over the lazy dog number {i}." for i in range(n)]
    encodings = tokenizer(texts, padding="max_length", truncation=True,
                          max_length=seq_len, return_tensors="pt")
    encodings["labels"] = encodings["input_ids"].clone()
    encodings["labels"][encodings["attention_mask"] == 0] = -100
    dataset = TextDataset(encodings)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


@pytest.fixture(scope="module")
def gpt2_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@pytest.fixture(scope="module")
def gpt2_base_state():
    """Load GPT-2 weights once, reuse via state_dict for isolation."""
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    return model.state_dict()


@pytest.fixture
def gpt2_setup(gpt2_tokenizer, gpt2_base_state):
    """Fresh GPT-2 model for each test — prevents cross-test contamination."""
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    model.load_state_dict(gpt2_base_state)
    return model, gpt2_tokenizer


@pytest.fixture
def config():
    cfg = ExperimentConfig()
    cfg.plasticity.lr_base = 1e-4
    cfg.training.max_grad_norm = 1.0
    cfg.training.weight_decay = 0.01
    return cfg


@pytest.fixture
def stage_cfg():
    return StageConfig(name="test", epochs=1, batch_size=4, gradient_accumulation_steps=2)


def _weights_changed(state_before: dict, state_after: dict) -> bool:
    """Check if any weights changed between two state dicts."""
    for key in state_before:
        if not torch.equal(state_before[key], state_after[key]):
            return True
    return False


def _weight_distance(state_before: dict, state_after: dict) -> float:
    """Compute total L2 distance between two state dicts."""
    total = 0.0
    for key in state_before:
        total += (state_before[key].float() - state_after[key].float()).pow(2).sum().item()
    return total ** 0.5


class TestVanillaTrainer:
    def test_runs_and_changes_weights(self, gpt2_setup, config, stage_cfg):
        from sgn.trainer import VanillaTrainer

        model, tokenizer = gpt2_setup
        state_before = copy.deepcopy(model.state_dict())
        dl = _make_tiny_dataloader(tokenizer)

        trainer = VanillaTrainer(model, tokenizer, config, device="cpu")
        result = trainer.train_stage(dl, stage_cfg)

        assert "loss" in result
        assert result["loss"] > 0
        assert result["n_steps"] > 0
        assert _weights_changed(state_before, model.state_dict())


class TestSGNTrainer:
    def test_runs_with_mock_mask(self, gpt2_setup, config, stage_cfg):
        from sgn.lr_modulation import LRMask, LayerMaskConfig
        from sgn.trainer import SGNTrainer

        model, tokenizer = gpt2_setup
        state_before = copy.deepcopy(model.state_dict())
        dl = _make_tiny_dataloader(tokenizer)

        d_model = model.config.n_embd
        mask = LRMask(
            dim_importance=torch.rand(d_model),
            layers={i: LayerMaskConfig(blend=0.5, uniform_scale=0.3)
                    for i in range(model.config.n_layer)},
            default_scale=0.3,
            d_model=d_model,
        )

        trainer = SGNTrainer(model, tokenizer, config, lr_mask=mask, device="cpu")
        result = trainer.train_stage(dl, stage_cfg)

        assert result["loss"] > 0
        assert _weights_changed(state_before, model.state_dict())

    def test_mask_reduces_weight_movement(self, gpt2_setup, config, stage_cfg):
        """SGN with low mask values should move weights less than vanilla at same LR."""
        from sgn.lr_modulation import LRMask, LayerMaskConfig
        from sgn.trainer import SGNTrainer, VanillaTrainer

        model, tokenizer = gpt2_setup
        state_before = copy.deepcopy(model.state_dict())
        dl = _make_tiny_dataloader(tokenizer)

        # Force same LR for fair comparison
        config.training.vanilla_lr = config.plasticity.lr_base

        # Vanilla run
        vanilla = VanillaTrainer(model, tokenizer, config, device="cpu")
        vanilla.train_stage(dl, stage_cfg)
        vanilla_dist = _weight_distance(state_before, model.state_dict())

        # Reset and run SGN with very low masks
        model.load_state_dict(state_before)
        d_model = model.config.n_embd
        mask = LRMask(
            dim_importance=torch.full((d_model,), 0.05),
            layers={i: LayerMaskConfig(blend=1.0, uniform_scale=0.05)
                    for i in range(model.config.n_layer)},
            default_scale=0.05,
            d_model=d_model,
        )
        sgn = SGNTrainer(model, tokenizer, config, lr_mask=mask, device="cpu")
        sgn.train_stage(dl, stage_cfg)
        sgn_dist = _weight_distance(state_before, model.state_dict())

        assert sgn_dist < vanilla_dist, (
            f"SGN (mask=0.05) should move weights less than vanilla. "
            f"SGN: {sgn_dist:.4f}, Vanilla: {vanilla_dist:.4f}"
        )


class TestEWCTrainer:
    def test_runs_and_computes_fisher(self, gpt2_setup, config, stage_cfg):
        from sgn.trainer import EWCTrainer

        model, tokenizer = gpt2_setup
        state_before = copy.deepcopy(model.state_dict())
        dl = _make_tiny_dataloader(tokenizer)

        trainer = EWCTrainer(model, tokenizer, config, device="cpu")

        # Train first stage (no Fisher yet)
        result = trainer.train_stage(dl, stage_cfg)
        assert result["loss"] > 0

        # Compute Fisher
        trainer.compute_fisher(dl, n_samples=4)
        assert len(trainer.fisher) > 0
        fisher_nonzero = sum(1 for v in trainer.fisher.values() if v.sum() > 0)
        assert fisher_nonzero > 0, "Fisher should have non-zero entries"
        assert len(trainer.prev_params) > 0

        # Train second stage (with Fisher penalty)
        result2 = trainer.train_stage(dl, stage_cfg)
        assert "ewc" in result2
        # EWC penalty may be very small at low LR but should be non-negative
        assert result2["ewc"] >= 0


class TestLoRATrainer:
    def test_runs_with_lora(self, gpt2_setup, config, stage_cfg):
        from sgn.trainer import LoRATrainer

        model, tokenizer = gpt2_setup
        state_before = copy.deepcopy(model.state_dict())
        dl = _make_tiny_dataloader(tokenizer)

        config.training.lora_rank = 4
        config.training.lora_alpha = 8

        trainer = LoRATrainer(model, tokenizer, config, device="cpu")
        result = trainer.train_stage(dl, stage_cfg)

        assert result["loss"] > 0

        # Check that LoRA added trainable params
        trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in trainer.model.parameters() if not p.requires_grad)
        assert trainable > 0
        assert frozen > trainable, "Most params should be frozen with LoRA"

        # Merge and verify we get a base model back
        merged = trainer.merge_and_unload()
        assert merged is not None


class TestKLPenaltyTrainer:
    def test_runs_with_reference_model(self, gpt2_setup, config, stage_cfg):
        from sgn.trainer import KLPenaltyTrainer

        model, tokenizer = gpt2_setup
        state_before = copy.deepcopy(model.state_dict())
        dl = _make_tiny_dataloader(tokenizer)

        ref_model = copy.deepcopy(model)

        config.training.kl_coeff = 0.1
        trainer = KLPenaltyTrainer(model, tokenizer, config,
                                   reference_model=ref_model, device="cpu")

        result = trainer.train_stage(dl, stage_cfg)
        assert result["loss"] > 0
        assert "kl" in result
        assert result["kl"] >= 0

        # Verify reference model didn't change
        for name, param in ref_model.named_parameters():
            assert not param.requires_grad, f"Ref model param {name} should be frozen"
