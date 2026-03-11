"""Smoke tests for config loading."""

from pathlib import Path

from sgn.config import ExperimentConfig


def test_load_yaml_config():
    config = ExperimentConfig.from_yaml("configs/gemma2b_6stage.yaml")
    assert config.model.name == "google/gemma-2-2b"
    assert len(config.stages) == 6
    assert config.stages[0].name == "medical"
    assert config.stages[-1].name == "safety"
    assert config.sae.release == "gemma-scope-2b-pt-res-canonical"


def test_default_config():
    config = ExperimentConfig()
    assert config.model.name == "google/gemma-2-2b"
    assert config.plasticity.lr_plastic == 1.0
    assert config.plasticity.lr_crystallized == 0.05
