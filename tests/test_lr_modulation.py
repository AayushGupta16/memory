"""Tests for LR mask construction."""

import numpy as np
import pytest
import torch

from sgn.config import PlasticityConfig
from sgn.lr_modulation import compute_feature_importance, compute_dimension_importance
from sgn.sae_analysis import FeatureClassification


def _make_classification(n_features=1000, n_plastic=100, n_crystallized=100):
    return FeatureClassification(
        feature_classes=np.array(["shared"] * n_features),
        contrastive_scores=np.random.rand(n_features).astype(np.float32),
        stage_activations=np.random.rand(n_features).astype(np.float32),
        reference_activations=np.random.rand(n_features).astype(np.float32),
        plastic_indices=np.arange(n_plastic),
        crystallized_indices=np.arange(n_plastic, n_plastic + n_crystallized),
        shared_indices=np.arange(n_plastic + n_crystallized, n_features),
    )


class TestFeatureImportance:
    def test_correct_assignment(self):
        config = PlasticityConfig(lr_plastic=1.0, lr_crystallized=0.01, lr_shared=0.1)
        clf = _make_classification()
        importance = compute_feature_importance(clf, config)

        assert importance.shape == (1000,)
        assert np.all(importance[:100] == 1.0)
        assert np.all(importance[100:200] == 0.01)
        assert np.all(importance[200:] == 0.1)

    def test_range(self):
        config = PlasticityConfig()
        clf = _make_classification()
        importance = compute_feature_importance(clf, config)

        assert importance.min() >= config.lr_crystallized - 1e-6
        assert importance.max() <= config.lr_plastic + 1e-6


class TestDimensionImportance:
    def test_shape_and_range(self):
        config = PlasticityConfig(lr_plastic=1.0, lr_crystallized=0.01, lr_shared=0.1)
        clf = _make_classification(n_features=100, n_plastic=10, n_crystallized=10)
        importance = compute_feature_importance(clf, config)

        # Create a fake SAE with matching dimensions
        class FakeSAE:
            class W_dec:
                pass
        fake_sae = FakeSAE()
        fake_sae.W_dec = torch.randn(100, 64)

        dim_imp = compute_dimension_importance(fake_sae, importance, device="cpu")

        assert dim_imp.shape == (64,)
        assert dim_imp.min() >= 0.01
        assert dim_imp.max() <= 1.0
