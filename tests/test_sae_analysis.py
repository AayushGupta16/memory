"""Tests for SAE analysis pipeline.

Unit tests use synthetic data to verify logic.
The integration test (marked slow) loads real model + SAE.

Run fast tests:   uv run python -m pytest tests/test_sae_analysis.py -v -k "not slow"
Run all tests:    uv run python -m pytest tests/test_sae_analysis.py -v
"""

import numpy as np
import pytest

from sgn.config import PlasticityConfig
from sgn.sae_analysis import FeatureClass, FeatureClassification, classify_features


class TestClassifyFeatures:
    """Test contrastive classification logic with synthetic activation data."""

    def _make_activations(self, n_features: int = 1000):
        """Create synthetic activations where some features are stage-specific."""
        rng = np.random.default_rng(42)

        stage_act = rng.exponential(0.1, n_features).astype(np.float32)
        ref_act = rng.exponential(0.1, n_features).astype(np.float32)

        # Make first 100 features strongly stage-specific (plastic candidates)
        stage_act[:100] = rng.exponential(1.0, 100)
        ref_act[:100] = rng.exponential(0.01, 100)

        # Make next 100 features strongly reference-specific (crystallized candidates)
        stage_act[100:200] = rng.exponential(0.01, 100)
        ref_act[100:200] = rng.exponential(1.0, 100)

        return stage_act, ref_act

    def test_basic_classification(self):
        config = PlasticityConfig()
        stage_act, ref_act = self._make_activations()

        result = classify_features(stage_act, ref_act, config)

        assert isinstance(result, FeatureClassification)
        assert len(result.contrastive_scores) == 1000
        assert len(result.plastic_indices) > 0
        assert len(result.crystallized_indices) > 0
        assert len(result.shared_indices) > 0

        total = len(result.plastic_indices) + len(result.crystallized_indices) + len(result.shared_indices)
        assert total == 1000

    def test_stage_specific_features_classified_as_plastic(self):
        config = PlasticityConfig(plastic_percentile=90.0, crystallized_percentile=10.0)
        stage_act, ref_act = self._make_activations()

        result = classify_features(stage_act, ref_act, config)

        plastic_set = set(result.plastic_indices)
        stage_specific_in_plastic = len(plastic_set & set(range(100)))
        assert stage_specific_in_plastic > 50, (
            f"Expected most of first 100 features to be plastic, got {stage_specific_in_plastic}"
        )

    def test_reference_specific_features_classified_as_crystallized(self):
        config = PlasticityConfig(plastic_percentile=90.0, crystallized_percentile=10.0)
        stage_act, ref_act = self._make_activations()

        result = classify_features(stage_act, ref_act, config)

        crystallized_set = set(result.crystallized_indices)
        ref_specific_in_crystallized = len(crystallized_set & set(range(100, 200)))
        assert ref_specific_in_crystallized > 50, (
            f"Expected most of features 100-200 to be crystallized, got {ref_specific_in_crystallized}"
        )

    def test_previously_crystallized_stays_crystallized(self):
        config = PlasticityConfig()
        stage_act, ref_act = self._make_activations()

        # Force features 0-9 (stage-specific) to be previously crystallized
        previously_crystallized = set(range(10))
        result = classify_features(stage_act, ref_act, config, previously_crystallized=previously_crystallized)

        crystallized_set = set(result.crystallized_indices)
        for idx in previously_crystallized:
            assert idx in crystallized_set, f"Feature {idx} should remain crystallized"

        plastic_set = set(result.plastic_indices)
        for idx in previously_crystallized:
            assert idx not in plastic_set, f"Feature {idx} should not be plastic"

    def test_contrastive_scores_range(self):
        config = PlasticityConfig()
        stage_act, ref_act = self._make_activations()

        result = classify_features(stage_act, ref_act, config)

        # Scores should be in [0, 1] range (ratio)
        active = (stage_act + ref_act) > 1e-8
        assert result.contrastive_scores[active].min() >= 0.0
        assert result.contrastive_scores[active].max() <= 1.0


class TestLoadSAE:
    @pytest.mark.slow
    def test_load_gemma_scope_sae(self):
        from sgn.sae_analysis import load_sae, get_sae_hook_layer

        sae = load_sae(device="cpu")
        assert sae.cfg.d_in == 2304
        assert sae.cfg.d_sae == 16384

        layer = get_sae_hook_layer(sae)
        assert layer == 20
