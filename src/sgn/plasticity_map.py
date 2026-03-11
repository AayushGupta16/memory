"""Persistent plasticity map across pipeline stages.

Maintains and updates the classification of SAE features across the
full post-training pipeline. After each stage, newly-learned features
are added to the crystallized set for subsequent stages.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .sae_analysis import FeatureClass, FeatureClassification


@dataclass
class StageRecord:
    """Record of what a single stage classified and modified."""

    stage_name: str
    plastic_indices: list[int]
    crystallized_indices: list[int]
    shared_indices: list[int]
    contrastive_scores: list[float] | None = None


@dataclass
class PlasticityMap:
    """Persistent map tracking feature classifications across all stages.

    The key invariant: features crystallized by any previous stage remain
    crystallized in all subsequent stages. The crystallized set only grows.
    """

    n_features: int
    stage_history: list[StageRecord] = field(default_factory=list)
    _crystallized_set: set[int] = field(default_factory=set)

    @property
    def crystallized_features(self) -> set[int]:
        return self._crystallized_set.copy()

    @property
    def n_stages_completed(self) -> int:
        return len(self.stage_history)

    def get_crystallized_for_next_stage(self) -> set[int]:
        """Return the full set of features that should be crystallized for the next stage."""
        return self._crystallized_set.copy()

    def update_after_stage(self, stage_name: str, classification: FeatureClassification) -> None:
        """Update the map after completing a stage.

        Plastic features from this stage become crystallized for future stages
        (they represent newly-learned capabilities that should be preserved).
        """
        record = StageRecord(
            stage_name=stage_name,
            plastic_indices=classification.plastic_indices.tolist(),
            crystallized_indices=classification.crystallized_indices.tolist(),
            shared_indices=classification.shared_indices.tolist(),
            contrastive_scores=classification.contrastive_scores.tolist(),
        )
        self.stage_history.append(record)

        self._crystallized_set.update(classification.plastic_indices.tolist())
        self._crystallized_set.update(classification.crystallized_indices.tolist())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "n_features": self.n_features,
            "crystallized_set": sorted(self._crystallized_set),
            "stage_history": [
                {
                    "stage_name": r.stage_name,
                    "plastic_indices": r.plastic_indices,
                    "crystallized_indices": r.crystallized_indices,
                    "shared_indices": r.shared_indices,
                }
                for r in self.stage_history
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> PlasticityMap:
        with open(path) as f:
            data = json.load(f)

        pm = cls(n_features=data["n_features"])
        pm._crystallized_set = set(data["crystallized_set"])
        for record in data["stage_history"]:
            pm.stage_history.append(StageRecord(**record))
        return pm
