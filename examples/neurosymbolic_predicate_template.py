"""Template Python inference boundary for a learned neuro-symbolic predicate.

This file is intentionally independent of the live Zelda worker. Copy the
class into a project module, replace the injected ``scorer`` with real model
inference, then expose ``predict_json`` through the worker RPC boundary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import math
from typing import Any


@dataclass(frozen=True)
class NeuralPredicateEvidence:
    """One auditable learned atom ready for the Prolog template."""

    situation: str
    sprite: str
    truth: str
    confidence: float
    source_path: str
    model_revision: str

    def to_dict(self) -> dict[str, Any]:
        """Return the standard situation-plus-ground-atom envelope."""

        return {
            "situation": self.situation,
            "atom": {
                "predicate": "example_enemy_nearby",
                "arguments": [self.sprite],
                "truth": self.truth,
                "confidence": self.confidence,
                "source_path": self.source_path,
                "evidence": f"learned:{self.model_revision}",
            },
        }

    def to_json(self) -> str:
        """Serialize the evidence for a Python/Prolog message boundary."""

        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True)


class EnemyNearbyPredicateTemplate:
    """Adapt a probability scorer into explicit true/false/unknown evidence.

    ``scorer`` is the only model-specific hook. It receives the observation
    (for example an RGB array) and the current semantic state. It must return a
    finite probability in ``[0, 1]`` for the proposition that ``sprite`` is a
    nearby enemy.
    """

    def __init__(
        self,
        scorer: Callable[[Any, Mapping[str, Any]], float],
        *,
        model_revision: str,
        false_threshold: float = 0.2,
        true_threshold: float = 0.8,
    ) -> None:
        if not model_revision or ":" in model_revision:
            raise ValueError("model_revision must be non-empty and contain no ':'")
        if not 0.0 <= false_threshold < true_threshold <= 1.0:
            raise ValueError(
                "thresholds must satisfy 0 <= false_threshold "
                "< true_threshold <= 1"
            )
        self._scorer = scorer
        self.model_revision = model_revision
        self.false_threshold = float(false_threshold)
        self.true_threshold = float(true_threshold)

    def predict(
        self,
        observation: Any,
        semantic_state: Mapping[str, Any],
        *,
        situation: str,
        sprite: str,
    ) -> NeuralPredicateEvidence:
        """Run one inference without mutating the emulator or logical state."""

        probability = float(self._scorer(observation, semantic_state))
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("scorer must return a finite probability in [0, 1]")

        if probability >= self.true_threshold:
            truth = "true"
            confidence = probability
        elif probability <= self.false_threshold:
            truth = "false"
            confidence = 1.0 - probability
        else:
            truth = "unknown"
            confidence = abs(2.0 * probability - 1.0)

        return NeuralPredicateEvidence(
            situation=situation,
            sprite=sprite,
            truth=truth,
            confidence=confidence,
            source_path="model.example_enemy_nearby",
            model_revision=self.model_revision,
        )

    def predict_json(
        self,
        observation: Any,
        semantic_state: Mapping[str, Any],
        *,
        situation: str,
        sprite: str,
    ) -> str:
        """Run one inference and return the Prolog-facing JSON record."""

        return self.predict(
            observation,
            semantic_state,
            situation=situation,
            sprite=sprite,
        ).to_json()
