from __future__ import annotations

import json

import pytest

from examples.neurosymbolic_predicate_template import (
    EnemyNearbyPredicateTemplate,
)


@pytest.mark.parametrize(
    ("probability", "truth", "confidence"),
    [
        (0.91, "true", 0.91),
        (0.09, "false", 0.91),
        (0.50, "unknown", 0.0),
    ],
)
def test_template_preserves_explicit_epistemic_result(
    probability,
    truth,
    confidence,
):
    predicate = EnemyNearbyPredicateTemplate(
        lambda observation, state: probability,
        model_revision="enemy-nearby-v1",
    )

    result = json.loads(
        predicate.predict_json(
            object(),
            {},
            situation="situation_test",
            sprite="sprite_03",
        )
    )

    assert result["situation"] == "situation_test"
    assert result["atom"] == {
        "arguments": ["sprite_03"],
        "confidence": confidence,
        "evidence": "learned:enemy-nearby-v1",
        "predicate": "example_enemy_nearby",
        "source_path": "model.example_enemy_nearby",
        "truth": truth,
    }


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan")])
def test_template_rejects_invalid_model_scores(probability):
    predicate = EnemyNearbyPredicateTemplate(
        lambda observation, state: probability,
        model_revision="enemy-nearby-v1",
    )

    with pytest.raises(ValueError, match="finite probability"):
        predicate.predict(
            object(),
            {},
            situation="situation_test",
            sprite="sprite_03",
        )
