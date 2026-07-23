from __future__ import annotations

from pathlib import Path

import pytest

from neurosymbolic.bridge import ZeldaLogicInterface
from zelda_env.paths import PROJECT_ROOT


SAVE_STATES = tuple(sorted((PROJECT_ROOT / "save_states").glob("*.state")))


@pytest.mark.parametrize("state_path", SAVE_STATES, ids=lambda path: path.name)
def test_every_preserved_save_state_satisfies_schema_and_grounding(state_path: Path):
    """Prevent new predicates from accidentally becoming stage-specific."""

    bridge = ZeldaLogicInterface(
        {
            "state_path": str(state_path),
            "history_limit": 2,
            "include_raw": True,
        }
    )
    try:
        bridge.reset_json()
        interpretation = bridge.env.interpretation()
        predicates = {atom.predicate for atom in interpretation.atoms}

        assert interpretation.domain
        assert interpretation.atoms
        assert {
            "schema_value",
            "player_health",
            "room_object",
            "sprite",
            "raw_entity_value",
            "primitive_action",
        } <= predicates
    finally:
        bridge.close()
