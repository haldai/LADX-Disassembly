from __future__ import annotations

import json

from zelda_env.schema import (
    SCHEMA_NAME,
    SCHEMA_VERSION,
    assert_state_schema,
    empty_ladx_state,
    validate_state_schema,
)


def test_empty_schema_is_complete_fixed_shape_and_json_safe():
    state = empty_ladx_state(backend="test")

    assert state["meta"]["schema_name"] == SCHEMA_NAME
    assert state["meta"]["schema_version"] == SCHEMA_VERSION
    assert state["map"]["location"] is state["world"]
    assert state["sprites"]["player"] is state["player"]
    assert state["sprites"]["player"]["inventory"] is state["inventory"]
    assert len(state["sprites"]["slots"]) == 16
    assert len(state["map"]["room"]["objects_runtime"]) == 0xEF
    assert len(state["map"]["room"]["status_tables"]["overworld"]) == 0x100
    assert len(state["progress"]["dungeons"]["item_flags"]) == 45
    assert len(state["progress"]["collections"]["photos"]) == 12
    assert validate_state_schema(state) == []
    assert_state_schema(state)
    json.dumps(state)


def test_schema_validator_reports_shape_drift():
    state = empty_ladx_state()
    state["inventory"]["items"].pop()

    errors = validate_state_schema(state)

    assert "sprites.player.inventory.items[12]" in errors
