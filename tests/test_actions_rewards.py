import pytest

from zelda_env.actions import (
    NOOP_ACTION,
    buttons_for_action,
    combination_action_table,
    normalize_buttons,
    normalize_control_buttons,
)
from zelda_env.rewards import default_progress_reward


def test_buttons_for_action_uses_logical_buttons():
    assert NOOP_ACTION.name == "NOOP"
    assert NOOP_ACTION.buttons == frozenset()
    assert buttons_for_action(0) == frozenset()
    assert buttons_for_action(9) == frozenset({"UP", "A"})


def test_complete_combination_table_supports_diagonal_and_multiple_buttons():
    actions = combination_action_table(("a", "b"))
    button_sets = {action.buttons for action in actions}

    assert len(actions) == 36
    assert frozenset({"UP", "LEFT", "A", "B"}) in button_sets
    assert len({action.name for action in actions}) == len(actions)
    assert normalize_buttons(["up", "A"]) == frozenset({"UP", "A"})
    assert normalize_control_buttons(["noop"]) == frozenset()
    assert normalize_control_buttons([]) == frozenset()

    with pytest.raises(ValueError, match="UP and DOWN"):
        normalize_buttons(["up", "down"])
    with pytest.raises(ValueError, match="NOOP cannot be combined"):
        normalize_control_buttons(["noop", "a"])
    with pytest.raises(ValueError, match="modifiers"):
        combination_action_table(("up", "a"))


def test_default_progress_reward_uses_generic_state_paths():
    prev = {"state": {"world": {"is_indoor": 0, "map_id": 0, "room": 1}, "player": {"health": {"current": 16}}}}
    info = {"state": {"world": {"is_indoor": 0, "map_id": 0, "room": 2}, "player": {"health": {"current": 8}}}}

    reward, terms = default_progress_reward(prev, info, 0)

    assert terms["new_room"] > 0
    assert terms["damage"] < 0
    assert reward < terms["new_room"]
