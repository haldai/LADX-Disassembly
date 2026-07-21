"""Logical action definitions shared across supported Zelda games."""

from __future__ import annotations

from dataclasses import dataclass


VALID_BUTTONS = frozenset({"UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT"})


ButtonSet = frozenset[str]


@dataclass(frozen=True)
class ActionSpec:
    """A stable logical action mapped to one or more platform buttons."""

    name: str
    buttons: ButtonSet


DEFAULT_ACTIONS: tuple[ActionSpec, ...] = (
    ActionSpec("NOOP", frozenset()),
    ActionSpec("UP", frozenset({"UP"})),
    ActionSpec("DOWN", frozenset({"DOWN"})),
    ActionSpec("LEFT", frozenset({"LEFT"})),
    ActionSpec("RIGHT", frozenset({"RIGHT"})),
    ActionSpec("A", frozenset({"A"})),
    ActionSpec("B", frozenset({"B"})),
    ActionSpec("START", frozenset({"START"})),
    ActionSpec("SELECT", frozenset({"SELECT"})),
    ActionSpec("UP_A", frozenset({"UP", "A"})),
    ActionSpec("DOWN_A", frozenset({"DOWN", "A"})),
    ActionSpec("LEFT_A", frozenset({"LEFT", "A"})),
    ActionSpec("RIGHT_A", frozenset({"RIGHT", "A"})),
    ActionSpec("UP_B", frozenset({"UP", "B"})),
    ActionSpec("DOWN_B", frozenset({"DOWN", "B"})),
    ActionSpec("LEFT_B", frozenset({"LEFT", "B"})),
    ActionSpec("RIGHT_B", frozenset({"RIGHT", "B"})),
)


def buttons_for_action(action: int, actions: tuple[ActionSpec, ...] = DEFAULT_ACTIONS) -> ButtonSet:
    """Return the logical buttons for a discrete action index."""

    if action < 0 or action >= len(actions):
        raise ValueError(f"Action index out of range: {action}")
    return actions[action].buttons


def define_action_space(actions: tuple[ActionSpec, ...] = DEFAULT_ACTIONS):
    """Validate a logical action table and return its Gymnasium space.

    The integer seen by an agent is the tuple index. Validation catches silent
    experiment changes such as duplicate names, misspelled buttons, and
    impossible opposite-direction combinations before an emulator is started.
    """

    from gymnasium import spaces

    if not actions:
        raise ValueError("The action table must contain at least one action")
    names = [action.name for action in actions]
    if any(not name for name in names):
        raise ValueError("Every action must have a non-empty name")
    if len(names) != len(set(names)):
        raise ValueError("Action names must be unique")
    for action in actions:
        unknown = action.buttons - VALID_BUTTONS
        if unknown:
            raise ValueError(f"Action {action.name!r} has unknown buttons: {sorted(unknown)}")
        if {"UP", "DOWN"} <= action.buttons:
            raise ValueError(f"Action {action.name!r} presses UP and DOWN together")
        if {"LEFT", "RIGHT"} <= action.buttons:
            raise ValueError(f"Action {action.name!r} presses LEFT and RIGHT together")
    return spaces.Discrete(len(actions))
