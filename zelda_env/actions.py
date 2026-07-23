"""Logical action definitions shared across supported Zelda games."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Iterable


VALID_BUTTONS = frozenset({"UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT"})
NOOP_TOKEN = "NOOP"
ACTION_BUTTONS = ("A", "B", "START", "SELECT")


ButtonSet = frozenset[str]
_DIRECTION_CHOICES = (
    frozenset(),
    frozenset({"UP"}),
    frozenset({"DOWN"}),
    frozenset({"LEFT"}),
    frozenset({"RIGHT"}),
    frozenset({"UP", "LEFT"}),
    frozenset({"UP", "RIGHT"}),
    frozenset({"DOWN", "LEFT"}),
    frozenset({"DOWN", "RIGHT"}),
)


@dataclass(frozen=True)
class ActionSpec:
    """A stable logical action mapped to one or more platform buttons."""

    name: str
    buttons: ButtonSet


NOOP_ACTION = ActionSpec(NOOP_TOKEN, frozenset())


DEFAULT_ACTIONS: tuple[ActionSpec, ...] = (
    NOOP_ACTION,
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


def normalize_buttons(buttons: Iterable[str]) -> ButtonSet:
    """Normalize and validate one simultaneous controller-button set.

    This is shared by discrete action tables and manual control sequences, so
    both surfaces reject unknown buttons and opposing directions consistently.
    """

    if isinstance(buttons, (str, bytes)):
        raise TypeError("buttons must be an iterable of button names, not one string")
    normalized = frozenset(str(button).upper() for button in buttons)
    unknown = normalized - VALID_BUTTONS
    if unknown:
        raise ValueError(f"unknown buttons: {sorted(unknown)}")
    if {"UP", "DOWN"} <= normalized:
        raise ValueError("cannot press UP and DOWN together")
    if {"LEFT", "RIGHT"} <= normalized:
        raise ValueError("cannot press LEFT and RIGHT together")
    return normalized


def normalize_control_buttons(buttons: Iterable[str]) -> ButtonSet:
    """Normalize one manual control set, including explicit ``NOOP``.

    Discrete action tables continue to represent no-operation as an empty
    physical button set. The manual Python/Prolog boundary additionally accepts
    ``["NOOP"]`` as a readable alias for that empty set. NOOP must appear alone.
    """

    if isinstance(buttons, (str, bytes)):
        raise TypeError("buttons must be an iterable of button names, not one string")
    requested = frozenset(str(button).upper() for button in buttons)
    if NOOP_TOKEN in requested:
        if len(requested) != 1:
            raise ValueError("NOOP cannot be combined with physical buttons")
        return frozenset()
    return normalize_buttons(requested)


def combination_action_table(
    buttons: Iterable[str] = ("A", "B"),
) -> tuple[ActionSpec, ...]:
    """Return every valid direction plus subset-of-buttons discrete action.

    The default table intentionally remains compact and checkpoint-stable.
    Experiments that need diagonals or simultaneous A/B inputs can opt into
    this generated table when creating :class:`ZeldaEnv`.
    """

    requested = normalize_buttons(buttons)
    directions = requested - frozenset(ACTION_BUTTONS)
    if directions:
        raise ValueError(
            "combination action modifiers cannot contain directions: "
            f"{sorted(directions)}"
        )
    modifiers = tuple(button for button in ACTION_BUTTONS if button in requested)
    result: list[ActionSpec] = []
    for direction, count in product(_DIRECTION_CHOICES, range(len(modifiers) + 1)):
        for held in combinations(modifiers, count):
            pressed = normalize_buttons(direction | frozenset(held))
            name = "NOOP" if not pressed else "_".join(sorted(pressed))
            result.append(ActionSpec(name, pressed))
    return tuple(result)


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
        try:
            normalize_buttons(action.buttons)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid buttons for action {action.name!r}: {exc}") from exc
    return spaces.Discrete(len(actions))
