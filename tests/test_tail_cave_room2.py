from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from zelda_env.actions import NOOP_ACTION
from zelda_env.tasks.tail_cave_room2 import (
    TAIL_CAVE_ROOM2_ACTIONS,
    TailCaveRoom2Env,
)


class ScriptedEnv(gym.Env):
    action_space = spaces.Discrete(10)
    observation_space = spaces.Box(0, 255, shape=(144, 160, 3), dtype=np.uint8)

    def __init__(self, states):
        self.states = states
        self.index = 0

    def reset(self, *, seed=None, options=None):
        del seed, options
        self.index = 0
        return np.zeros(self.observation_space.shape, np.uint8), {"state": self.states[0]}

    def step(self, action):
        del action
        self.index += 1
        state = self.states[min(self.index, len(self.states) - 1)]
        return np.full(self.observation_space.shape, self.index, np.uint8), 99.0, False, False, {"state": state}


def test_action_set_matches_task_contract():
    assert TAIL_CAVE_ROOM2_ACTIONS[0] is NOOP_ACTION
    assert [action.name for action in TAIL_CAVE_ROOM2_ACTIONS] == [
        "NOOP", "UP", "DOWN", "LEFT", "RIGHT", "B",
        "UP_B", "DOWN_B", "LEFT_B", "RIGHT_B",
    ]


def test_reset_validates_state_and_returns_only_resized_pixels():
    env = TailCaveRoom2Env(ScriptedEnv([_state()]))

    observation, info = env.reset()

    assert observation.shape == (64, 64, 3)
    assert observation.dtype == np.uint8
    assert info["task"]["initial_beetle_slots"] == [1, 2]


def test_beetles_are_rewarded_once_and_completion_terminates():
    states = [
        _state(),
        _state(statuses=(2, 5)),
        _state(statuses=(0, 2)),
    ]
    env = TailCaveRoom2Env(ScriptedEnv(states), shaping_scale=0.0)
    env.reset()

    _, reward1, terminated1, _, info1 = env.step(0)
    _, reward2, terminated2, _, info2 = env.step(0)

    assert reward1 == pytest.approx(0.999)
    assert not terminated1
    assert info1["task"]["cleared_beetle_slots"] == [1]
    assert reward2 == pytest.approx(4.999)
    assert terminated2
    assert info2["task"]["outcome"] == "success"


def test_room_departure_has_priority_over_disappearing_beetles():
    env = TailCaveRoom2Env(
        ScriptedEnv([_state(), _state(room=0x17, statuses=(0, 0))]),
        shaping_scale=0.0,
    )
    env.reset()

    _, reward, terminated, truncated, info = env.step(0)

    assert reward == pytest.approx(-2.001)
    assert terminated and not truncated
    assert info["task"]["outcome"] == "room_departure"
    assert info["task"]["cleared_beetle_slots"] == []


def test_damage_is_charged_per_heart_and_timeout_is_not_terminal():
    env = TailCaveRoom2Env(
        ScriptedEnv([_state(), _state(health=16)]),
        max_episode_steps=1,
        shaping_scale=0.0,
    )
    env.reset()

    _, reward, terminated, truncated, info = env.step(0)

    assert reward == pytest.approx(-0.251)
    assert not terminated and truncated
    assert info["task"]["damage_hearts"] == 1.0
    assert info["task"]["outcome"] == "timeout"


def test_invalid_reset_is_rejected():
    env = TailCaveRoom2Env(ScriptedEnv([_state(room=0x17)]))

    with pytest.raises(ValueError, match="expected room"):
        env.reset()


def _state(*, room=0x16, health=24, statuses=(5, 5)):
    entities = [
        _entity(1, statuses[0], 69, 50),
        _entity(2, statuses[1], 118, 55),
    ]
    return {
        "map": {"location": {"map_id": 0, "room": room, "is_indoor": 1}},
        "sprites": {
            "player": {"health": {"current": health, "max": 3}},
            "slots": {f"slot_{entity['slot']:02X}": entity for entity in entities},
            "active": [entity for entity in entities if entity["enabled"]],
        },
    }


def _entity(slot, status, x, y):
    return {
        "slot": slot,
        "type": 0x20,
        "type_name": "ENTITY_HARDHAT_BEETLE",
        "status": status,
        "enabled": status != 0,
        "x": x,
        "y": y,
        "load_order": slot - 1,
    }
