from __future__ import annotations

from copy import deepcopy

import gymnasium as gym
import numpy as np

from neurosymbolic.grounding import (
    SchemaV3Grounder,
    canonical_schema_state,
    lookup_schema_value,
)
from neurosymbolic.wrapper import NeuroSymbolicEnvWrapper
from zelda_env.actions import DEFAULT_ACTIONS
from zelda_env.schema import empty_ladx_state


def _state() -> dict:
    state = empty_ladx_state(backend="test")
    state["meta"]["frame"] = 17
    state["map"]["location"].update({"is_indoor": 1, "map_id": 2, "room": 33})
    state["sprites"]["player"].update({"x": 80, "y": 96, "z": 0, "direction": 2})
    state["sprites"]["player"]["health"].update({"current": 12, "max": 20})
    state["sprites"]["player"]["inventory"]["items"][3] = 5
    state["map"]["room"]["objects_runtime"][18] = 0x7D
    state["sprites"]["slots"]["slot_02"].update(
        {
            "enabled": True,
            "type": 42,
            "category": "enemy",
            "status": 5,
            "status_name": "ENTITY_STATUS_ACTIVE",
            "x": 104,
            "y": 72,
        }
    )
    state["raw"]["entity_tables"]["wEntitiesPosXTable"] = [1, 2, 3]
    return state


def _atoms(interpretation, predicate: str):
    return [atom for atom in interpretation.atoms if atom.predicate == predicate]


def test_grounder_builds_finite_auditable_schema_v3_interpretation():
    state = _state()
    before = deepcopy(state)

    interpretation = SchemaV3Grounder().ground(state, "Situation 9")

    assert state == before
    assert interpretation.situation == "situation_9"
    assert interpretation.domain
    assert interpretation.atoms
    assert any(
        atom.arguments == ("link", 12, 20)
        and atom.source_path == "sprites.player.health"
        for atom in _atoms(interpretation, "player_health")
    )
    assert any(
        atom.arguments[-1] == 0x7D
        and atom.source_path == "map.room.objects_runtime[18]"
        for atom in _atoms(interpretation, "room_cell")
    )
    assert len(_atoms(interpretation, "room_object")) == 0xEF
    assert len(_atoms(interpretation, "room_cell")) == 16 * 8
    assert any(
        atom.arguments[-2:] == (2, 3)
        and atom.evidence == "raw"
        and atom.source_path == "raw.entity_tables.wEntitiesPosXTable[2]"
        for atom in _atoms(interpretation, "raw_entity_value")
    )
    assert len(_atoms(interpretation, "primitive_action")) == len(DEFAULT_ACTIONS)


def test_generic_schema_paths_preserve_unknown_and_exclude_aliases():
    state = _state()
    interpretation = SchemaV3Grounder().ground(state, "situation_1")
    schema_atoms = {
        atom.arguments[0]: atom
        for atom in _atoms(interpretation, "schema_value")
    }

    assert lookup_schema_value(state, "sprites.player.health.current") == 12
    assert lookup_schema_value(state, "map.room.objects_runtime[18]") == 0x7D
    assert schema_atoms["effects.magic_cost_modifier"].truth == "unknown"
    assert schema_atoms["effects.magic_cost_modifier"].arguments[1] == "unknown"
    assert not any(path.startswith("world.") for path in schema_atoms)
    assert canonical_schema_state(state).keys() == {
        "meta",
        "map",
        "sprites",
        "progress",
        "effects",
        "flags",
        "raw",
    }


class _FakeEnv(gym.Env):
    metadata = {}

    def __init__(self) -> None:
        self.actions = DEFAULT_ACTIONS
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(8, 10, 3),
            dtype=np.uint8,
        )
        self.state = _state()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state["meta"]["frame"] += 1
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {
            "state": deepcopy(self.state)
        }

    def step(self, action):
        self.state["meta"]["frame"] += 1
        observation = np.full(self.observation_space.shape, int(action), dtype=np.uint8)
        return observation, 1.25, False, False, {"state": deepcopy(self.state)}


def test_wrapper_preserves_gym_contract_and_never_reuses_situations():
    wrapped = NeuroSymbolicEnvWrapper(
        _FakeEnv(),
        session_id="test",
        include_interpretation_in_info=False,
    )

    reset_observation, first = wrapped.reset(seed=1)
    step_observation, reward, terminated, truncated, second = wrapped.step(2)
    _, third = wrapped.reset(seed=2)

    assert reset_observation.shape == (8, 10, 3)
    assert np.all(step_observation == 2)
    assert (reward, terminated, truncated) == (1.25, False, False)
    assert first["logic"]["situation"] == "test_situation_00000000"
    assert second["logic"]["situation"] == "test_situation_00000001"
    assert third["logic"]["situation"] == "test_situation_00000002"
    assert wrapped.interpretation(first["logic"]["situation"]).situation.endswith("00000000")
