from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces


elements = pytest.importorskip("elements")

from training.dreamerv3_tail_cave_r2.adapter import ZeldaEmbodiedEnv
from training.dreamerv3_tail_cave_r2.compat import apply as apply_compatibility
from training.dreamerv3_tail_cave_r2.prefill import RandomPrefillAgent


class DummyTask:
    observation_space = spaces.Box(0, 255, (64, 64, 3), np.uint8)

    def __init__(self, transitions):
        self.transitions = transitions
        self.index = 0

    def reset(self, *, seed=None):
        self.index = 0
        return _image(), {"state": {"secret": seed}, "task": _task()}

    def step(self, action):
        del action
        transition = self.transitions[self.index]
        self.index += 1
        return _image(), *transition

    def close(self):
        pass


class DummySemanticTask(DummyTask):
    observation_space = spaces.Dict({
        "player": spaces.Box(-1.0, 1.0, (3,), np.float32),
        "sprite_mask": spaces.Box(0.0, 1.0, (2,), np.float32),
    })

    def reset(self, *, seed=None):
        self.index = 0
        observation = {
            "player": np.array([0.1, 0.2, 0.3], np.float32),
            "sprite_mask": np.array([1.0, 0.0], np.float32),
        }
        return observation, {"state": {"secret": seed}, "task": _task()}


def test_adapter_exposes_pixels_without_semantic_state():
    env = ZeldaEmbodiedEnv(env=DummyTask([]))

    observation = env.step({"reset": True, "action": 0})

    assert set(observation) == set(env.obs_space)
    assert observation["image"].shape == (64, 64, 3)
    assert observation["is_first"]
    assert "state" not in observation
    assert "info" not in observation


def test_adapter_converts_named_semantic_observation_spaces():
    env = ZeldaEmbodiedEnv(env=DummySemanticTask([]))

    observation = env.step({"reset": True, "action": 0})

    assert observation["player"].shape == (3,)
    assert observation["sprite_mask"].tolist() == [1.0, 0.0]
    assert set(observation) == set(env.obs_space)


def test_truncation_is_last_but_not_terminal():
    env = ZeldaEmbodiedEnv(
        env=DummyTask([(1.0, False, True, {"state": {}, "task": _task("timeout")})])
    )
    env.step({"reset": True, "action": 0})

    observation = env.step({"reset": False, "action": 3})

    assert observation["is_last"]
    assert not observation["is_terminal"]


def test_success_is_last_and_terminal_with_log_signal():
    env = ZeldaEmbodiedEnv(
        env=DummyTask([(5.0, True, False, {"state": {}, "task": _task("success")})])
    )
    env.step({"reset": True, "action": 0})

    observation = env.step({"reset": False, "action": 3})

    assert observation["is_last"] and observation["is_terminal"]
    assert observation["log/success"] == np.float32(1)


def test_compatibility_hook_supports_legacy_jit_positionals():
    import jax
    import jax.numpy as jnp

    apply_compatibility()
    function = jax.jit(lambda value: value + 1, None, None, (), None)

    assert function(jnp.int32(2)) == 3


def test_random_prefill_replaces_only_initial_actions_and_resumes():
    base = DummyAgent()
    agent = RandomPrefillAgent(base, steps=2, action_count=10, seed=7)
    observation = {"is_first": np.zeros(1, bool)}

    _, first, first_outputs = agent.policy(None, observation)
    saved = agent.save()
    _, second, _ = agent.policy(None, observation)
    agent.load(saved)
    _, resumed, _ = agent.policy(None, observation)
    _, learned, learned_outputs = agent.policy(None, observation)

    assert first["action"].dtype == np.int32
    assert second["action"] == resumed["action"]
    assert learned["action"] == np.array([9], np.int32)
    assert first_outputs == learned_outputs == {"replay_extra": np.array([1])}


def _image():
    return np.zeros((64, 64, 3), np.uint8)


def _task(outcome="running"):
    return {
        "outcome": outcome,
        "success": outcome == "success",
        "cleared_beetle_slots": [1, 2] if outcome == "success" else [],
        "damage_hearts": 0.0,
        "left_room": outcome == "room_departure",
        "dead": outcome == "death",
    }


class DummyAgent:
    def __init__(self):
        self.loaded = None

    def policy(self, carry, observation, mode="train"):
        del observation, mode
        return carry, {"action": np.array([9], np.int32)}, {"replay_extra": np.array([1])}

    def save(self):
        return {"weights": 1}

    def load(self, data):
        self.loaded = data
