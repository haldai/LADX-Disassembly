from __future__ import annotations

import json

import numpy as np
import pytest

from training.dreamerv3_tail_cave_r2.policy import (
    DreamerPolicyConfig,
    DreamerPolicyRuntime,
)
from zelda_env.schema import empty_ladx_state


class _FakeAgent:
    def __init__(self, action: int) -> None:
        self.action = action
        self.calls = []

    def init_policy(self, batch_size: int):
        return {"batch_size": batch_size}

    def policy(self, carry, observation, mode):
        self.calls.append((carry, observation, mode))
        return carry, {"action": np.asarray([self.action], np.int32)}, {}


def test_policy_config_resolves_run_relative_checkpoint(tmp_path):
    run_dir = tmp_path / "run"
    config = DreamerPolicyConfig.from_value(json.dumps({
        "run_dir": str(run_dir),
        "checkpoint": "ckpt/example",
        "accelerator": "rocm",
    }))

    assert config.run_dir == run_dir.resolve()
    assert config.checkpoint == (run_dir / "ckpt/example").resolve()
    assert config.accelerator == "rocm"

    with pytest.raises(ValueError, match="requires run_dir"):
        DreamerPolicyConfig.from_value("{}")


def test_policy_decision_batches_current_observation_and_preserves_carry():
    runtime = DreamerPolicyRuntime.__new__(DreamerPolicyRuntime)
    runtime.observation_config = __import__(
        "zelda_env.observations",
        fromlist=["ObservationConfig"],
    ).ObservationConfig.pixel_only()
    runtime._agent = _FakeAgent(action=6)
    runtime._carry = None
    runtime._is_first = True
    runtime.reset()
    pixels = np.zeros((12, 16, 3), np.uint8)
    state = empty_ladx_state(backend="fake")

    decision = runtime.decide(pixels, state, reward=5.0)

    assert decision.index == 6
    assert decision.action.name == "UP_B"
    _, observation, mode = runtime._agent.calls[0]
    assert observation["image"].shape == (1, 64, 64, 3)
    assert observation["is_first"].tolist() == [True]
    assert observation["reward"].tolist() == [0.0]
    assert mode == "eval"
