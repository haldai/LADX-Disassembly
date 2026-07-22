from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces

from training.dreamerv3_tail_cave_r2.adapter import ZeldaEmbodiedEnv
from training.dreamerv3_tail_cave_r2.launcher import (
    WORKER_SEED_STRIDE,
    _reject_managed_worker_overrides,
    configure_worker_settings,
    resolve_worker_settings,
    worker_seed,
)
from training.dreamerv3_tail_cave_r2.prefill import RandomPrefillAgent


def test_worker_settings_auto_select_serial_or_spawned_processes():
    single = resolve_worker_settings(1, "auto", start_method="spawn")
    parallel = resolve_worker_settings(4, "auto", start_method="spawn")

    assert single.effective_mode == "serial" and single.driver_debug
    assert parallel.effective_mode == "process" and not parallel.driver_debug
    assert parallel.count == 4


def test_process_workers_reject_fork_start_method():
    with pytest.raises(RuntimeError, match="require multiprocessing start method 'spawn'"):
        resolve_worker_settings(2, "process", start_method="fork")


def test_process_configuration_selects_spawn(monkeypatch):
    selected = {"method": "forkserver"}

    monkeypatch.setattr(
        "training.dreamerv3_tail_cave_r2.launcher.multiprocessing.set_start_method",
        lambda method, force: selected.update(method=method, force=force),
    )
    monkeypatch.setattr(
        "training.dreamerv3_tail_cave_r2.launcher.multiprocessing.get_start_method",
        lambda: selected["method"],
    )

    settings = configure_worker_settings(2, "auto")

    assert selected == {"method": "spawn", "force": True}
    assert settings.start_method == "spawn"


@pytest.mark.parametrize("count", (0, 65))
def test_worker_count_is_bounded(count):
    with pytest.raises(Exception, match="between 1 and 64"):
        resolve_worker_settings(count, "auto", start_method="spawn")


def test_raw_dreamer_worker_overrides_are_rejected():
    for flag in ("--run.envs", "--run.envs=4", "--run.debug", "--script=parallel"):
        with pytest.raises(ValueError, match="managed"):
            _reject_managed_worker_overrides([flag])


def test_worker_seed_derivation_is_stable_and_distinct():
    assert [worker_seed(7, index) for index in range(4)] == [
        7,
        7 + WORKER_SEED_STRIDE,
        7 + 2 * WORKER_SEED_STRIDE,
        7 + 3 * WORKER_SEED_STRIDE,
    ]
    with pytest.raises(ValueError, match="non-negative"):
        worker_seed(7, -1)


def test_adapter_resets_use_independent_worker_seeds():
    environments = [
        ZeldaEmbodiedEnv(env=SeedTask(), seed=worker_seed(5, index))
        for index in range(3)
    ]

    for index, environment in enumerate(environments):
        environment.step({"reset": True, "action": 0})
        assert environment.info["state"]["seed"] == worker_seed(5, index)


def test_prefill_budget_is_aggregate_across_vectorized_workers():
    agent = RandomPrefillAgent(BatchAgent(), steps=4, action_count=10, seed=1)
    observation = {"is_first": np.zeros(3, bool)}

    _, first, _ = agent.policy(None, observation)
    _, second, _ = agent.policy(None, observation)
    _, third, _ = agent.policy(None, observation)

    assert agent.completed == 4
    assert np.count_nonzero(first["action"] != 9) == 3
    assert second["action"][1:].tolist() == [9, 9]
    assert third["action"].tolist() == [9, 9, 9]


class SeedTask:
    observation_space = spaces.Box(0, 255, (64, 64, 3), np.uint8)

    def reset(self, *, seed=None):
        return np.zeros(self.observation_space.shape, np.uint8), {
            "state": {"seed": seed},
            "task": {},
        }

    def step(self, action):
        raise AssertionError(f"Unexpected step action: {action}")

    def close(self):
        pass


class BatchAgent:
    def policy(self, carry, observation, mode="train"):
        del mode
        count = len(observation["is_first"])
        return carry, {"action": np.full(count, 9, np.int32)}, {}
