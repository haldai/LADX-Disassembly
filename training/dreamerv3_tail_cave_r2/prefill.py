"""Random-action replay prefill without changing DreamerV3 internals."""

from __future__ import annotations

from typing import Any

import numpy as np


class RandomPrefillAgent:
    """Delegate to Dreamer while replacing its first actions uniformly.

    Calling the wrapped policy during prefill preserves recurrent state and
    replay extras; only the environment-facing discrete action is replaced.
    """

    def __init__(
        self,
        agent,
        *,
        steps: int,
        action_key: str = "action",
        action_count: int = 10,
        seed: int = 0,
    ) -> None:
        self.agent = agent
        self.steps = int(steps)
        self.action_key = action_key
        self.action_count = int(action_count)
        self.completed = 0
        self._rng = np.random.default_rng(seed)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.agent, name)

    def policy(self, carry, observation, mode="train"):
        carry, actions, outputs = self.agent.policy(carry, observation, mode=mode)
        if mode == "train" and self.completed < self.steps:
            batch_size = len(observation["is_first"])
            actions = dict(actions)
            actions[self.action_key] = self._rng.integers(
                0,
                self.action_count,
                size=(batch_size,),
                dtype=np.int32,
            )
            self.completed += batch_size
        return carry, actions, outputs

    def save(self):
        return {
            "agent": self.agent.save(),
            "completed": self.completed,
            "rng_state": self._rng.bit_generator.state,
        }

    def load(self, data):
        self.agent.load(data["agent"])
        self.completed = int(data["completed"])
        self._rng.bit_generator.state = data["rng_state"]
