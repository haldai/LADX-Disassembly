"""Gymnasium wrapper that attaches immutable logical interpretations to info."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Any
import uuid

import gymnasium as gym

from neurosymbolic.grounding import GroundedInterpretation, SchemaV3Grounder


class NeuroSymbolicEnvWrapper(gym.Wrapper):
    """Preserve an environment contract while recording grounded situations."""

    def __init__(
        self,
        env: gym.Env,
        *,
        grounder: SchemaV3Grounder | None = None,
        history_limit: int = 256,
        include_interpretation_in_info: bool = True,
        session_id: str | None = None,
    ) -> None:
        if history_limit <= 0:
            raise ValueError("history_limit must be positive")
        super().__init__(env)
        self.grounder = grounder or SchemaV3Grounder()
        self.history_limit = int(history_limit)
        self.include_interpretation_in_info = bool(include_interpretation_in_info)
        self.session_id = session_id or f"session_{uuid.uuid4().hex[:12]}"
        self._counter = 0
        self._history: dict[str, GroundedInterpretation] = {}
        self._order: deque[str] = deque()
        self.latest_situation: str | None = None
        self.latest_observation: Any = None
        self.latest_info: dict[str, Any] | None = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return observation, self._attach(observation, info)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return (
            observation,
            reward,
            terminated,
            truncated,
            self._attach(observation, info),
        )

    def record_control(self, observation: Any, info: dict[str, Any]) -> dict[str, Any]:
        """Record a manual backend transition as an immutable situation."""

        return self._attach(observation, info)

    def interpretation(self, situation: str | None = None) -> GroundedInterpretation:
        """Return a retained interpretation, defaulting to the latest."""

        key = situation or self.latest_situation
        if key is None or key not in self._history:
            raise KeyError(f"Unknown or expired situation: {key!r}")
        return self._history[key]

    def retained_situations(self) -> tuple[str, ...]:
        return tuple(self._order)

    def _attach(self, observation: Any, info: dict[str, Any]) -> dict[str, Any]:
        state = info.get("state")
        if not isinstance(state, dict):
            raise ValueError("NeuroSymbolicEnvWrapper requires info['state'] schema v3")
        situation = f"{self.session_id}_situation_{self._counter:08d}"
        self._counter += 1
        interpretation = self.grounder.ground(state, situation)
        self._history[situation] = interpretation
        self._order.append(situation)
        while len(self._order) > self.history_limit:
            expired = self._order.popleft()
            self._history.pop(expired, None)

        attached = deepcopy(info)
        attached["logic"] = {
            "situation": situation,
            "schema_name": interpretation.schema_name,
            "schema_version": interpretation.schema_version,
            "domain_size": len(interpretation.domain),
            "atom_count": len(interpretation.atoms),
        }
        if self.include_interpretation_in_info:
            attached["logic"]["interpretation"] = interpretation.to_dict()
        self.latest_situation = situation
        self.latest_observation = observation
        self.latest_info = attached
        return attached
