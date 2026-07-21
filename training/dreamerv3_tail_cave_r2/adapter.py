"""Direct Embodied adapter for the Tail Cave room 2 Gymnasium task."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

from gymnasium import spaces as gym_spaces
import numpy as np

from zelda_env.observations import ObservationConfig
from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)
from zelda_env.tasks import make_tail_cave_room2_env


class ZeldaEmbodiedEnv:
    """Expose Zelda pixels and task signals using Embodied's environment API."""

    def __init__(
        self,
        *,
        env=None,
        rom_path: str | Path = DEFAULT_ROM_PATH,
        sym_path: str | Path = DEFAULT_SYMBOL_PATH,
        initial_state_path: str | Path = DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
        seed: int = 0,
        observation_config: ObservationConfig | None = None,
    ) -> None:
        self.observation_config = observation_config or ObservationConfig.pixel_only()
        self._env = env or make_tail_cave_room2_env(
            rom_path=rom_path,
            sym_path=sym_path,
            initial_state_path=initial_state_path,
            observation_config=self.observation_config,
        )
        self._seed = int(seed)
        self._done = True
        self._reset_count = 0
        self._info: dict[str, Any] | None = None

    @cached_property
    def obs_space(self):
        import elements

        scalar = elements.Space(np.float32, ())
        policy_spaces = _convert_observation_space(self._env.observation_space, elements)
        return {
            **policy_spaces,
            "reward": scalar,
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
            "log/success": scalar,
            "log/beetles_cleared": scalar,
            "log/damage_hearts": scalar,
            "log/room_departure": scalar,
            "log/death": scalar,
        }

    @cached_property
    def act_space(self):
        import elements

        action_count = int(self._env.action_space.n)
        return {
            "action": elements.Space(np.int32, (), 0, action_count),
            "reset": elements.Space(bool),
        }

    @property
    def info(self) -> dict[str, Any] | None:
        return self._info

    def step(self, action: dict[str, Any]) -> dict[str, np.ndarray | np.generic | bool]:
        if bool(action.get("reset", False)) or self._done:
            observation, self._info = self._env.reset(seed=self._seed + self._reset_count)
            self._reset_count += 1
            self._done = False
            return self._observation(observation, 0.0, is_first=True)

        observation, reward, terminated, truncated, self._info = self._env.step(
            int(action["action"])
        )
        self._done = bool(terminated or truncated)
        return self._observation(
            observation,
            reward,
            is_last=self._done,
            is_terminal=bool(terminated),
        )

    def close(self) -> None:
        self._env.close()

    def render(self) -> np.ndarray:
        """Return the native emulator RGB frame for viewers and video tools."""

        return np.asarray(self._env.render(), dtype=np.uint8)

    def _observation(
        self,
        policy_input: Any,
        reward: float,
        *,
        is_first: bool = False,
        is_last: bool = False,
        is_terminal: bool = False,
    ) -> dict[str, np.ndarray | np.generic | bool]:
        task = (self._info or {}).get("task", {})
        observation = _policy_observation(policy_input)
        observation.update({
            "reward": np.float32(reward),
            "is_first": bool(is_first),
            "is_last": bool(is_last),
            "is_terminal": bool(is_terminal),
            "log/success": np.float32(bool(task.get("success", False))),
            "log/beetles_cleared": np.float32(len(task.get("cleared_beetle_slots", ()))),
            "log/damage_hearts": np.float32(task.get("damage_hearts", 0.0)),
            "log/room_departure": np.float32(bool(task.get("left_room", False))),
            "log/death": np.float32(bool(task.get("dead", False))),
        })
        return observation


def _convert_observation_space(space, elements_module) -> dict[str, Any]:
    if isinstance(space, gym_spaces.Dict):
        return {
            key: elements_module.Space(value.dtype, value.shape, value.low, value.high)
            for key, value in space.spaces.items()
        }
    if isinstance(space, gym_spaces.Box):
        return {"image": elements_module.Space(space.dtype, space.shape, space.low, space.high)}
    raise TypeError(f"Unsupported Zelda observation space: {space!r}")


def _policy_observation(value: Any) -> dict[str, np.ndarray]:
    if isinstance(value, Mapping):
        return {key: np.asarray(item) for key, item in value.items()}
    return {"image": np.asarray(value, dtype=np.uint8)}
