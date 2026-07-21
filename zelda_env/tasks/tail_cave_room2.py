"""Tail Cave room 2 reinforcement-learning task and reward definition."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from zelda_env.actions import ActionSpec
from zelda_env.env import ZeldaEnv
from zelda_env.observations import ObservationConfig, SchemaObservationWrapper
from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)


TARGET_MAP_ID = 0
TARGET_ROOM = 0x16
TARGET_ENTITY = "ENTITY_HARDHAT_BEETLE"
FALLING_STATUS = 2
HEALTH_UNITS_PER_HEART = 8
LOWER_PIT_TARGET = (136, 96)

TAIL_CAVE_ROOM2_ACTIONS: tuple[ActionSpec, ...] = (
    ActionSpec("NOOP", frozenset()),
    ActionSpec("UP", frozenset({"UP"})),
    ActionSpec("DOWN", frozenset({"DOWN"})),
    ActionSpec("LEFT", frozenset({"LEFT"})),
    ActionSpec("RIGHT", frozenset({"RIGHT"})),
    ActionSpec("B", frozenset({"B"})),
    ActionSpec("UP_B", frozenset({"UP", "B"})),
    ActionSpec("DOWN_B", frozenset({"DOWN", "B"})),
    ActionSpec("LEFT_B", frozenset({"LEFT", "B"})),
    ActionSpec("RIGHT_B", frozenset({"RIGHT", "B"})),
)


class TailCaveRoom2Env(gym.Wrapper):
    """Push both initial Hardhat Beetles into a pit without leaving the room.

    Semantic state remains in ``info`` for task bookkeeping. An optional outer
    schema wrapper may expose selected semantic groups to the policy.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        max_episode_steps: int = 750,
        image_size: tuple[int, int] = (64, 64),
        reward_config: "TailCaveRewardConfig | None" = None,
        shaping_scale: float | None = None,
        strict_reset: bool = True,
    ) -> None:
        super().__init__(env)
        self.max_episode_steps = int(max_episode_steps)
        self.image_size = tuple(image_size)
        self.reward_config = reward_config or TailCaveRewardConfig()
        if shaping_scale is not None:
            self.reward_config = replace(
                self.reward_config, pit_potential_scale=float(shaping_scale)
            )
        self.strict_reset = bool(strict_reset)
        self.observation_space = spaces.Box(
            0,
            255,
            shape=(self.image_size[1], self.image_size[0], 3),
            dtype=np.uint8,
        )
        self.elapsed_steps = 0
        self._initial_health = 0
        self._previous_health = 0
        self._beetle_slots: tuple[int, ...] = ()
        self._cleared_slots: set[int] = set()
        self._previous_potential = 0.0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        state = _state(info)
        beetles = _active_beetles(state)
        errors = _reset_errors(state, beetles)
        if errors and self.strict_reset:
            raise ValueError("Invalid Tail Cave room 2 reset: " + "; ".join(errors))

        self.elapsed_steps = 0
        self._initial_health = _health(state)
        self._previous_health = self._initial_health
        self._beetle_slots = tuple(sorted(int(entity["slot"]) for entity in beetles))
        self._cleared_slots = set()
        self._previous_potential = self._potential(state, self._cleared_slots)
        info = dict(info)
        info["task"] = self._task_info(outcome="running")
        return _resize_rgb(observation, self.image_size), info

    def step(self, action: int):
        observation, _, base_terminated, base_truncated, info = self.env.step(action)
        self.elapsed_steps += 1
        state = _state(info)
        location = state.get("map", {}).get("location", {})
        health = _health(state)
        left_room = (
            location.get("map_id") != TARGET_MAP_ID
            or location.get("room") != TARGET_ROOM
        )
        dead = health <= 0
        failed = left_room or dead

        previous_cleared = set(self._cleared_slots)
        if not failed:
            self._cleared_slots.update(self._newly_cleared_slots(state))
        newly_cleared = len(self._cleared_slots - previous_cleared)
        success = bool(self._beetle_slots) and len(self._cleared_slots) == len(self._beetle_slots)

        potential = self._potential(state, self._cleared_slots) if not failed else self._previous_potential
        reward_config = self.reward_config
        shaping = reward_config.pit_potential_scale * (potential - self._previous_potential)
        damage_hearts = max(0, self._initial_health - health) / HEALTH_UNITS_PER_HEART
        step_damage_hearts = max(0, self._previous_health - health) / HEALTH_UNITS_PER_HEART

        terms: dict[str, float] = {"step": reward_config.step_penalty}
        if newly_cleared:
            terms["beetles_cleared"] = newly_cleared * reward_config.beetle_cleared
        if shaping:
            terms["pit_potential"] = float(shaping)
        if step_damage_hearts:
            terms["damage"] = reward_config.damage_per_heart * step_damage_hearts
        if success:
            terms["completion"] = reward_config.completion
        if failed:
            terms["failure"] = reward_config.failure

        reward = float(sum(terms.values()))
        terminated = bool(failed or success or base_terminated)
        truncated = bool(
            not terminated
            and (base_truncated or self.elapsed_steps >= self.max_episode_steps)
        )
        outcome = "success" if success else "death" if dead else "room_departure" if left_room else "timeout" if truncated else "running"

        self._previous_potential = potential
        self._previous_health = health
        info = dict(info)
        info["reward_terms"] = terms
        info["task"] = self._task_info(
            outcome=outcome,
            damage_hearts=damage_hearts,
            left_room=left_room,
            dead=dead,
        )
        return _resize_rgb(observation, self.image_size), reward, terminated, truncated, info

    def _newly_cleared_slots(self, state: dict[str, Any]) -> set[int]:
        slots = state.get("sprites", {}).get("slots", {})
        cleared: set[int] = set()
        for slot in self._beetle_slots:
            if slot in self._cleared_slots:
                continue
            entity = slots.get(f"slot_{slot:02X}", {})
            if entity.get("status") == FALLING_STATUS or not entity.get("enabled", False):
                cleared.add(slot)
        return cleared

    def _potential(self, state: dict[str, Any], cleared_slots: set[int]) -> float:
        slots = state.get("sprites", {}).get("slots", {})
        target_x, target_y = LOWER_PIT_TARGET
        potential = 0.0
        for slot in self._beetle_slots:
            if slot in cleared_slots:
                continue
            entity = slots.get(f"slot_{slot:02X}", {})
            x, y = entity.get("x"), entity.get("y")
            if isinstance(x, int) and isinstance(y, int):
                potential -= hypot(x - target_x, y - target_y) / 160.0
        return potential

    def _task_info(
        self,
        *,
        outcome: str,
        damage_hearts: float = 0.0,
        left_room: bool = False,
        dead: bool = False,
    ) -> dict[str, Any]:
        return {
            "name": "tail_cave_room2",
            "outcome": outcome,
            "success": outcome == "success",
            "elapsed_steps": self.elapsed_steps,
            "initial_beetle_slots": list(self._beetle_slots),
            "cleared_beetle_slots": sorted(self._cleared_slots),
            "damage_hearts": float(damage_hearts),
            "left_room": bool(left_room),
            "dead": bool(dead),
        }


@dataclass(frozen=True)
class TailCaveRewardConfig:
    """All task reward coefficients in one inspectable configuration object."""

    step_penalty: float = -0.001
    beetle_cleared: float = 1.0
    completion: float = 4.0
    pit_potential_scale: float = 0.05
    damage_per_heart: float = -0.25
    failure: float = -2.0


def make_tail_cave_room2_env(
    *,
    rom_path: str | Path = DEFAULT_ROM_PATH,
    sym_path: str | Path = DEFAULT_SYMBOL_PATH,
    initial_state_path: str | Path = DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
    observation_config: ObservationConfig | None = None,
    **task_kwargs: Any,
) -> gym.Env:
    """Construct the canonical Tail Cave room 2 task environment."""

    base_env = ZeldaEnv(
        rom_path=rom_path,
        sym_path=sym_path,
        initial_state_path=initial_state_path,
        frame_skip=4,
        max_episode_steps=None,
        reward_fn=_zero_reward,
        actions=TAIL_CAVE_ROOM2_ACTIONS,
    )
    task_env = TailCaveRoom2Env(base_env, **task_kwargs)
    if observation_config is not None:
        return SchemaObservationWrapper(task_env, observation_config)
    return task_env


def _zero_reward(
    previous_info: dict[str, Any] | None,
    info: dict[str, Any],
    action: int,
) -> tuple[float, dict[str, Any]]:
    del previous_info, info, action
    return 0.0, {}


def _state(info: dict[str, Any]) -> dict[str, Any]:
    state = info.get("state")
    if not isinstance(state, dict):
        raise ValueError("Tail Cave task requires info['state'] from ZeldaEnv")
    return state


def _health(state_or_info: dict[str, Any] | None, *, default: int = 0) -> int:
    if not state_or_info:
        return default
    state = state_or_info.get("state", state_or_info)
    value = state.get("sprites", {}).get("player", {}).get("health", {}).get("current")
    return int(value) if isinstance(value, int) else default


def _active_beetles(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        entity
        for entity in state.get("sprites", {}).get("active", [])
        if entity.get("type_name") == TARGET_ENTITY
    ]


def _reset_errors(state: dict[str, Any], beetles: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    location = state.get("map", {}).get("location", {})
    if location.get("map_id") != TARGET_MAP_ID:
        errors.append(f"expected map {TARGET_MAP_ID}, got {location.get('map_id')!r}")
    if location.get("room") != TARGET_ROOM:
        errors.append(f"expected room 0x{TARGET_ROOM:02X}, got {location.get('room')!r}")
    player = state.get("sprites", {}).get("player", {})
    health = player.get("health", {})
    current = health.get("current")
    maximum = health.get("max")
    if not isinstance(current, int) or not isinstance(maximum, int) or current != maximum * HEALTH_UNITS_PER_HEART:
        errors.append(f"expected full health, got current={current!r}, max_hearts={maximum!r}")
    if len(beetles) != 2:
        errors.append(f"expected 2 active {TARGET_ENTITY} entities, got {len(beetles)}")
    return errors


def _resize_rgb(observation: Any, image_size: tuple[int, int]) -> np.ndarray:
    array = np.asarray(observation, dtype=np.uint8)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected an RGB observation, got shape {array.shape}")
    image = Image.fromarray(array, mode="RGB")
    resized = image.resize(image_size, resample=Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8)
