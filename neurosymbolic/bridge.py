"""ScryNeuro-facing lifecycle for a general schema-v3 Zelda environment."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from neurosymbolic.grounding import (
    SchemaV3Grounder,
    canonical_schema_state,
    lookup_schema_value,
)
from neurosymbolic.messaging import ControlSequence
from neurosymbolic.viewer import ViewerProcess, write_png_atomic
from neurosymbolic.wrapper import NeuroSymbolicEnvWrapper
from zelda_env.env import ZeldaEnv
from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
    PROJECT_ROOT,
)

CONTROL_PREDICATES = frozenset({
    "current_room",
    "current_location",
    "location_identity",
    "player",
    "player_position",
    "player_health",
    "player_direction",
    "sprite",
    "sprite_category",
})


@dataclass(frozen=True)
class ZeldaBridgeConfig:
    """JSON-serializable environment configuration exposed to Prolog."""

    rom_path: Path = DEFAULT_ROM_PATH
    sym_path: Path = DEFAULT_SYMBOL_PATH
    state_path: Path | None = DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH
    seed: int = 0
    frame_skip: int = 4
    max_episode_steps: int | None = None
    history_limit: int = 256
    include_raw: bool = True

    @classmethod
    def from_value(cls, value: str | Mapping[str, Any] | None) -> "ZeldaBridgeConfig":
        if value is None or value == "":
            payload: Mapping[str, Any] = {}
        elif isinstance(value, str):
            parsed = json.loads(value)
            if not isinstance(parsed, Mapping):
                raise TypeError("Bridge configuration JSON must contain an object")
            payload = parsed
        elif isinstance(value, Mapping):
            payload = value
        else:
            raise TypeError("Bridge configuration must be JSON text or a mapping")

        allowed = {
            "rom_path",
            "sym_path",
            "state_path",
            "seed",
            "frame_skip",
            "max_episode_steps",
            "history_limit",
            "include_raw",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown bridge configuration fields: {sorted(unknown)}")
        return cls(
            rom_path=_resolve_path(payload.get("rom_path", DEFAULT_ROM_PATH)),
            sym_path=_resolve_path(payload.get("sym_path", DEFAULT_SYMBOL_PATH)),
            state_path=_optional_path(
                payload.get("state_path", DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH)
            ),
            seed=int(payload.get("seed", 0)),
            frame_skip=int(payload.get("frame_skip", 4)),
            max_episode_steps=_optional_int(payload.get("max_episode_steps")),
            history_limit=int(payload.get("history_limit", 256)),
            include_raw=bool(payload.get("include_raw", True)),
        )


class ZeldaLogicInterface:
    """Boot, inspect, visualize, and control a Zelda Gymnasium environment."""

    def __init__(
        self,
        config: str | Mapping[str, Any] | None = None,
        *,
        env: gym.Env | None = None,
        policy_factory=None,
    ) -> None:
        self.config = ZeldaBridgeConfig.from_value(config)
        if self.config.frame_skip <= 0:
            raise ValueError("frame_skip must be positive")
        if self.config.history_limit <= 0:
            raise ValueError("history_limit must be positive")
        base_env = env or ZeldaEnv(
            rom_path=self.config.rom_path,
            sym_path=self.config.sym_path,
            initial_state_path=self.config.state_path,
            render_mode="rgb_array",
            frame_skip=self.config.frame_skip,
            max_episode_steps=self.config.max_episode_steps,
            repo_root=PROJECT_ROOT,
        )
        self.env = NeuroSymbolicEnvWrapper(
            base_env,
            grounder=SchemaV3Grounder(
                actions=tuple(base_env.actions),
                include_raw=self.config.include_raw,
            ),
            history_limit=self.config.history_limit,
            include_interpretation_in_info=False,
        )
        self._states: dict[str, dict[str, Any]] = {}
        self._latest_frame: np.ndarray | None = None
        self._viewer: ViewerProcess | None = None
        self._policy_factory = policy_factory
        self._policy = None
        self._policy_action_map: tuple[int, ...] = ()
        self._latest_info: Mapping[str, Any] | None = None
        self._latest_reward = 0.0
        self._latest_terminated = False
        self._latest_truncated = False
        self._closed = False

    def reset_json(self, seed: int = -1) -> str:
        """Reset the emulator and return compact situation metadata as JSON."""

        self._ensure_open()
        chosen_seed = self.config.seed if int(seed) < 0 else int(seed)
        observation, info = self.env.reset(seed=chosen_seed)
        if self._policy is not None:
            self._policy.reset()
        return self._record_json(
            observation,
            info,
            reward=0.0,
            terminated=False,
            truncated=False,
        )

    def step_json(self, action: int) -> str:
        """Execute exactly one environment action and return successor metadata."""

        self._ensure_open()
        observation, reward, terminated, truncated, info = self.env.step(int(action))
        if self._policy is not None:
            self._policy.reset()
        return self._record_json(
            observation,
            info,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )

    def load_policy_json(self, policy_config_json: str) -> str:
        """Load Dreamer weights for single-step control of this live session."""

        self._ensure_open()
        if self._policy_factory is None:
            from training.dreamerv3_tail_cave_r2.policy import DreamerPolicyRuntime

            factory = DreamerPolicyRuntime.from_value
        else:
            factory = self._policy_factory
        policy = factory(policy_config_json)
        action_map = self._map_policy_actions(policy.actions)
        previous = self._policy
        self._policy = policy
        self._policy_action_map = action_map
        if self._latest_frame is not None:
            self._policy.reset()
        if previous is not None:
            previous.close()
        return _json(policy.status())

    def policy_status_json(self) -> str:
        """Return checkpoint status without importing Dreamer when unloaded."""

        self._ensure_open()
        if self._policy is None:
            return _json({"loaded": False})
        return _json(self._policy.status())

    def policy_step_json(self) -> str:
        """Select and apply exactly one action from the loaded Dreamer policy."""

        self._ensure_open()
        if self._policy is None:
            raise RuntimeError("No RL policy is loaded")
        if self._latest_frame is None or self._latest_info is None:
            raise RuntimeError("Reset the environment before requesting a policy step")
        if self._latest_terminated or self._latest_truncated:
            raise RuntimeError("Reset the environment after an episode ends")
        decision = self._policy.decide(
            self._latest_frame,
            self._latest_info,
            reward=self._latest_reward,
            terminated=self._latest_terminated,
            truncated=self._latest_truncated,
        )
        environment_action = self._policy_action_map[decision.index]
        observation, reward, terminated, truncated, info = self.env.step(
            environment_action
        )
        return self._record_json(
            observation,
            info,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            extra={
                "policy_action": decision.index,
                "policy_action_name": decision.action.name,
                "policy_buttons": sorted(decision.action.buttons),
                "environment_action": environment_action,
            },
        )

    def press_buttons_json(self, buttons_json: str, duration_ms: int) -> str:
        """Run one validated timed multi-button control sequence.

        This is deliberately separate from ``step_json``: learned policies
        retain their stable discrete action table while an interactive Prolog
        session can issue combinations such as ``["UP", "A"]``.
        """

        self._ensure_open()
        control = ControlSequence.from_json(buttons_json, duration_ms)
        base_env = self.env.unwrapped
        press_buttons = getattr(base_env, "press_buttons", None)
        if not callable(press_buttons):
            raise RuntimeError(
                "The wrapped environment does not support manual button control"
            )
        observation, reward, terminated, truncated, info = press_buttons(
            control.buttons,
            control.duration_ms,
        )
        if self._policy is not None:
            self._policy.reset()
        attached = self.env.record_control(observation, info)
        return self._record_json(
            observation,
            attached,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )

    def set_framerate_json(self, frames_per_second: float) -> str:
        """Set the worker's wall-clock emulation limit in frames per second."""

        self._ensure_open()
        base_env = self.env.unwrapped
        set_framerate = getattr(base_env, "set_framerate", None)
        if not callable(set_framerate):
            raise RuntimeError(
                "The wrapped environment does not support framerate control"
            )
        framerate = float(set_framerate(float(frames_per_second)))
        return _json(
            {
                "framerate": framerate,
                "unlimited": framerate == 0.0,
            }
        )

    def framerate_json(self) -> str:
        """Return the current wall-clock emulation limit."""

        self._ensure_open()
        framerate = float(getattr(self.env.unwrapped, "framerate", 0.0))
        return _json(
            {
                "framerate": framerate,
                "unlimited": framerate == 0.0,
            }
        )

    def state_json(self, situation: str = "") -> str:
        """Return the complete canonical schema state for one situation."""

        state = self._state(situation or None)
        return _json(state)

    def interpretation_json(self, situation: str = "") -> str:
        """Return the typed domain and all grounded atoms for one situation."""

        interpretation = self.env.interpretation(situation or None)
        return _json(interpretation.to_dict())

    def control_interpretation_json(self, situation: str = "") -> str:
        """Return the small live-state projection used after control calls.

        The complete domain, room grids, progress table, action catalogue,
        generic schema values, and raw tables remain available through
        ``interpretation_json``.  They are deliberately excluded here because
        converting thousands of JSON character lists into Scryer atoms on
        every emulator frame is substantially more expensive than emulation.
        """

        interpretation = self.env.interpretation(situation or None).to_dict()
        interpretation["domain"] = []
        interpretation["atoms"] = [
            atom
            for atom in interpretation["atoms"]
            if atom["predicate"] in CONTROL_PREDICATES
        ]
        return _json(interpretation)

    def schema_value_json(self, path: str, situation: str = "") -> str:
        """Resolve one generic schema path without requiring a curated predicate."""

        state = self._state(situation or None)
        try:
            value = lookup_schema_value(state, path)
        except KeyError:
            return _json(
                {
                    "situation": situation or self.env.latest_situation,
                    "path": path,
                    "known": False,
                    "value": None,
                }
            )
        return _json(
            {
                "situation": situation or self.env.latest_situation,
                "path": path,
                "known": value is not None,
                "value": value,
            }
        )

    def actions_json(self) -> str:
        """Return the stable discrete action table."""

        actions = [
            {
                "index": index,
                "name": action.name,
                "buttons": sorted(action.buttons),
            }
            for index, action in enumerate(self.env.unwrapped.actions)
        ]
        return _json(actions)

    def save_frame(self, path: str) -> str:
        """Save the latest native RGB observation as a PNG."""

        frame = self._frame()
        return str(write_png_atomic(frame, _resolve_path(path)))

    def show_frame_json(self) -> str:
        """Launch or update the nonblocking isolated desktop viewer."""

        self._ensure_open()
        if self._viewer is None:
            self._viewer = ViewerProcess()
        return _json(self._viewer.show(self._frame()))

    def viewer_status_json(self) -> str:
        if self._viewer is None:
            return _json(
                {
                    "running": False,
                    "pid": None,
                    "returncode": None,
                    "image_path": None,
                }
            )
        return _json(self._viewer.status())

    def close_viewer_json(self) -> str:
        if self._viewer is None:
            return self.viewer_status_json()
        status = self._viewer.close()
        self._viewer = None
        return _json(status)

    def close(self) -> bool:
        """Close viewer and emulator; safe to call repeatedly."""

        if self._closed:
            return True
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._policy is not None:
            self._policy.close()
            self._policy = None
        self.env.close()
        self._closed = True
        return True

    def _record_json(
        self,
        observation: Any,
        info: Mapping[str, Any],
        *,
        reward: float,
        terminated: bool,
        truncated: bool,
        extra: Mapping[str, Any] | None = None,
    ) -> str:
        logic = info.get("logic")
        if not isinstance(logic, Mapping):
            raise RuntimeError("Wrapped environment did not provide logical metadata")
        situation = str(logic["situation"])
        state = info.get("state")
        if not isinstance(state, Mapping):
            raise RuntimeError("Environment did not provide schema state")
        self._states[situation] = canonical_schema_state(
            state,
            include_raw=self.config.include_raw,
        )
        retained = set(self.env.retained_situations())
        for expired in tuple(self._states):
            if expired not in retained:
                self._states.pop(expired, None)
        self._latest_frame = np.asarray(observation, dtype=np.uint8).copy()
        self._latest_info = deepcopy(info)
        self._latest_reward = reward
        self._latest_terminated = terminated
        self._latest_truncated = truncated
        if self._viewer is not None and self._viewer.status()["running"]:
            self._viewer.show(self._latest_frame)
        metadata = {
            "situation": situation,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "schema_name": logic["schema_name"],
            "schema_version": logic["schema_version"],
            "domain_size": logic["domain_size"],
            "atom_count": logic["atom_count"],
            "frame_shape": list(self._latest_frame.shape),
        }
        if extra:
            metadata.update(extra)
        return _json(metadata)

    def _map_policy_actions(self, actions) -> tuple[int, ...]:
        environment_actions = tuple(self.env.unwrapped.actions)
        by_buttons = {
            frozenset(action.buttons): index
            for index, action in enumerate(environment_actions)
        }
        missing = [
            action.name
            for action in actions
            if frozenset(action.buttons) not in by_buttons
        ]
        if missing:
            raise ValueError(
                "Environment action table cannot execute policy actions: "
                + ", ".join(missing)
            )
        return tuple(
            by_buttons[frozenset(action.buttons)]
            for action in actions
        )

    def _state(self, situation: str | None) -> dict[str, Any]:
        self._ensure_open()
        key = situation or self.env.latest_situation
        if key is None or key not in self._states:
            raise KeyError(f"Unknown or expired situation: {key!r}")
        return deepcopy(self._states[key])

    def _frame(self) -> np.ndarray:
        self._ensure_open()
        if self._latest_frame is None:
            raise RuntimeError("Reset the environment before requesting an image")
        return self._latest_frame.copy()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("ZeldaLogicInterface is closed")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _optional_path(value: Any) -> Path | None:
    if value is None or value == "":
        return None
    return _resolve_path(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)
