"""Load a DreamerV3 checkpoint for single-step interactive inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np

from training.dreamerv3_tail_cave_r2.accelerator import (
    configure_accelerator,
    validate_accelerator,
)
from training.dreamerv3_tail_cave_r2.compat import apply as apply_compatibility
from training.dreamerv3_tail_cave_r2.evaluate import (
    _input_mode_from_metadata,
    _latest_checkpoint,
)
from training.dreamerv3_tail_cave_r2.launcher import REPO_ROOT, _verify_upstream
from training.dreamerv3_tail_cave_r2.prefill import RandomPrefillAgent
from zelda_env.actions import ActionSpec
from zelda_env.observations import (
    define_input_space,
    encode_input,
    observation_config_for_mode,
)
from zelda_env.tasks import TAIL_CAVE_ROOM2_ACTIONS


@dataclass(frozen=True)
class DreamerPolicyConfig:
    """Paths and backend selection for an interactive Dreamer policy."""

    run_dir: Path
    checkpoint: Path | None = None
    accelerator: str = "auto"
    device: str = "0"
    input_mode: str | None = None
    dreamer_root: Path = REPO_ROOT / ".vendor" / "dreamerv3"

    @classmethod
    def from_value(
        cls, value: str | Mapping[str, Any]
    ) -> "DreamerPolicyConfig":
        if isinstance(value, str):
            parsed = json.loads(value)
            if not isinstance(parsed, Mapping):
                raise TypeError("Policy configuration JSON must contain an object")
            payload = parsed
        elif isinstance(value, Mapping):
            payload = value
        else:
            raise TypeError("Policy configuration must be JSON text or a mapping")

        allowed = {
            "run_dir",
            "checkpoint",
            "accelerator",
            "device",
            "input_mode",
            "dreamer_root",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown policy configuration fields: {sorted(unknown)}")
        if not payload.get("run_dir"):
            raise ValueError("Policy configuration requires run_dir")
        run_dir = _resolve_path(payload["run_dir"])
        checkpoint_value = payload.get("checkpoint")
        return cls(
            run_dir=run_dir,
            checkpoint=(
                _resolve_path(checkpoint_value, base=run_dir)
                if checkpoint_value
                else None
            ),
            accelerator=str(payload.get("accelerator", "auto")),
            device=str(payload.get("device", "0")),
            input_mode=(
                str(payload["input_mode"]) if payload.get("input_mode") else None
            ),
            dreamer_root=_resolve_path(
                payload.get("dreamer_root", REPO_ROOT / ".vendor" / "dreamerv3")
            ),
        )


@dataclass(frozen=True)
class PolicyDecision:
    """One checkpoint-selected action before it is applied to an environment."""

    index: int
    action: ActionSpec


class DreamerPolicyRuntime:
    """A restored Dreamer policy with recurrent state for one live session.

    The runtime builds only the Dreamer agent and its spaces. It does not create
    another emulator: callers provide the current RGB frame and schema state,
    then apply the returned logical button set to their existing environment.
    """

    actions = TAIL_CAVE_ROOM2_ACTIONS

    def __init__(self, config: DreamerPolicyConfig) -> None:
        self.config = config
        configure_accelerator(config.accelerator, config.device)
        _verify_upstream(config.dreamer_root)
        dreamer_root = str(config.dreamer_root)
        if dreamer_root not in sys.path:
            sys.path.insert(0, dreamer_root)
        apply_compatibility()
        self.accelerator = validate_accelerator(
            config.accelerator,
            config.device,
        )

        import elements
        from dreamerv3 import main as dreamer_main

        config_path = config.run_dir / "config.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"Dreamer run config not found: {config_path}")
        dreamer_config = elements.Config.load(config_path)
        dreamer_config = elements.Config({
            **dreamer_config.flat,
            "jax.platform": self.accelerator.resolved,
            "jax.profiler": False,
        })
        self.input_mode = (
            config.input_mode or _input_mode_from_metadata(config.run_dir)
        )
        self.observation_config = observation_config_for_mode(self.input_mode)

        previous_make_env = dreamer_main.make_env
        dreamer_main.make_env = self._space_env_factory(
            dreamer_main,
            elements,
        )
        try:
            agent = RandomPrefillAgent(
                dreamer_main.make_agent(dreamer_config),
                steps=5000,
                action_count=len(self.actions),
                seed=int(dreamer_config.seed),
            )
        finally:
            dreamer_main.make_env = previous_make_env

        self.checkpoint = config.checkpoint or _latest_checkpoint(config.run_dir)
        if not self.checkpoint.is_dir():
            raise FileNotFoundError(f"Dreamer checkpoint not found: {self.checkpoint}")
        checkpointer = elements.Checkpoint()
        checkpointer.agent = agent
        checkpointer.load(self.checkpoint, keys=["agent"])
        self._agent = agent
        self._carry: Any = None
        self._is_first = True
        self.reset()

    @classmethod
    def from_value(
        cls, value: str | Mapping[str, Any]
    ) -> "DreamerPolicyRuntime":
        return cls(DreamerPolicyConfig.from_value(value))

    def reset(self) -> None:
        """Reset recurrent policy state for a newly reset emulator episode."""

        self._carry = self._agent.init_policy(1)
        self._is_first = True

    def decide(
        self,
        pixels: Any,
        state_or_info: Mapping[str, Any],
        *,
        reward: float = 0.0,
        terminated: bool = False,
        truncated: bool = False,
    ) -> PolicyDecision:
        """Select one action from the current frame without stepping PyBoy."""

        observation = encode_input(
            pixels,
            state_or_info,
            self.observation_config,
        )
        observation.update({
            "reward": np.float32(0.0 if self._is_first else reward),
            "is_first": bool(self._is_first),
            "is_last": bool(terminated or truncated),
            "is_terminal": bool(terminated),
        })
        batched = {
            key: np.expand_dims(np.asarray(value), axis=0)
            for key, value in observation.items()
        }
        self._carry, actions, _ = self._agent.policy(
            self._carry,
            batched,
            mode="eval",
        )
        index = int(np.asarray(actions["action"]).reshape(-1)[0])
        if not 0 <= index < len(self.actions):
            raise RuntimeError(f"Dreamer selected invalid action index {index}")
        self._is_first = False
        return PolicyDecision(index=index, action=self.actions[index])

    def status(self) -> dict[str, Any]:
        return {
            "loaded": True,
            "run_dir": str(self.config.run_dir),
            "checkpoint": str(self.checkpoint),
            "input_mode": self.input_mode,
            "action_count": len(self.actions),
            "accelerator": asdict(self.accelerator),
        }

    def close(self) -> None:
        """Release references to compiled policy state."""

        self._carry = None
        self._agent = None

    def _space_env_factory(self, dreamer_main, elements):
        observation_space = define_input_space(self.observation_config)

        def make_env(dreamer_config, index, **overrides):
            del index, overrides
            adapter = _PolicySpaceEnv(
                observation_space,
                len(self.actions),
                elements,
            )
            return dreamer_main.wrap_env(adapter, dreamer_config)

        return make_env


class _PolicySpaceEnv:
    """Space-only Embodied environment used while constructing the agent."""

    def __init__(self, observation_space, action_count: int, elements) -> None:
        self.obs_space = {
            **{
                key: elements.Space(
                    value.dtype,
                    value.shape,
                    value.low,
                    value.high,
                )
                for key, value in observation_space.spaces.items()
            },
            "reward": elements.Space(np.float32, ()),
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
        }
        self.act_space = {
            "action": elements.Space(np.int32, (), 0, action_count),
            "reset": elements.Space(bool),
        }

    def close(self) -> None:
        pass


def _resolve_path(value: str | Path, *, base: Path = REPO_ROOT) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve()
