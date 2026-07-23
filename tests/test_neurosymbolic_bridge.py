from __future__ import annotations

from copy import deepcopy
import json
from math import ceil

import gymnasium as gym
import numpy as np
from PIL import Image
import pytest

from neurosymbolic.bootstrap import load_manifest, runtime_environment
from neurosymbolic.bridge import ZeldaBridgeConfig, ZeldaLogicInterface
from zelda_env.actions import DEFAULT_ACTIONS
from zelda_env.schema import empty_ladx_state


class _FakeEnv(gym.Env):
    metadata = {}

    def __init__(self) -> None:
        self.actions = DEFAULT_ACTIONS
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(12, 16, 3),
            dtype=np.uint8,
        )
        self.state = empty_ladx_state(backend="fake")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {
            "state": deepcopy(self.state)
        }

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")
        self.state["meta"]["frame"] += 1
        self.state["sprites"]["player"]["x"] += int(action)
        frame = np.full(self.observation_space.shape, 20 + int(action), dtype=np.uint8)
        return frame, float(action), False, False, {"state": deepcopy(self.state)}

    def press_buttons(self, buttons, duration_ms):
        frames = max(1, ceil(int(duration_ms) * 60 / 1000))
        self.state["meta"]["frame"] += frames
        self.state["sprites"]["player"]["x"] += len(buttons)
        frame = np.full(self.observation_space.shape, 40 + len(buttons), dtype=np.uint8)
        return frame, 0.0, False, False, {
            "state": deepcopy(self.state),
            "events": {
                "action": None,
                "buttons": sorted(buttons),
                "duration_ms": int(duration_ms),
                "frames": frames,
                "manual_control": True,
            },
        }


def test_bridge_lifecycle_json_state_actions_and_png(tmp_path):
    bridge = ZeldaLogicInterface(
        {"history_limit": 2, "include_raw": True},
        env=_FakeEnv(),
    )
    reset = json.loads(bridge.reset_json())
    stepped = json.loads(bridge.step_json(4))

    assert reset["schema_version"] == 3
    assert stepped["reward"] == 4.0
    assert stepped["frame_shape"] == [12, 16, 3]
    assert json.loads(bridge.schema_value_json("sprites.player.x"))["value"] == 4
    missing = json.loads(bridge.schema_value_json("sprites.player.no_such_field"))
    assert missing == {
        "known": False,
        "path": "sprites.player.no_such_field",
        "situation": stepped["situation"],
        "value": None,
    }
    assert len(json.loads(bridge.actions_json())) == len(DEFAULT_ACTIONS)
    interpretation = json.loads(bridge.interpretation_json())
    assert interpretation["situation"] == stepped["situation"]
    assert "raw" in json.loads(bridge.state_json())

    image_path = tmp_path / "latest.png"
    assert bridge.save_frame(str(image_path)) == str(image_path.resolve())
    with Image.open(image_path) as image:
        assert image.size == (16, 12)
        assert image.mode == "RGB"

    assert bridge.close()
    assert bridge.close()


def test_bridge_history_invalid_action_and_session_isolation():
    first = ZeldaLogicInterface({"history_limit": 2}, env=_FakeEnv())
    second = ZeldaLogicInterface({"history_limit": 2}, env=_FakeEnv())
    try:
        expired = json.loads(first.reset_json())["situation"]
        first.step_json(1)
        latest = json.loads(first.step_json(2))["situation"]
        other = json.loads(second.reset_json())["situation"]

        with pytest.raises(KeyError, match="expired"):
            first.state_json(expired)
        with pytest.raises(ValueError, match="invalid action"):
            first.step_json(999)
        assert latest != other
        assert json.loads(first.state_json())["meta"]["frame"] == 2
        assert json.loads(second.state_json())["meta"]["frame"] == 0
    finally:
        first.close()
        second.close()


def test_bridge_timed_button_control_records_a_successor_and_combination():
    bridge = ZeldaLogicInterface({"history_limit": 3}, env=_FakeEnv())
    try:
        reset = json.loads(bridge.reset_json())
        controlled = json.loads(bridge.press_buttons_json('["up","a"]', 100))

        assert controlled["situation"] != reset["situation"]
        assert controlled["reward"] == 0.0
        assert json.loads(bridge.state_json())["meta"]["frame"] == 6
        assert json.loads(bridge.state_json())["sprites"]["player"]["x"] == 2

        with pytest.raises(ValueError, match="UP and DOWN"):
            bridge.press_buttons_json('["up","down"]', 50)
        with pytest.raises(ValueError, match="between 1 and 10000"):
            bridge.press_buttons_json('["up"]', 0)
    finally:
        bridge.close()


def test_bridge_configuration_and_native_dependency_manifest(tmp_path):
    config = ZeldaBridgeConfig.from_value(
        json.dumps(
            {
                "rom_path": "game/test.gbc",
                "sym_path": "game/test.sym",
                "state_path": None,
                "frame_skip": 2,
                "include_raw": False,
            }
        )
    )
    manifest = load_manifest()
    environment = runtime_environment(
        python=tmp_path / ".venv" / "bin" / "python",
        scryneuro_root=tmp_path / "scryneuro",
        python_info={"library": str(tmp_path / "lib" / "libpython3.14.so")},
    )

    assert config.rom_path.name == "test.gbc"
    assert config.state_path is None
    assert config.frame_skip == 2
    assert not config.include_raw
    assert manifest["scryneuro"]["revision"] == "33f0acf0bc8070e8a5458ed5e88d05663a82a3e5"
    assert environment["VIRTUAL_ENV"] == str((tmp_path / ".venv").absolute())
    assert environment["SCRYNEURO_HOME"] == str((tmp_path / "scryneuro").resolve())
