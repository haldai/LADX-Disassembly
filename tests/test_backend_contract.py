import pytest

from zelda_env.backends import pyboy_backend
from zelda_env.backends.base import EmulatorBackend
from zelda_env.backends.pyboy_backend import PyBoyBackend
from zelda_env.env import ZeldaEnv


class ContractBackend:
    platform = "test"
    buttons = ("A",)

    def reset(self): ...

    def close(self): ...

    def press(self, buttons): ...

    def release_all(self): ...

    def advance(self, frames): ...

    def read_u8(self, address):
        return 0

    def read_u16(self, address, *, endian="little"):
        return 0

    def read_bytes(self, address, length):
        return bytes(length)

    def save_state(self):
        return b""

    def load_state(self, data): ...

    def screen_rgb(self):
        return None


def test_backend_protocol_accepts_contract_backend():
    assert isinstance(ContractBackend(), EmulatorBackend)


def test_environment_framerate_is_forwarded_to_backend_pacing():
    class SpeedBackend:
        framerate = None

        def set_framerate(self, frames_per_second):
            self.framerate = float(frames_per_second)
            return self.framerate

    env = object.__new__(ZeldaEnv)
    env.backend = SpeedBackend()
    env.framerate = 0.0

    assert env.set_framerate(30) == 30.0
    assert env.backend.framerate == 30.0
    assert env.set_framerate(0) == 0.0
    assert env.backend.framerate == 0.0
    with pytest.raises(ValueError, match="finite positive"):
        env.set_framerate(float("nan"))


def test_pyboy_backend_paces_fractional_speed_with_monotonic_deadlines(monkeypatch):
    class FakePyBoy:
        ticks = 0
        speed = None

        def set_emulation_speed(self, speed):
            self.speed = speed

        def tick(self):
            self.ticks += 1

    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(pyboy_backend.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(pyboy_backend.time, "sleep", sleep)
    backend = object.__new__(PyBoyBackend)
    backend.pyboy = FakePyBoy()
    backend._framerate = 0.0
    backend._next_frame_deadline = None

    assert backend.set_framerate(30) == 30.0
    backend.advance(3)

    assert backend.pyboy.speed == 0
    assert backend.pyboy.ticks == 3
    assert sum(sleeps) == pytest.approx(0.1)

    assert backend.set_framerate(0) == 0.0
    backend.advance(2)
    assert backend.pyboy.ticks == 5
    assert sum(sleeps) == pytest.approx(0.1)
