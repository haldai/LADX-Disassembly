from __future__ import annotations

from pathlib import Path

import pytest

from training.dreamerv3_tail_cave_r2.accelerator import (
    AcceleratorRuntime,
    classify_accelerator,
    configure_accelerator,
    diagnostic_metadata,
    requirement_lock,
    validate_accelerator,
)
from training.dreamerv3_tail_cave_r2.bootstrap import _remove_conflicting_plugins


class FakeDevice:
    def __init__(self, platform: str, name: str):
        self.platform = platform
        self.name = name

    def __str__(self) -> str:
        return self.name


class FakeJax:
    def __init__(self, backend: str, devices: list[FakeDevice]):
        self.backend = backend
        self._devices = devices

    def default_backend(self) -> str:
        return self.backend

    def devices(self) -> list[FakeDevice]:
        return self._devices


@pytest.mark.parametrize(
    ("backend", "platforms", "expected"),
    (
        ("cpu", ("cpu",), "cpu"),
        ("cuda", ("cuda",), "cuda"),
        ("rocm", ("rocm",), "rocm"),
    ),
)
def test_accelerator_classification(backend, platforms, expected):
    assert classify_accelerator(backend, platforms) == expected


def test_generic_jax_gpu_platform_uses_the_device_identity():
    assert classify_accelerator(
        "gpu",
        ("gpu",),
        device_identities=("RocmDevice(id=0)",),
    ) == "rocm"


def test_configuration_sets_backend_specific_visibility():
    rocm_environment = {}
    configure_accelerator("rocm", "1,2", environ=rocm_environment)
    assert rocm_environment == {
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "JAX_PLATFORMS": "rocm",
        "ROCR_VISIBLE_DEVICES": "1,2",
        "HIP_VISIBLE_DEVICES": "1,2",
    }

    cuda_environment = {}
    configure_accelerator("cuda", "3", environ=cuda_environment)
    assert cuda_environment["JAX_PLATFORMS"] == "cuda"
    assert cuda_environment["CUDA_VISIBLE_DEVICES"] == "3"

    auto_environment = {}
    configure_accelerator("auto", "0", environ=auto_environment)
    assert "JAX_PLATFORMS" not in auto_environment


def test_explicit_backend_rejects_silent_cpu_fallback():
    fake_jax = FakeJax("cpu", [FakeDevice("cpu", "TFRT_CPU_0")])
    with pytest.raises(RuntimeError, match="Refusing silent backend fallback"):
        validate_accelerator("rocm", "0", jax_module=fake_jax)


def test_runtime_is_json_serializable_and_diagnostics_are_backend_neutral():
    fake_jax = FakeJax("rocm", [FakeDevice("rocm", "RocmDevice(id=0)")])
    runtime = validate_accelerator("rocm", "0", jax_module=fake_jax)

    assert runtime == AcceleratorRuntime(
        requested="rocm",
        resolved="rocm",
        device_selector="0",
        default_backend="rocm",
        device_platforms=("rocm",),
        devices=("RocmDevice(id=0)",),
    )
    metadata = diagnostic_metadata(runtime)
    assert metadata["resolved"] == "rocm"
    assert "jax-rocm7-plugin" in metadata["packages"]
    assert set(metadata["system_probes"]) == {"rocm_smi", "rocminfo"}


def test_requirement_locks_are_accelerator_specific():
    package_dir = Path("/project/training")
    assert requirement_lock(package_dir, "cpu").name == "requirements-cpu.txt"
    assert requirement_lock(package_dir, "cuda").name == "requirements-cuda.txt"
    assert requirement_lock(package_dir, "rocm").name == "requirements-rocm.txt"
    with pytest.raises(ValueError, match="Concrete accelerator"):
        requirement_lock(package_dir, "auto")


def test_bootstrap_removes_only_conflicting_jax_plugins(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "training.dreamerv3_tail_cave_r2.bootstrap.subprocess.check_call",
        calls.append,
    )

    _remove_conflicting_plugins(Path("/project/.venv/bin/python"), "rocm")

    assert calls == [[
        "/project/.venv/bin/python",
        "-m",
        "pip",
        "uninstall",
        "--yes",
        "jax-cuda12-plugin",
        "jax-cuda12-pjrt",
    ]]


def test_rocm_locks_pin_matching_runtime_and_jax_plugins():
    package_dir = (
        Path(__file__).resolve().parents[1]
        / "training"
        / "dreamerv3_tail_cave_r2"
    )
    runtime = (package_dir / "requirements-rocm-runtime.txt").read_text()
    application = (package_dir / "requirements-rocm.txt").read_text()

    assert "rocm[libraries,device-gfx1151]==7.14.0" in runtime
    assert "jax==0.10.0" in application
    assert "jaxlib==0.10.0" in application
    assert "jax-rocm7-plugin==0.10.0+rocm7.14.0" in application
    assert "jax-rocm7-pjrt==0.10.0+rocm7.14.0" in application
    assert "0.10.0.post1" not in application
