"""Backend-neutral JAX accelerator selection, validation, and diagnostics.

This module intentionally does not import JAX at module import time.  The
launcher must configure device visibility and ``JAX_PLATFORMS`` before JAX or
DreamerV3 initializes a backend.  Keeping that ordering in one small module
also makes CPU, CUDA, and ROCm behavior independently testable.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.metadata
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, MutableMapping, Sequence


ACCELERATORS = ("auto", "cpu", "cuda", "rocm")
ROCM_VERSION = "7.14.0"
ROCM_GFX_TARGET = "gfx1151"
JAX_PACKAGE_NAMES = (
    "jax",
    "jaxlib",
    "jax-cuda12-plugin",
    "jax-cuda12-pjrt",
    "jax-rocm7-plugin",
    "jax-rocm7-pjrt",
    "rocm",
    "rocm-sdk-core",
    "rocm-sdk-libraries",
    "rocm-sdk-device-gfx1151",
)


@dataclass(frozen=True)
class AcceleratorRuntime:
    """Validated JAX accelerator information for one process."""

    requested: str
    resolved: str
    device_selector: str
    default_backend: str
    device_platforms: tuple[str, ...]
    devices: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


def add_accelerator_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared accelerator and device-selection CLI arguments."""

    parser.add_argument(
        "--accelerator",
        choices=ACCELERATORS,
        default="auto",
        help=(
            "JAX backend. Explicit cpu/cuda/rocm rejects fallback; auto accepts "
            "the backend selected by the installed JAX plugins"
        ),
    )
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument(
        "--device",
        default="0",
        help="Comma-separated device IDs exposed to CUDA or ROCm",
    )
    device_group.add_argument(
        "--gpu",
        dest="device",
        help="Deprecated compatibility alias for --device",
    )


def configure_accelerator(
    requested: str,
    device_selector: str,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """Configure a JAX backend before importing JAX.

    ``JAX_PLATFORMS`` makes explicit requests strict: a missing plugin or
    unusable device fails during JAX initialization instead of quietly using
    the CPU. ``auto`` deliberately leaves backend selection to JAX.
    """

    if requested not in ACCELERATORS:
        raise ValueError(f"Unknown accelerator: {requested!r}")
    if not device_selector:
        raise ValueError("Device selector must not be empty")
    target = os.environ if environ is None else environ
    target.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if requested == "cpu":
        target["JAX_PLATFORMS"] = "cpu"
    elif requested == "cuda":
        target["JAX_PLATFORMS"] = "cuda"
        target["CUDA_VISIBLE_DEVICES"] = device_selector
    elif requested == "rocm":
        target["JAX_PLATFORMS"] = "rocm"
        target["ROCR_VISIBLE_DEVICES"] = device_selector
        target["HIP_VISIBLE_DEVICES"] = device_selector


def validate_accelerator(
    requested: str,
    device_selector: str,
    *,
    jax_module: Any | None = None,
) -> AcceleratorRuntime:
    """Initialize JAX, classify its devices, and reject backend fallback."""

    if requested not in ACCELERATORS:
        raise ValueError(f"Unknown accelerator: {requested!r}")
    if jax_module is None:
        import jax as jax_module

    devices = tuple(jax_module.devices())
    if not devices:
        raise RuntimeError("JAX initialized without any devices")
    default_backend = str(jax_module.default_backend()).lower()
    platforms = tuple(str(device.platform).lower() for device in devices)
    resolved = classify_accelerator(
        default_backend,
        platforms,
        device_identities=tuple(map(str, devices)),
    )
    if requested != "auto" and resolved != requested:
        raise RuntimeError(
            f"Requested JAX accelerator {requested!r}, but initialized "
            f"{resolved!r} ({', '.join(map(str, devices))}). Refusing silent "
            "backend fallback."
        )
    return AcceleratorRuntime(
        requested=requested,
        resolved=resolved,
        device_selector=device_selector,
        default_backend=default_backend,
        device_platforms=platforms,
        devices=tuple(map(str, devices)),
    )


def classify_accelerator(
    default_backend: str,
    platforms: Sequence[str],
    *,
    device_identities: Sequence[str] = (),
) -> str:
    """Map JAX backend/device platform names to the public accelerator names."""

    names = {
        str(default_backend).lower(),
        *(str(item).lower() for item in platforms),
        *(str(item).lower() for item in device_identities),
    }
    if any("rocm" in name for name in names):
        return "rocm"
    if any("cuda" in name for name in names):
        return "cuda"
    if names == {"cpu"} or "cpu" in names and not names.intersection({"gpu"}):
        return "cpu"
    if "gpu" in names:
        # Modern JAX devices report cuda/rocm. An unqualified legacy "gpu"
        # cannot be safely attributed to one vendor.
        return "gpu"
    return str(default_backend).lower()


def package_versions() -> dict[str, str | None]:
    """Return installed JAX backend package versions without importing JAX."""

    result: dict[str, str | None] = {}
    for name in JAX_PACKAGE_NAMES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def detect_install_accelerator() -> str:
    """Choose a bootstrap profile from installed plugins, then host devices."""

    packages = package_versions()
    if packages["jax-rocm7-plugin"] is not None:
        return "rocm"
    if packages["jax-cuda12-plugin"] is not None:
        return "cuda"
    if Path("/dev/kfd").exists():
        return "rocm"
    if _command_succeeds(("nvidia-smi", "-L")):
        return "cuda"
    return "cpu"


def requirement_lock(package_dir: Path, accelerator: str) -> Path:
    """Return the platform-specific compiled requirements file."""

    if accelerator not in {"cpu", "cuda", "rocm"}:
        raise ValueError(f"Concrete accelerator required, got {accelerator!r}")
    return package_dir / f"requirements-{accelerator}.txt"


def diagnostic_metadata(runtime: AcceleratorRuntime) -> dict[str, Any]:
    """Collect concise, backend-neutral accelerator diagnostics."""

    probes: dict[str, str] = {}
    if runtime.resolved == "cuda":
        probes["nvidia_smi"] = _command_output((
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ))
    elif runtime.resolved == "rocm":
        probes["rocm_smi"] = _command_output((
            "rocm-smi",
            "--showproductname",
            "--showdriverversion",
            "--showmeminfo",
            "vram",
        ))
        probes["rocminfo"] = _command_output(("rocminfo",))
    return {
        **runtime.as_dict(),
        "packages": package_versions(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "JAX_PLATFORMS",
                "CUDA_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
            )
        },
        "system_probes": probes,
    }


def _command_succeeds(command: Sequence[str]) -> bool:
    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False
    return True


def _command_output(command: Sequence[str], *, limit: int = 16_000) -> str:
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"
    output = result.stdout.strip()
    if len(output) > limit:
        output = output[:limit] + "\n...[truncated]"
    return output
