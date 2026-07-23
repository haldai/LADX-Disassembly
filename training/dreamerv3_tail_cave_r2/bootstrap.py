"""Install DreamerV3 training dependencies into the project virtualenv."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from training.dreamerv3_tail_cave_r2.accelerator import (
    ACCELERATORS,
    detect_install_accelerator,
    requirement_lock,
)


UPSTREAM_URL = "https://github.com/danijar/dreamerv3.git"
UPSTREAM_REVISION = "e3f02248693a79dc8b0ebd62c93683888ddaccfe"
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
BACKEND_PLUGINS = {
    "cuda": ("jax-cuda12-plugin", "jax-cuda12-pjrt"),
    "rocm": ("jax-rocm7-plugin", "jax-rocm7-pjrt"),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=REPO_ROOT / ".venv" / "bin" / "python")
    parser.add_argument("--dreamer-root", type=Path, default=REPO_ROOT / ".vendor" / "dreamerv3")
    parser.add_argument(
        "--accelerator",
        choices=ACCELERATORS,
        default="auto",
        help="Dependency profile; auto uses installed plugins or detected hardware",
    )
    args = parser.parse_args(argv)

    if not args.python.exists():
        raise RuntimeError(f"Project virtualenv Python not found: {args.python}")
    version = subprocess.check_output(
        [str(args.python), "-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"],
        text=True,
    ).strip()
    if version != "3.14":
        raise RuntimeError(f"Bootstrap requires Python 3.14, got {version}")
    accelerator = (
        detect_install_accelerator()
        if args.accelerator == "auto"
        else args.accelerator
    )
    lock = requirement_lock(PACKAGE_DIR, accelerator)
    if not lock.exists():
        raise RuntimeError(f"Requirements lock not found: {lock}")
    _checkout(args.dreamer_root)
    _remove_conflicting_plugins(args.python, accelerator)
    if accelerator == "rocm":
        subprocess.check_call([
            str(args.python),
            "-m",
            "pip",
            "install",
            "-r",
            str(PACKAGE_DIR / "requirements-rocm-runtime.txt"),
        ])
    subprocess.check_call(
        [str(args.python), "-m", "pip", "install", "-r", str(lock)]
    )
    subprocess.check_call([str(args.python), "-m", "pip", "install", "-e", str(REPO_ROOT)])
    print(f"Ready: {args.python} ({accelerator})")


def _remove_conflicting_plugins(python: Path, accelerator: str) -> None:
    """Remove PJRT plugins whose JAX version conflicts with this profile."""

    packages = [
        package
        for backend, names in BACKEND_PLUGINS.items()
        if backend != accelerator
        for package in names
    ]
    subprocess.check_call([
        str(python),
        "-m",
        "pip",
        "uninstall",
        "--yes",
        *packages,
    ])


def _checkout(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", UPSTREAM_URL, str(path)])
    subprocess.check_call(["git", "-C", str(path), "fetch", "origin", UPSTREAM_REVISION])
    subprocess.check_call(["git", "-C", str(path), "checkout", "--detach", UPSTREAM_REVISION])


if __name__ == "__main__":
    main()
