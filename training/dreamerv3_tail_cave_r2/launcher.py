"""Launch pinned DreamerV3 against the local Zelda environment."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from training.dreamerv3_tail_cave_r2.accelerator import (
    AcceleratorRuntime,
    add_accelerator_arguments,
    configure_accelerator,
    diagnostic_metadata,
    validate_accelerator,
)
from training.dreamerv3_tail_cave_r2.adapter import ZeldaEmbodiedEnv
from training.dreamerv3_tail_cave_r2.compat import apply as apply_compatibility
from training.dreamerv3_tail_cave_r2.prefill import RandomPrefillAgent
from zelda_env.observations import observation_config_for_mode
from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)
from zelda_env.tasks import TAIL_CAVE_ROOM2_ACTIONS


UPSTREAM_REVISION = "e3f02248693a79dc8b0ebd62c93683888ddaccfe"
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
WORKER_SEED_STRIDE = 100_000
MANAGED_WORKER_FLAGS = ("--run.envs", "--run.debug", "--script")


@dataclass(frozen=True)
class WorkerSettings:
    """Resolved environment-worker topology applied to Dreamer's driver."""

    count: int
    requested_mode: str
    effective_mode: str
    driver_debug: bool
    start_method: str


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dreamer-root", type=Path, default=REPO_ROOT / ".vendor" / "dreamerv3")
    parser.add_argument("--rom-path", type=Path, default=DEFAULT_ROM_PATH)
    parser.add_argument("--sym-path", type=Path, default=DEFAULT_SYMBOL_PATH)
    parser.add_argument(
        "--state-path",
        type=Path,
        default=DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
    )
    parser.add_argument("--logdir", type=Path)
    add_accelerator_arguments(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--model-size", default="size1m")
    parser.add_argument(
        "--input-mode",
        choices=("pixels", "semantic", "hybrid"),
        default="pixels",
        help="Policy inputs; changing this makes checkpoints incompatible",
    )
    parser.add_argument("--random-agent", action="store_true")
    parser.add_argument("--random-prefill-steps", type=int, default=5000)
    parser.add_argument(
        "--env-workers",
        type=_worker_count,
        default=1,
        help="Number of independent PyBoy collection environments (1-64)",
    )
    parser.add_argument(
        "--worker-mode",
        choices=("auto", "serial", "process"),
        default="auto",
        help=(
            "auto uses serial debug mode for one worker and spawned processes "
            "for multiple workers"
        ),
    )
    args, dreamer_args = parser.parse_known_args(argv)
    _reject_managed_worker_overrides(dreamer_args)
    worker_settings = configure_worker_settings(args.env_workers, args.worker_mode)

    configure_accelerator(args.accelerator, args.device)
    dreamer_root = args.dreamer_root.resolve()
    _verify_upstream(dreamer_root)
    sys.path.insert(0, str(dreamer_root))
    apply_compatibility()
    accelerator_runtime = validate_accelerator(args.accelerator, args.device)

    from dreamerv3 import main as dreamer_main

    config = json.loads((PACKAGE_DIR / "config.json").read_text(encoding="utf-8"))
    config["dreamer_configs"] = [args.model_size]
    config["overrides"]["seed"] = args.seed
    config["overrides"]["random_agent"] = args.random_agent
    config["overrides"]["run.envs"] = worker_settings.count
    config["overrides"]["run.debug"] = worker_settings.driver_debug
    config["overrides"]["jax.platform"] = accelerator_runtime.resolved
    if args.steps is not None:
        config["overrides"]["run.steps"] = args.steps
    logdir = args.logdir or _default_logdir(args.seed)
    config["overrides"]["logdir"] = str(logdir)
    observation_config = observation_config_for_mode(args.input_mode)

    def make_env(dreamer_config, index, **overrides):
        del overrides
        env = ZeldaEmbodiedEnv(
            rom_path=args.rom_path,
            sym_path=args.sym_path,
            initial_state_path=args.state_path,
            seed=worker_seed(args.seed, index),
            observation_config=observation_config,
        )
        return dreamer_main.wrap_env(env, dreamer_config)

    upstream_make_agent = dreamer_main.make_agent

    def make_agent(dreamer_config):
        import elements

        dreamer_config = elements.Config({
            **dreamer_config.flat,
            "jax.profiler": False,
        })
        agent = upstream_make_agent(dreamer_config)
        if args.random_agent:
            return agent
        return RandomPrefillAgent(
            agent,
            steps=args.random_prefill_steps,
            action_count=len(TAIL_CAVE_ROOM2_ACTIONS),
            seed=args.seed,
        )

    dreamer_main.make_env = make_env
    dreamer_main.make_agent = make_agent
    final_args = _dreamer_arguments(config) + dreamer_args
    logdir.mkdir(parents=True, exist_ok=True)
    _write_metadata(
        logdir,
        args,
        final_args,
        dreamer_root,
        worker_settings,
        accelerator_runtime,
    )
    dreamer_main.main(final_args)


def resolve_worker_settings(
    count: int,
    requested_mode: str,
    *,
    start_method: str,
) -> WorkerSettings:
    """Resolve worker CLI choices into Dreamer's process/debug configuration."""

    count = _worker_count(str(count))
    if requested_mode not in {"auto", "serial", "process"}:
        raise ValueError(f"Unknown worker mode: {requested_mode!r}")
    effective_mode = (
        "process" if requested_mode == "auto" and count > 1 else
        "serial" if requested_mode == "auto" else
        requested_mode
    )
    if effective_mode == "process" and start_method != "spawn":
        raise RuntimeError(
            "Process workers require multiprocessing start method 'spawn' to "
            f"avoid inheriting initialized JAX/PyBoy state; found {start_method!r}"
        )
    return WorkerSettings(
        count=count,
        requested_mode=requested_mode,
        effective_mode=effective_mode,
        driver_debug=effective_mode == "serial",
        start_method=start_method,
    )


def configure_worker_settings(count: int, requested_mode: str) -> WorkerSettings:
    """Resolve settings and explicitly select spawn before JAX initialization."""

    effective_mode = (
        "process" if requested_mode == "process" or requested_mode == "auto" and count > 1
        else "serial"
    )
    if effective_mode == "process":
        multiprocessing.set_start_method("spawn", force=True)
    return resolve_worker_settings(
        count,
        requested_mode,
        start_method=multiprocessing.get_start_method(),
    )


def worker_seed(base_seed: int, index: int) -> int:
    """Return the deterministic seed assigned to one environment worker."""

    if index < 0:
        raise ValueError("Worker index must be non-negative")
    return int(base_seed) + int(index) * WORKER_SEED_STRIDE


def _worker_count(value: str) -> int:
    count = int(value)
    if not 1 <= count <= 64:
        raise argparse.ArgumentTypeError("env workers must be between 1 and 64")
    return count


def _reject_managed_worker_overrides(arguments: list[str]) -> None:
    for argument in arguments:
        flag = argument.split("=", 1)[0]
        if flag in MANAGED_WORKER_FLAGS:
            raise ValueError(
                f"{flag} is managed by --env-workers/--worker-mode; "
                "use the launcher options instead"
            )


def _dreamer_arguments(config: dict[str, Any]) -> list[str]:
    result = ["--configs", *config["dreamer_configs"]]
    for key, value in config["overrides"].items():
        result.extend((f"--{key}", _flag_value(value)))
    return result


def _flag_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, list):
        return ",".join(map(str, value))
    return str(value)


def _verify_upstream(path: Path) -> None:
    if not (path / ".git").exists():
        raise RuntimeError(f"Pinned DreamerV3 checkout not found at {path}; run bootstrap.py")
    revision = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_REVISION:
        raise RuntimeError(f"Expected DreamerV3 {UPSTREAM_REVISION}, found {revision}")


def _default_logdir(seed: int) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return REPO_ROOT / "runs" / "dreamerv3_tail_cave_r2" / f"seed{seed}-{stamp}"


def _write_metadata(
    logdir: Path,
    args: argparse.Namespace,
    dreamer_args: list[str],
    dreamer_root: Path,
    worker_settings: WorkerSettings,
    accelerator_runtime: AcceleratorRuntime,
) -> None:
    import numpy

    packages = {}
    for name in ("numpy", "pyboy", "gymnasium"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    accelerator = diagnostic_metadata(accelerator_runtime)
    packages.update(accelerator.pop("packages"))
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "packages": packages,
        "accelerator": accelerator,
        # Retained for readers of metadata written before accelerator profiles.
        "jax_devices": list(accelerator_runtime.devices),
        "dreamerv3_revision": UPSTREAM_REVISION,
        "dreamerv3_root": str(dreamer_root),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
        "input_mode": args.input_mode,
        "environment_workers": {
            "count": worker_settings.count,
            "requested_mode": worker_settings.requested_mode,
            "effective_mode": worker_settings.effective_mode,
            "driver_debug": worker_settings.driver_debug,
            "start_method": worker_settings.start_method,
            "seed_stride": WORKER_SEED_STRIDE,
            "seeds": [
                worker_seed(args.seed, index)
                for index in range(worker_settings.count)
            ],
        },
        "numpy_version": numpy.__version__,
        "rom_sha256": _sha256(args.rom_path),
        "state_sha256": _sha256(args.state_path),
        "arguments": dreamer_args,
    }
    (logdir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
