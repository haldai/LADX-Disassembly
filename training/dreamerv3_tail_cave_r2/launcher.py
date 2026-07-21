"""Launch pinned DreamerV3 against the local Zelda environment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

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
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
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
    args, dreamer_args = parser.parse_known_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    dreamer_root = args.dreamer_root.resolve()
    _verify_upstream(dreamer_root)
    sys.path.insert(0, str(dreamer_root))
    apply_compatibility()

    from dreamerv3 import main as dreamer_main

    config = json.loads((PACKAGE_DIR / "config.json").read_text(encoding="utf-8"))
    config["dreamer_configs"] = [args.model_size]
    config["overrides"]["seed"] = args.seed
    config["overrides"]["random_agent"] = args.random_agent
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
            seed=args.seed + index * 100_000,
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
    _write_metadata(logdir, args, final_args, dreamer_root)
    dreamer_main.main(final_args)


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
) -> None:
    import jax
    import numpy

    packages = {}
    for name in ("jax", "jaxlib", "jax-cuda12-plugin", "numpy", "pyboy", "gymnasium"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        nvidia_smi = subprocess.check_output(["nvidia-smi"], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        nvidia_smi = f"unavailable: {exc}"
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "packages": packages,
        "jax_devices": [str(device) for device in jax.devices()],
        "dreamerv3_revision": UPSTREAM_REVISION,
        "dreamerv3_root": str(dreamer_root),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "input_mode": args.input_mode,
        "numpy_version": numpy.__version__,
        "rom_sha256": _sha256(args.rom_path),
        "state_sha256": _sha256(args.state_path),
        "arguments": dreamer_args,
        "nvidia_smi": nvidia_smi,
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
