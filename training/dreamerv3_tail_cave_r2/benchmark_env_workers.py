"""Benchmark serial or spawned-process Zelda environment collection.

This isolates emulator/adapter/IPC throughput from Dreamer model compilation.
The measured driver is the same Embodied driver used by the bounded ``train``
script, including one spawned process per environment in process mode.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from training.dreamerv3_tail_cave_r2.adapter import ZeldaEmbodiedEnv
from training.dreamerv3_tail_cave_r2.launcher import (
    REPO_ROOT,
    _verify_upstream,
    configure_worker_settings,
    worker_seed,
)
from zelda_env.observations import ObservationConfig
from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)
from zelda_env.tasks import TAIL_CAVE_ROOM2_ACTIONS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=_positive_int, default=1)
    parser.add_argument("--mode", choices=("serial", "process"), default="process")
    parser.add_argument("--steps", type=_positive_int, default=1000)
    parser.add_argument("--warmup-steps", type=_nonnegative_int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-seed", type=int, default=12345)
    parser.add_argument("--dreamer-root", type=Path, default=REPO_ROOT / ".vendor" / "dreamerv3")
    parser.add_argument("--rom-path", type=Path, default=DEFAULT_ROM_PATH)
    parser.add_argument("--sym-path", type=Path, default=DEFAULT_SYMBOL_PATH)
    parser.add_argument("--state-path", type=Path, default=DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    settings = configure_worker_settings(args.workers, args.mode)
    dreamer_root = args.dreamer_root.resolve()
    _verify_upstream(dreamer_root)
    sys.path.insert(0, str(dreamer_root))

    import embodied

    constructors = [
        partial(
            _make_env,
            index,
            rom_path=args.rom_path,
            sym_path=args.sym_path,
            state_path=args.state_path,
            seed=args.seed,
        )
        for index in range(settings.count)
    ]
    driver = embodied.Driver(
        constructors,
        parallel=settings.effective_mode == "process",
    )
    rng = np.random.default_rng(args.policy_seed)

    def policy(carry, observation):
        batch_size = len(observation["is_first"])
        actions = rng.integers(
            0,
            len(TAIL_CAVE_ROOM2_ACTIONS),
            size=batch_size,
            dtype=np.int32,
        )
        return carry, {"action": actions}, {}

    measured = 0
    episode_ends = 0
    successes = 0

    def record(transition, worker):
        del worker
        nonlocal measured, episode_ends, successes
        measured += 1
        if bool(transition["is_last"]):
            episode_ends += 1
            successes += int(bool(transition["log/success"]))

    try:
        if args.warmup_steps:
            driver(policy, steps=args.warmup_steps)
        driver.on_step(record)
        started = time.perf_counter()
        driver(policy, steps=args.steps)
        duration = time.perf_counter() - started
    finally:
        driver.close()

    result: dict[str, Any] = {
        "workers": settings.count,
        "mode": settings.effective_mode,
        "start_method": settings.start_method,
        "requested_transitions": args.steps,
        "measured_transitions": measured,
        "duration_seconds": duration,
        "transitions_per_second": measured / duration,
        "emulator_frames_per_second": measured * 4 / duration,
        "episode_ends": episode_ends,
        "successes": successes,
        "base_seed": args.seed,
        "worker_seeds": [worker_seed(args.seed, index) for index in range(settings.count)],
        "policy_seed": args.policy_seed,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


def _make_env(
    index: int,
    *,
    rom_path: Path,
    sym_path: Path,
    state_path: Path,
    seed: int,
) -> ZeldaEmbodiedEnv:
    return ZeldaEmbodiedEnv(
        rom_path=rom_path,
        sym_path=sym_path,
        initial_state_path=state_path,
        seed=worker_seed(seed, index),
        observation_config=ObservationConfig.pixel_only(),
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
