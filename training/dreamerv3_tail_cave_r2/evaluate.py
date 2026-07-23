"""Evaluate a DreamerV3 checkpoint for a fixed number of Zelda episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from training.dreamerv3_tail_cave_r2.accelerator import (
    add_accelerator_arguments,
    configure_accelerator,
    validate_accelerator,
)
from training.dreamerv3_tail_cave_r2.adapter import ZeldaEmbodiedEnv
from training.dreamerv3_tail_cave_r2.compat import apply as apply_compatibility
from training.dreamerv3_tail_cave_r2.launcher import REPO_ROOT, UPSTREAM_REVISION, _verify_upstream
from training.dreamerv3_tail_cave_r2.prefill import RandomPrefillAgent
from zelda_env.observations import observation_config_for_mode
from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)
from zelda_env.tasks import TAIL_CAVE_ROOM2_ACTIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    add_accelerator_arguments(parser)
    parser.add_argument("--input-mode", choices=("pixels", "semantic", "hybrid"))
    parser.add_argument("--dreamer-root", type=Path, default=REPO_ROOT / ".vendor" / "dreamerv3")
    parser.add_argument("--rom-path", type=Path, default=DEFAULT_ROM_PATH)
    parser.add_argument("--sym-path", type=Path, default=DEFAULT_SYMBOL_PATH)
    parser.add_argument(
        "--state-path",
        type=Path,
        default=DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
    )
    args = parser.parse_args()

    configure_accelerator(args.accelerator, args.device)
    _verify_upstream(args.dreamer_root.resolve())
    sys.path.insert(0, str(args.dreamer_root.resolve()))
    apply_compatibility()
    accelerator_runtime = validate_accelerator(args.accelerator, args.device)

    import elements
    import embodied
    from dreamerv3 import main as dreamer_main

    config = elements.Config.load(args.run_dir / "config.yaml")
    config = elements.Config({
        **config.flat,
        "jax.platform": accelerator_runtime.resolved,
        "jax.profiler": False,
    })
    input_mode = args.input_mode or _input_mode_from_metadata(args.run_dir)
    observation_config = observation_config_for_mode(input_mode)

    def make_env(dreamer_config, index, **overrides):
        del overrides
        env = ZeldaEmbodiedEnv(
            rom_path=args.rom_path,
            sym_path=args.sym_path,
            initial_state_path=args.state_path,
            seed=int(dreamer_config.seed) + index * 100_000,
            observation_config=observation_config,
        )
        return dreamer_main.wrap_env(env, dreamer_config)

    dreamer_main.make_env = make_env
    agent = RandomPrefillAgent(
        dreamer_main.make_agent(config),
        steps=5000,
        action_count=len(TAIL_CAVE_ROOM2_ACTIONS),
        seed=int(config.seed),
    )
    checkpoint = args.checkpoint or _latest_checkpoint(args.run_dir)
    cp = elements.Checkpoint()
    cp.agent = agent
    cp.load(checkpoint, keys=["agent"])

    episodes: list[dict[str, float | int | bool]] = []
    current = {"score": 0.0, "steps": 0}

    def record(transition, worker):
        del worker
        nonlocal current
        if transition["is_first"]:
            current = {"score": 0.0, "steps": 0}
        else:
            current["score"] += float(transition["reward"])
            current["steps"] += 1
        if transition["is_last"]:
            success = bool(transition["log/success"])
            episodes.append({
                **current,
                "success": success,
                "terminal": bool(transition["is_terminal"]),
                "room_departure": bool(transition["log/room_departure"]),
                "death": bool(transition["log/death"]),
            })

    driver = embodied.Driver([lambda: make_env(config, 0)], parallel=False)
    driver.on_step(record)
    driver.reset(agent.init_policy)
    policy = lambda *policy_args: agent.policy(*policy_args, mode="eval")
    try:
        while len(episodes) < args.episodes:
            driver(policy, episodes=1)
    finally:
        driver.close()

    successful_steps = sorted(int(ep["steps"]) for ep in episodes if ep["success"])
    result = {
        "run_dir": str(args.run_dir),
        "checkpoint": str(checkpoint),
        "dreamerv3_revision": UPSTREAM_REVISION,
        "episodes": len(episodes),
        "success_rate": len(successful_steps) / len(episodes),
        "median_success_steps": (
            successful_steps[len(successful_steps) // 2] if successful_steps else None
        ),
        "mean_return": float(np.mean([ep["score"] for ep in episodes])),
        "room_departures": sum(bool(ep["room_departure"]) for ep in episodes),
        "deaths": sum(bool(ep["death"]) for ep in episodes),
        "false_successes": sum(
            bool(ep["success"] and ep["room_departure"]) for ep in episodes
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


def _latest_checkpoint(run_dir: Path) -> Path:
    name = (run_dir / "ckpt" / "latest").read_text(encoding="utf-8").strip()
    return run_dir / "ckpt" / name


def _input_mode_from_metadata(run_dir: Path) -> str:
    path = run_dir / "run_metadata.json"
    if not path.exists():
        return "pixels"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    return str(metadata.get("input_mode", "pixels"))


if __name__ == "__main__":
    main()
