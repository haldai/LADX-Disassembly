"""Evaluate uniformly random actions on the Tail Cave room 2 task."""

from __future__ import annotations

import argparse
import json
import random

from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)
from zelda_env.tasks import make_tail_cave_room2_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rom-path", default=DEFAULT_ROM_PATH)
    parser.add_argument("--sym-path", default=DEFAULT_SYMBOL_PATH)
    parser.add_argument("--state-path", default=DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    env = make_tail_cave_room2_env(
        rom_path=args.rom_path,
        sym_path=args.sym_path,
        initial_state_path=args.state_path,
    )
    outcomes: dict[str, int] = {}
    successes: list[int] = []
    returns: list[float] = []
    try:
        for _ in range(args.episodes):
            env.reset()
            episode_return = 0.0
            while True:
                action = rng.randrange(env.action_space.n)
                _, reward, terminated, truncated, info = env.step(action)
                episode_return += reward
                if terminated or truncated:
                    outcome = info["task"]["outcome"]
                    outcomes[outcome] = outcomes.get(outcome, 0) + 1
                    if outcome == "success":
                        successes.append(info["task"]["elapsed_steps"])
                    returns.append(episode_return)
                    break
    finally:
        env.close()
    result = {
        "episodes": args.episodes,
        "seed": args.seed,
        "success_rate": len(successes) / args.episodes,
        "median_success_steps": sorted(successes)[len(successes) // 2] if successes else None,
        "mean_return": sum(returns) / len(returns),
        "outcomes": outcomes,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
