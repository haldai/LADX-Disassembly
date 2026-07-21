"""Validate saved emulator states against schema v3 and semantic observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from zelda_env.env import ZeldaEnv
from zelda_env.observations import ObservationConfig, define_input_space, encode_input
from zelda_env.paths import DEFAULT_ROM_PATH, DEFAULT_SYMBOL_PATH, PROJECT_ROOT
from zelda_env.schema import validate_state_schema


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states-dir", type=Path, default=PROJECT_ROOT / "save_states")
    parser.add_argument("--rom-path", type=Path, default=DEFAULT_ROM_PATH)
    parser.add_argument("--sym-path", type=Path, default=DEFAULT_SYMBOL_PATH)
    args = parser.parse_args(argv)

    paths = sorted(args.states_dir.glob("*.state"))
    if not paths:
        parser.error(f"no .state files found under {args.states_dir}")
    config = ObservationConfig.semantic_only()
    observation_space = define_input_space(config)
    failures = []
    env = ZeldaEnv(rom_path=args.rom_path, sym_path=args.sym_path)
    try:
        for path in paths:
            pixels, info = env.reset(options={"state": path.read_bytes()})
            schema_errors = validate_state_schema(info["state"])
            observation = encode_input(pixels, info, config)
            observation_valid = observation_space.contains(observation)
            if schema_errors or not observation_valid:
                failures.append({
                    "path": str(path),
                    "schema_errors": schema_errors,
                    "observation_valid": observation_valid,
                })
    finally:
        env.close()
    result = {
        "states_dir": str(args.states_dir),
        "states": len(paths),
        "passed": len(paths) - len(failures),
        "failed": len(failures),
        "failures": failures,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
