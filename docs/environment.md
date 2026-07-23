# Zelda Environment Runtime

`zelda_env` is a Gymnasium-compatible Link's Awakening DX environment backed by
PyBoy. The runtime uses the already compiled game artifacts under `game/`; RGBDS
and the LADX build tree are not required for training.

## Installation

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
```

The core lock installs Gymnasium, NumPy, Pillow, PyBoy, pytest, and this package.
DreamerV3/JAX dependencies have separate CPU, CUDA, and ROCm locks:

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap --accelerator cpu
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap --accelerator cuda
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap --accelerator rocm
```

Choose one active profile per environment. Bootstrap removes conflicting JAX
PJRT plugins before installing the requested lock. The ROCm profile targets
native Linux, ROCm 7.14, and the Ryzen AI Max+ 395's `gfx1151` GPU. System
driver/kernel prerequisites are documented in [training.md](training.md).

## Runtime Files

- `game/rom/ladx.gbc`: compiled ROM.
- `game/symbols/ladx.sym`: memory symbols consumed by the state extractor.
- `game/states/tail_cave_room2.state`: canonical Tail Cave room-2 reset.
- `save_states/*.state`: complete collection of recorded curriculum/debug
  states retained for later task development.

The exact default paths live in `zelda_env/paths.py` and may be overridden by
every CLI.

## Base Environment

```python
from zelda_env.env import ZeldaEnv
from zelda_env.paths import (
    DEFAULT_ROM_PATH,
    DEFAULT_SYMBOL_PATH,
    DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)

env = ZeldaEnv(
    rom_path=DEFAULT_ROM_PATH,
    sym_path=DEFAULT_SYMBOL_PATH,
    initial_state_path=DEFAULT_TAIL_CAVE_ROOM2_STATE_PATH,
)
observation, info = env.reset()
observation, reward, terminated, truncated, info = env.step(0)
env.close()
```

The base observation is a native RGB frame. Stable semantic state is always in
`info["state"]`. `SchemaObservationWrapper` can expose selected pixel, semantic,
or hybrid tensors to a policy; see [training.md](training.md).

## Debugging

Run a random agent with default assets:

```bash
.venv/bin/python examples/random_agent.py --steps 1000
```

Run the manual emulator and semantic state viewer:

```bash
.venv/bin/python examples/manual_debug_viewer.py --speed 1.0
```

Run a trained policy with image, reward, outcome badges, histogram, map, sprite,
full state, and policy tensor views:

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer runs/<run>
```

## Trajectory Recording

```python
from zelda_env.wrappers import InfoStateRecorder

env = InfoStateRecorder(env, "runs/debug/trajectory.jsonl", state_mode="compact")
```

Compact mode keeps stable map, player, active sprite, progress, effect, reward,
and event fields while omitting large raw memory tables.

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q
.venv/bin/python -m zelda_env.validate_states
.venv/bin/python -m training.dreamerv3_tail_cave_r2.accelerator_smoke --accelerator cpu
.venv/bin/python -m training.dreamerv3_tail_cave_r2.launcher --help
.venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer --help
```
