# Zelda RL Environment and DreamerV3 Training

This branch is the complete recovery baseline for the Zelda reinforcement-
learning project. It contains the Gymnasium/PyBoy environment, semantic state
schema, DreamerV3 training integration, checkpoint evaluation and visualization,
all recorded save states, compiled runtime assets, and the original LADX source
tree from which the ROM was built.

The next branch, `rl-only-training`, is derived from a pushed baseline commit and
removes only the disassembly/build material. This branch deliberately remains
complete so nothing is lost during isolation.

## Required Runtime Assets

```text
game/rom/ladx.gbc                   compiled English LADX v1.0 ROM
game/symbols/ladx.sym               compiled RGBDS memory symbols
game/states/tail_cave_room2.state   canonical training reset
save_states/*.state                 all 53 recorded curriculum/debug states
```

The runtime defaults are centralized in `zelda_env/paths.py`. No training
command requires rebuilding the ROM.

## Repository Areas

```text
zelda_env/       Gymnasium environment, extraction, spaces, rewards, tasks
training/        pinned DreamerV3 integration, launcher, evaluation, viewer
examples/        random agent and manual semantic debugger
tests/           unit and integration contract tests
docs/            training guide, schema, environment guide, plans, progress
game/            compiled ROM, symbols, and canonical task state
save_states/     complete saved-state collection
src/, tools/     original disassembly and build inputs (baseline branch only)
```

## Setup

Use the existing project environment or create one in place:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
```

Install the pinned DreamerV3/JAX environment and checkout into ignored
`.vendor/` storage:

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap
```

Bootstrap uses this same `.venv`; it does not create another environment.

## Verify and Run

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m zelda_env.validate_states
.venv/bin/python -m training.dreamerv3_tail_cave_r2.random_baseline --episodes 100
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m training.dreamerv3_tail_cave_r2.launcher --steps 10000
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m training.dreamerv3_tail_cave_r2.evaluate runs/<run> --episodes 100
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer runs/<run>
```

See [docs/training.md](docs/training.md) for transparent observation, action,
reward, training, evaluation, and visualization contracts. Schema paths are in
[docs/state_schema.md](docs/state_schema.md), and every milestone is appended to
[docs/progress.md](docs/progress.md).

## Data and Publishing

The ROM is copyrighted game data. Keep branches containing it private unless
you have distribution rights. Replay buffers, checkpoints, RAM dumps, and
screenshots remain ignored local artifacts.
