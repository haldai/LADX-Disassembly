# Zelda RL Environment and DreamerV3 Training

![Zelda RL architecture: from pixels to policy](assets/zelda-rl-architecture-comic.png)

This is the standalone Zelda reinforcement-learning project. It contains the
Gymnasium/PyBoy environment, whole-game semantic state schema, DreamerV3
training integration, checkpoint evaluation and visualization, all recorded
save states, and the compiled runtime assets. It does not require the LADX
assembly source or ROM build toolchain.

The complete pre-isolation project is preserved on the published
`rl_baseline` branch at commit `d634e40b`. That branch is the recovery point for
the removed disassembly and build files.

## Required Runtime Assets

```text
game/rom/ladx.gbc                   compiled English LADX v1.0 ROM
game/symbols/ladx.sym               compiled RGBDS memory symbols
game/states/tail_cave_room2.state   canonical training reset
save_states/*.state                 all 54 recorded curriculum/debug states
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
assets/          project artwork and documentation images
game/            compiled ROM, symbols, and canonical task state
save_states/     complete 54-state curriculum/debug collection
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
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m training.dreamerv3_tail_cave_r2.launcher --steps 10000 --env-workers 4
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m training.dreamerv3_tail_cave_r2.evaluate runs/<run> --episodes 100
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer runs/<run>
```

See [docs/training.md](docs/training.md) for transparent observation, action,
reward, training, evaluation, and visualization contracts. Schema paths are in
[docs/state_schema.md](docs/state_schema.md), and every milestone is appended to
[docs/progress.md](docs/progress.md).

The complete Python API reference is available as
[Markdown](docs/api_reference.md), [single-page HTML](docs/api_reference.html),
[PDF](docs/api_reference.pdf), and [generated pydoc pages](docs/pydoc/index.html).
Regenerate every API documentation format with:

```bash
.venv/bin/python docs/generate_api_docs.py
```

## Data and Publishing

The ROM is copyrighted game data. Keep branches containing it private unless
you have distribution rights. Replay buffers, checkpoints, RAM dumps, and
screenshots remain ignored local artifacts. The curated `save_states/` corpus
is intentionally versioned; new state files remain ignored until explicitly
added for reproducible environment or curriculum work.
