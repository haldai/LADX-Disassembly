# Zelda RL and Neuro-Symbolic Environment

![Zelda RL architecture: from pixels to policy](assets/zelda-rl-architecture-comic.png)

This is the standalone Zelda reinforcement-learning project. It contains the
Gymnasium/PyBoy environment, whole-game semantic state schema, DreamerV3
training integration, a Scryer Prolog/ScryNeuro interface, checkpoint
evaluation and visualization, all recorded save states, and the compiled
runtime assets. It does not require the LADX assembly source or ROM build
toolchain.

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
neurosymbolic/   finite schema grounding, Prolog runtime, viewer, bootstrap
examples/        random/manual debuggers and Prolog environment walkthrough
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
`.vendor/` storage. Select the accelerator profile for this machine:

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap --accelerator cuda
# AMD Ryzen AI Max+ 395 on native Linux:
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap --accelerator rocm
```

Bootstrap uses this same `.venv`; it does not create another environment.
The ROCm profile pins ROCm 7.14, `gfx1151` libraries, and the matching JAX
0.10.0 plugin. CPU and CUDA profiles remain available. See the
[training guide](docs/training.md#rocm-714-on-ryzen-ai-max-395) before the
first AMD installation because the Linux kernel driver and device permissions
are system prerequisites.

For the neuro-symbolic interface, bootstrap the pinned ignored ScryNeuro
checkout against that same environment:

```bash
.venv/bin/python -m neurosymbolic.bootstrap
```

## Verify and Run

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m zelda_env.validate_states
.venv/bin/python -m training.dreamerv3_tail_cave_r2.random_baseline --episodes 100
.venv/bin/python -m training.dreamerv3_tail_cave_r2.accelerator_smoke --accelerator cuda --device 0
.venv/bin/python -m training.dreamerv3_tail_cave_r2.launcher --accelerator cuda --device 0 --steps 10000
.venv/bin/python -m training.dreamerv3_tail_cave_r2.launcher --accelerator cuda --device 0 --steps 10000 --env-workers 4
.venv/bin/python -m training.dreamerv3_tail_cave_r2.evaluate runs/<run> --accelerator cuda --device 0 --episodes 100
.venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer runs/<run> --accelerator cuda --device 0
```

Start an interactive Prolog-controlled environment with:

```bash
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export SCRYNEURO_HOME="$PWD/.vendor/scryneuro"
export LD_LIBRARY_PATH="$PWD/.vendor/scryneuro:/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
scryer-prolog examples/neurosymbolic_environment.pl
```

Then run `demo(Session, Situation).` The image viewer is a separate process;
closing its window leaves the Prolog shell, emulator session, and imported
situation facts alive.

For asynchronous high-level supervision, run
`demo_supervised(Session, Situation).` This starts a second Scryer process.
The controller publishes compact immutable situations; the supervisor proves
qualitative changes and can request a policy switch. Call
`demo_policy_boundary(Session, Policy).` at a safe high-level decision
boundary to apply pending interventions. Primitive emulator actions are never
interrupted halfway through.

For a verbose manual end-to-end diagnostic, load
`examples/neurosymbolic_manual_test.pl` instead and call `manual_help/0` or
`manual_run/2`. It checks the real ROM, schema extraction, semantic/raw facts,
image output, emulator stepping, a live two-Scryer message round-trip,
proof-triggered policy switching, and zero-handle cleanup.
After `manual_start/2`, the active prompt can control PyBoy directly:

```prolog
?- press_button([up], 50).
?- press_button([up, a], 100).
```

Each command validates the simultaneous key set, advances the corresponding
60 Hz emulator frames, releases all keys, and imports a new immutable
situation. The Prolog prompt remains available between commands.

See [docs/training.md](docs/training.md) for transparent observation, action,
reward, training, evaluation, and visualization contracts. Schema paths are in
[docs/state_schema.md](docs/state_schema.md). The formal language, grounding
records, generic and curated predicates, Python/Prolog APIs, process model, and
extension instructions are in the
[neuro-symbolic interface guide](docs/neurosymbolic_interface.md). Every
milestone is appended to [docs/progress.md](docs/progress.md).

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
