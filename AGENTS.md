# Agent Notes

## Project Intent

This repository is a Zelda reinforcement-learning and debugging environment.
It is not used to prepare upstream LADX disassembly changes.

## Required Preservation

- Preserve `docs/state_schema.md`, every file under `save_states/`, compiled
  assets under `game/`, all environment/training requirement locks, and related
  documentation on RL branches.
- Preserve `examples/manual_debug_viewer.py` and `examples/random_agent.py` as
  standalone debugging and smoke-test entry points.
- Preserve project artwork under `assets/` and the generated/narrative API
  documentation under `docs/api_reference.*` and `docs/pydoc/`.
- Append implementation and experiment milestones to `docs/progress.md`.
- Treat `.venv/`, `.vendor/`, `runs/`, replay, checkpoints, RAM dumps, and
  screenshots as ignored local working data unless explicitly requested.

## GitHub Workflow

- Do not open pull requests against an upstream LADX disassembly repository
  unless explicitly requested.
- Commit and push only the branch and files requested by the user.
- Preserve unrelated dirty work rather than cleaning or reverting it.
