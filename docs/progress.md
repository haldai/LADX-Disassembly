# Progress Log

This is the append-only implementation and experiment log for the isolated RL
project. Record code milestones, validation evidence, and training results
without overwriting earlier entries.

## 2026-07-21 — Trainable Tail Cave baseline

- Implemented the Tail Cave room-2 Gymnasium task, DreamerV3 adapter, launcher,
  evaluation command, checkpoint resume, random prefill, and random baseline.
- Pinned upstream DreamerV3 at
  `e3f02248693a79dc8b0ebd62c93683888ddaccfe` with external Python 3.14/JAX 0.7.1
  compatibility shims.
- Verified CUDA training on the RTX 6000 Ada and checkpoint restoration.
- Measured 2% success over 100 episodes for the pre-training checkpoint and 2%
  for the random baseline. The scheduled long training campaign remains open.

## 2026-07-21 — Transparent policy APIs

- Added configurable pixel, semantic, and hybrid observation definitions for
  map tiles/objects, inventory, player state, and stable sprite slots.
- Added validated action tables, generic schema-driven rewards, named reward
  terms, and configurable Tail Cave reward coefficients.
- Added detailed extension documentation and regression tests.

## 2026-07-21 — Checkpoint visualization

- Added checkpoint playback with the native image, actions, task state, full
  info JSON, map/sprite views, live reward, persistent success/failure tags,
  and a 5,000-transition reward histogram.
- Verified playback against a real checkpoint on GPU.

## 2026-07-21 — RL-only branch isolation

- Created branch `rl-only-training` from `rl_baseline` while preserving the
  complete uncommitted RL implementation.
- Audited runtime dependencies. Confirmed the compiled symbol file eliminates
  the assembly-memory fallback; only small entity/object display tables still
  needed freezing.
- Defined a standalone layout containing `game/`, `zelda_env/`, `training/`,
  `examples/`, `tests/`, and focused documentation.
- Moved the ROM, compiled symbol map, and room-2 reset into `game/` and recorded
  their SHA-256 hashes.
- Replaced assembly-source metadata parsing with frozen minimal runtime tables
  and centralized all default asset paths in `zelda_env.paths`.
- Expanded the frozen metadata before publication to all 250 runtime entity
  names and 109 first-choice object names, preserving useful labels for every
  saved state and future curricula without assembly-source parsing.

Next: remove the remaining disassembly/build tree, rewrite standalone setup
documentation, run all unit and real-ROM/checkpoint gates, and commit the branch.

### Sequencing correction

- The first isolation branch was created before the complete baseline was
  committed. No cleanup commit or push was made.
- Restored every tracked disassembly file, build tool, legacy document, and all
  53 save states from Git, returned to `rl_baseline`, and deleted the premature
  branch pointer.
- Revised the process: verify, commit, and push the complete baseline first;
  create the isolation branch only from that published commit; then clean,
  retest training and visualization, commit, and push the isolated result.
- Added explicit RL-only preservation requirements for the manual semantic
  debugger and random-agent example so future environment work retains simple
  human and automated inspection paths.

## 2026-07-21 — Whole-game semantic schema v3

- Paused publication to expand the room-2 schema into a fixed whole-game
  contract before the recovery baseline commit.
- Added stable defaults and validation for map/room status tables, complete
  player/inventory state, all 45 numeric fields for each of 16 entity slots,
  profile/health/currency/collections/keys, nine-dungeon progress, Color Dungeon
  progress, quest/follower/spawn state, transient effects, and game-flow flags.
- Expanded semantic/hybrid observations to every stable numeric section while
  continuing to exclude raw RAM and string labels from policy inputs.
- Added `python -m zelda_env.validate_states` as a repeatable corpus gate.
- Validated schema v3 and the full semantic Gymnasium space against all 53 saved
  emulator states with zero failures.

## 2026-07-21 — Published recovery baseline and clean branch

- Committed the complete implementation, all 53 existing saved states, ROM,
  symbols, documentation, examples, tests, and original disassembly/build tree
  as `d634e40b` on `rl_baseline`, then pushed it to `origin/rl_baseline` before
  performing cleanup.
- Created a fresh `rl-only-training` branch directly from that published commit.
- Preserved the previously root-level `azle.gbc.state` as
  `save_states/azle.gbc.state`, bringing the standalone corpus to 54 states.
- Preserved the historical `LOG.md` content as `docs/legacy_progress.md`.
- Removed `.circleci/`, the ROM build `Makefile`, legacy style/build reference
  files, `revisions/`, `src/`, and `tools/`. Tracked content is recoverable from
  the published baseline; the residual ignored `.2bpp`, object, and Python cache
  files were reproducible generated artifacts.
- Retained `examples/manual_debug_viewer.py` and `examples/random_agent.py` as
  lightweight human and automated debugging entry points.

Next: validate the standalone inventory and all 54 states, run unit tests, run a
fresh GPU training smoke test, and replay a real checkpoint in the visualizer
before committing and pushing this branch.

### Standalone validation gates

- Confirmed all 54 files under `save_states/` are present, the documented ROM,
  symbol, and canonical reset hashes match, and no file remains under the
  removed `src/`, `tools/`, or `revisions/` paths.
- Confirmed an NVIDIA RTX 6000 Ada (49,140 MiB) and GeForce RTX 4090
  (24,564 MiB) are visible to the project environment.
- Passed all 29 unit tests.
- Passed schema v3 validation and full semantic-observation containment for all
  54 saved states with zero failures.
- Ran `examples/random_agent.py --steps 10` against the compiled ROM and loaded
  the complete CLI of `examples/manual_debug_viewer.py`; both exited cleanly.

Next: complete a fresh DreamerV3 GPU smoke run and checkpoint visualization,
then record the evidence and publish the isolated branch.

### GPU training and visualization gates

- Ran a fresh pixel-input DreamerV3 `size1m` smoke job for 128 requested agent
  steps in `/tmp/zelda-rl-only-training-smoke-gpu-20260721` with 64 random
  prefill steps. JAX reported `cuda:0` on the RTX 6000 Ada, initialized 686,972
  parameters, compiled the train/report functions, saved an 8.5 MB checkpoint,
  entered the real-ROM training loop, logged four completed episodes, and
  exited with status 0.
- Loaded that fresh checkpoint in `checkpoint_viewer.py` on `cuda:0`. Verified
  checkpoint restoration, live native image rendering, policy inference,
  emulator stepping, semantic/status panels, current reward and outcome tags,
  and reward-distribution histogram. The visual smoke process was closed after
  sustained live playback instead of waiting for the untrained policy's full
  750-step episode timeout; it exited with status 0.

All required standalone gates now pass. Next: stage the exact isolation diff,
audit the retained Git tree, commit, and push `rl-only-training`.

## 2026-07-21 — Architecture comic and generated Python API reference

- Generated a six-panel technical comic explaining the standalone repository,
  Gymnasium reset/step loop, semantic schema v3, reward engine, DreamerV3 CUDA
  training/checkpoint flow, and live inspection dashboard.
- Preserved the 1536 x 1024 PNG as
  `assets/zelda-rl-architecture-comic.png` and installed it as the README header
  image.
- Added `docs/api_reference.md`, a detailed public-API and extension guide for
  actions, emulator backends, `ZeldaEnv`, symbols/extraction, schema validation,
  observation tensors, rewards, the Tail Cave task, recording, DreamerV3,
  evaluation, visualization, examples, and future game/backend work.
- Added `docs/generate_api_docs.py`, which imports every documented module,
  generates 33 standard-library pydoc module pages plus an index, builds a
  standalone HTML reference, and exports the same narrative source through
  Pandoc/XeLaTeX.
- Generated and visually inspected `docs/api_reference.html` and the searchable
  12-page `docs/api_reference.pdf`; the PDF includes the complete table of
  contents, code samples, API tables, extension checklists, and architecture
  comic.

Next: run the documentation generator and full project regression gates, then
commit and publish the documentation update.

### Documentation validation gates

- Rebuilt all 33 pydoc module pages, the single-page HTML reference, and the
  PDF from scratch with exit status 0.
- Passed all 29 project tests and schema/semantic observation validation for all
  54 save states after the documentation and README changes.
- Verified all eight README links resolve to existing local files.
- Verified the final PDF is an unencrypted, searchable PDF 1.7 document with 12
  pages and a rendered architecture-comic figure.

The documentation update is complete and ready to commit/publish when desired.

## 2026-07-21 — Parallel environment worker todo

- Added process-isolated PyBoy environment workers to the DreamerV3 performance
  plan rather than treating parallelism as a bare `run.envs` configuration
  change.
- Recorded required work for launcher configuration, run metadata, deterministic
  per-worker seeds, CUDA-safe process startup, replay concurrency/backpressure,
  aggregate step-budget semantics, mock and real-ROM correctness tests, and a
  `1/2/4/8` worker throughput sweep.
- Defined completion in terms of measured collection/GPU-utilization gains with
  unchanged task outcomes, clean checkpoint resume, and no orphan workers.

Status: planned; no parallel-worker runtime code has been implemented yet.
