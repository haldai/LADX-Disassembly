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
