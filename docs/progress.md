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

## 2026-07-22 — Spawned PyBoy collection workers implemented

- Added `--env-workers` and `--worker-mode` to the bounded DreamerV3 launcher.
  Auto mode keeps one worker serial for diagnosis and runs two or more as
  independent spawned processes.
- Explicitly selects multiprocessing `spawn` before Dreamer/JAX initialization.
  Each worker owns its PyBoy backend and environment state; the learner process
  alone owns the CUDA model.
- Added deterministic worker seeds using
  `base_seed + worker_index * 100000`, and recorded the requested/effective
  mode, start method, seed stride, and seed list in `run_metadata.json`.
- Preserved aggregate experiment budgets for `run.steps` and random prefill.
  The prefill wrapper now replaces only the remaining entries of its final
  vectorized batch rather than overshooting when the budget is not divisible
  by the worker count.
- Added launcher, seed, adapter-isolation, and aggregate-prefill tests plus the
  real-ROM `benchmark_env_workers` command.
- Measured 10,000 real-ROM transitions after 1,000 warmup transitions. Spawned
  1/2/4/8-worker collection reached 487.6/843.0/1,415.9/2,186.3 transitions per
  second, or 1.00x/1.73x/2.90x/4.48x relative throughput.
- Completed bounded 256-step CUDA training smokes with 2 and 4 process workers.
  Both used `cuda:0`, initialized 686,972 parameters, entered Dreamer's compile
  and training loop, wrote the standard checkpoint layout, exited normally,
  and left no orphan worker processes.
- Ran an additional 1,800-step, 4-worker CUDA smoke beyond replay eligibility.
  It emitted Dreamer model losses, a replay ratio reaching 64.2, policy
  throughput metrics, and learner throughput metrics, confirming that spawned
  collection and in-process JAX learning operate together rather than only
  completing initialization.
- Relaunched that 4-worker run directory and verified Dreamer found and loaded
  its existing checkpoint before collecting again. The restart and every
  process-worker smoke exited without orphan worker processes.
- Regenerated 34 pydoc module pages plus the narrative HTML and searchable
  13-page PDF. Updated the generator to normalize pydoc's indentation-only
  lines so generated documentation passes repository whitespace checks.
- Passed all 38 project tests, all 54 saved-state schema and full semantic
  observation checks, and `git diff --check` after the implementation and
  generated-documentation update.

Four workers are the current balanced experimental candidate. The default
remains one until a longer learner-active comparison measures GPU utilization,
replay backpressure, learner updates per second, checkpoint resume, and task
outcome equivalence rather than collection throughput alone.

## 2026-07-23 — Scryer Prolog and ScryNeuro compatibility verified

- Created the `neuro-symbolic-rl` branch from the clean, published
  `rl-only-training` branch.
- Verified the upgraded Scryer Prolog
  `v0.10.0-55-gcd1ed106` loads `library(ffi)` successfully.
- Cloned `git@github.com:sporeking/ScryNeuro.git` into ignored local
  `.vendor/scryneuro` storage and recorded upstream revision
  `33f0acf0bc8070e8a5458ed5e88d05663a82a3e5`.
- Built upstream ScryNeuro unchanged against the existing project
  `.venv/bin/python` 3.14.6 using PyO3 0.23.5 and
  `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`. The resulting shared library links
  to `/usr/lib/libpython3.14.so.1.0`.
- Passed ScryNeuro's 26 low-level FFI tests, all 32 higher-level Prolog API
  tests, the minimal smoke tests, and the complete basic example suite with
  the upgraded Scryer binary.
- Confirmed embedded Python resolves the project virtual environment as
  `sys.prefix`, including NumPy 2.4.6, JAX 0.7.1, Gymnasium 1.3.0, PyBoy 2.7.0,
  and the local Zelda schema v3 package.
- Ran a JAX JIT computation from Scryer through ScryNeuro on `cuda:0` and
  `cuda:1`; the calculation returned the expected result and the bridge
  finalized with zero live Python handles.

No local Scryer compilation or ScryNeuro source patch is currently necessary.
Next: add a tracked dependency manifest and reproducible bootstrap command
before implementing the first-order Zelda language and grounding wrapper.

## 2026-07-23 — Neuro-symbolic Zelda interface plan approved

- Recorded the general, task-independent interface design in
  `docs/plans/neuro_symbolic_zelda_interface.md`.
- Defined the first implementation boundary as Prolog-to-environment
  communication, immutable schema-v3 situation grounding, generic and curated
  queries, raw entity-table transparency, and a process-isolated desktop
  viewer.
- Explicitly deferred Dreamer integration, learned grounding, predicate
  invention, and task-specific planning until the communication and model
  semantics are validated.
- Accepted the finite Tarski/Herbrand interpretation, explicit unknown values,
  and strict separation between pure logical backtracking and irreversible
  emulator effects.

Next: publish this plan, then implement the pinned dependency bootstrap and
formal/runtime module boundaries.

## 2026-07-23 — General neuro-symbolic Zelda interface implemented

- Added the tracked `neurosymbolic/dependencies.toml` manifest and
  `python -m neurosymbolic.bootstrap`. The bootstrap pins ScryNeuro revision
  `33f0acf0bc8070e8a5458ed5e88d05663a82a3e5`, validates Scryer
  `v0.10.0-276-g4e7d9f90` and `library(ffi)`, builds against the existing
  Python 3.14 `.venv`, and runs a zero-handle compatibility probe.
- Fixed the bootstrap to preserve the logical `.venv/bin/python` path rather
  than resolving its symlink to `/usr/bin/python`. The latter loses
  virtualenv discovery and was caught when the probe could not import
  Gymnasium.
- Added `SchemaV3Grounder`, typed domain/atom records, canonical state
  detachment, strict generic path lookup, and explicit three-valued
  `true`/`false`/`unknown` grounding with confidence and exact provenance.
- Grounded the complete canonical schema-v3 scalar tree, all 239 lossless
  runtime room objects, the first `16 x 8` policy-grid cells, every sprite
  slot, player/inventory/location state, whole-game progress/effects/flags,
  all primitive actions, and transparent raw entity tables. Compatibility
  aliases are excluded to prevent duplicate facts.
- Added `NeuroSymbolicEnvWrapper` with globally unique immutable situations,
  bounded snapshot history, and unchanged Gymnasium observation, action,
  reward, termination, and truncation contracts.
- Added `ZeldaLogicInterface` for configurable environment boot, reset, step,
  full state and interpretation JSON, direct schema paths, action enumeration,
  atomic PNG export, viewer status, and deterministic idempotent closure.
- Added a bounded process-isolated desktop viewer. Closing or terminating the
  window affects only the viewer subprocess; the Scryer shell, embedded
  Python, PyBoy session, and prior logical situations remain available.
- Added the task-independent formal signature in
  `neurosymbolic/prolog/zelda_language.pl`, the separately editable curated
  schema primitives in `zelda_schema_primitives.pl`, and the impure
  ScryNeuro lifecycle in `zelda_runtime.pl`. Backtracking is pure over
  imported situations and cannot replay emulator actions.
- Added generic and curated Prolog access for maps, all lossless room objects,
  player state, health, inventory, sprites, progress, effects, flags,
  primitive actions, and `raw.entity_tables`. Null fields remain explicitly
  unknown rather than being treated as false.
- Added `examples/neurosymbolic_environment.pl`, pure language tests,
  fake-environment lifecycle tests, all-save-state grounding tests, and a
  real-ROM Prolog integration test covering reset, full JSON, generic/curated
  agreement, raw values, actions, image saving, isolated viewer closure,
  successor import, predecessor retention, failed-open cleanup, and zero
  foreign handles.
- Added `docs/neurosymbolic_interface.md` with the Tarski/Herbrand model,
  language-first grounding boundary, every Python and Prolog API, raw-data
  policy, code-extension workflow, viewer process model, and future learned
  neuro-predicate contract. Updated the README and narrative API reference.
- Regenerated 40 standard-library pydoc module pages, the embedded single-page
  HTML reference, and an unencrypted searchable 14-page PDF titled
  “Zelda RL and Neuro-Symbolic Python API Reference.”

Final validation passed:

- all 98 Python tests;
- schema and semantic validation for all 54 preserved save states;
- the standalone Prolog language test;
- the real-ROM Prolog/ScryNeuro runtime and viewer test;
- the pinned no-rebuild bootstrap compatibility probe; and
- `git diff --check`.

This completes the communication and finite-model interface phase. DreamerV3
training behavior was not changed. Learned term grounding, predicate
invention, rule induction, and symbolic planning remain the next phase.

## 2026-07-23 — Asynchronous supervisory Prolog meta-agent implemented

- Extended the checked-in neuro-symbolic plan with two explicit Scryer process
  roles. The object-level controller owns PyBoy, full schema/raw facts, and the
  active policy symbol. The independent supervisor owns qualitative features,
  event rules, proofs, priorities, and intervention decisions.
- Added `neurosymbolic.messaging` with versioned bidirectional JSON envelopes,
  atomic ordered writes, role-isolated inboxes, explicit claim/ack/release,
  restart recovery of unacknowledged claims, correlation IDs, path-safe
  channels/receipts, and ignored `.runtime/` queue storage.
- Added `ControllerChannel` to launch and reap
  `zelda_supervisor_main.pl` as a second Scryer operating-system process. The
  controller sends graceful shutdown before terminate/kill fallback; the
  supervisor also checks that its controller PID remains alive.
- Added `zelda_messaging.pl` as the ScryNeuro binding for both process roles,
  with every temporary Python handle scoped and released.
- Added `zelda_supervisor.pl`, a constrained qualitative meta-interpreter that
  never calls arbitrary message-supplied goals. Its formal event language
  covers equality, change, increase/decrease, transition to zero, numeric
  threshold crossings, conjunction, disjunction, and explicit
  negation-as-no-proof.
- Added initial high-level feature interpretations for enemy count, enabled
  sprite count, current eighth-heart health, maximum hearts, and room
  identity. Every successful interpretation produces a JSON-shaped proof with
  exact before/after values.
- Added prioritized `supervision_rule/7` facts and validated dynamic
  `add_supervision_rule/7`/`remove_supervision_rule/1` APIs. Rules retain
  confidence and provenance. JSON `rule_add` and `rule_remove` messages allow
  on-demand meta-control without granting unrestricted Prolog execution.
- Added the general example transition
  `kill_enemies --became_zero(enemy_count)--> open_chest`. A real independent
  supervisor process imported two synthetic situations, proved the
  `1 -> 0` qualitative change, and returned a correlated intervention with
  the selected rule and proof.
- Added object-controller policy APIs and safe intervention boundaries:
  `zelda_set_policy/2`, `zelda_active_policy/2`,
  `zelda_policy_boundary/3`, `zelda_apply_intervention/3`, supervisor
  attach/status/command/detach, stale-situation rejection, and message-ID
  deduplication. A policy request cannot interrupt a primitive emulator action
  halfway through.
- Added a compact, extensible supervisor projection instead of copying the
  4,000-plus generic/raw atoms on every step. The projection retains location,
  player, inventory, all 239 runtime room objects, sprites, progress, effects,
  flags, and actions. Full generic and raw facts remain in the first process;
  the supervisor bounds its own situation history to 32.
- Extended the interactive example, README, detailed neuro-symbolic guide,
  narrative API reference, and plan. Regenerated 41 Python pydoc pages,
  single-page HTML, and the searchable unencrypted 14-page PDF.

Final validation passed:

- all 102 Python tests, including mailbox ordering, recovery, release,
  correlation, path rejection, and a live two-Scryer policy intervention;
- schema and semantic validation for all 54 saved states;
- the pure formal-language and supervisor meta-interpreter Prolog tests;
- the real-ROM Prolog lifecycle test, including idempotent policy application,
  supervisor attach/detach, viewer isolation, failed-open cleanup, and zero
  foreign handles;
- the pinned ScryNeuro bootstrap compatibility probe;
- an explicit check that no supervisor process remained; and
- `git diff --check`.

DreamerV3 and primitive policy training remain unchanged. Formal induction of
new qualitative features/rules and binding symbolic policy names to trained
neuro-policy checkpoints are the next layer.

## 2026-07-23 — Manual end-to-end Prolog diagnostic added

- Added `examples/neurosymbolic_manual_test.pl` as a human-operated diagnostic
  for the compiled ROM and complete neuro-symbolic control plane.
- The file provides discoverable commands for ROM boot, canonical schema-v3
  validation, curated and raw predicates, domain/atom counts, action listing,
  real emulator stepping, predecessor retention, PNG export, desktop viewing,
  safe manual viewer closure, supervisor status, messaging, and shutdown.
- Its messaging check installs a temporary formal `always` meta-rule, advances
  the real ROM, waits for the independent Scryer supervisor, and verifies the
  proof-triggered `manual_probe -> manual_confirmed` policy intervention at an
  explicit safe boundary.
- A full noninteractive invocation of `manual_run/2` followed by
  `manual_close/1` passed. It extracted 234 domain terms and 4,762 ground atoms,
  observed two enabled enemy sprites, advanced the ROM frame counter, handled
  a stale message from a previous interrupted run, applied the new correlated
  intervention, and closed viewer, supervisor, emulator, and embedded Python
  with zero handles.

## 2026-07-23 — Native Linux ROCm 7.14 training backend added

- Added a backend-neutral accelerator layer shared by training, evaluation,
  checkpoint visualization, and a standalone compiled smoke test. The public
  selector is `auto`, `cpu`, `cuda`, or `rocm`; an explicit backend sets
  `JAX_PLATFORMS` and rejects silent CPU fallback.
- Added generic `--device` visibility handling for CUDA and ROCm while
  preserving `--gpu` as a deprecated compatibility alias.
- Split Dreamer dependencies into common, CPU, CUDA, and ROCm inputs and
  generated locks. CPU/CUDA retain JAX 0.7.1. The native-Linux Ryzen AI Max+
  395 profile pins ROCm 7.14 `gfx1151` libraries, JAX/JAXlib 0.10.0, and AMD's
  exact `0.10.0+rocm7.14.0` PJRT/plugin artifacts.
- Kept the large ROCm userspace/device package in a transparent first-stage
  runtime lock. Bootstrap installs both ROCm stages into the existing project
  `.venv`, never creates another environment, and removes incompatible vendor
  PJRT plugins when switching profiles.
- Overrode Dreamer's historical `jax.platform: cuda` setting with the
  validated runtime backend in the launcher, evaluator, and viewer. PyBoy,
  state extraction, parallel workers, spaces, rewards, replay, checkpoints,
  and neuro-symbolic interfaces remain backend-independent.
- Expanded run metadata with requested/resolved accelerator, backend,
  platforms, devices, visibility variables, CUDA/ROCm package versions, and
  bounded vendor diagnostics.
- Added `accelerator_smoke.py` to compile matrix work and gradients,
  synchronize results, require finite values, and print machine-readable
  diagnostics before a training run.
- Updated the README, runtime guide, detailed training guide, and narrative API
  reference with the native-Linux host prerequisites, exact installation
  contracts, smoke gate, commands, and extension behavior.

Validation passed:

- all 111 Python tests with the final backend code and lock assertions;
- schema and semantic validation for all 54 preserved save states;
- compiled CPU JAX smoke on the established JAX 0.7.1 environment;
- 23 accelerator/Dreamer/parallel-worker tests under a temporary JAX 0.10.0
  import target without changing the project environment;
- real Dreamer `size1m` agent construction, 686,972-parameter initialization,
  train/report compilation, checkpoint save, and one-step real-ROM run under
  JAX 0.10.0 on CPU;
- exact ROCm 7.14/gfx1151 and matching local JAX artifact resolution from
  AMD's official package index; and
- Python compilation plus `git diff --check`.

A physical `RocmDevice` execution remains to be run on the Ryzen AI Max+ 395
computer because this development host has no AMD GPU. The checked-in strict
smoke command will fail rather than report success if that machine's driver,
permissions, runtime, plugin, or device discovery is incorrect.

## 2026-07-23 — Initial Ryzen AI Max+ ROCm runtime diagnostic

- Created the ignored project `.venv` with Python 3.14.6. No CUDA packages
  were requested or installed.
- Confirmed the host is the intended Radeon 8060S / `gfx1151` platform: PCI
  device `1002:1586` is bound to `amdgpu`, `rocm-smi` reports `gfx1151`, and
  the boot log records that KFD added the device.
- The physical smoke gate is presently blocked before JAX initialization:
  `/dev/kfd` and `/dev/dri/renderD128` are absent from this user session.
  `rocminfo` therefore reports that it cannot open `/dev/kfd`, while
  `rocm-smi` cannot authenticate its DRM query. The current user also lacks
  visible `render`/`video` supplementary groups.
- The initial non-CUDA dependency bootstrap is independently blocked by DNS:
  the configured Python package mirror resolves to an unavailable host, so
  `pip install -r requirements-dev.txt` cannot obtain the required setuptools
  build dependency. The ROCm application/runtime locks and JAX plugin are not
  installed yet, and the strict `accelerator_smoke --accelerator rocm` gate
  remains pending until package access and the host device nodes are restored.

## 2026-07-23 — Radeon 8060S physical ROCm gate passed

- Restored host visibility of `/dev/kfd` and `/dev/dri/renderD128`; the
  training user is in both the `render` and `video` groups. `rocminfo` now
  identifies the Radeon 8060S as a kernel-dispatch-capable `gfx1151` GPU.
- Created the isolated Python 3.14.6 environment without CUDA packages,
  installed the locked non-CUDA project/test dependencies, and bootstrapped
  the pinned DreamerV3 revision. Installed ROCm 7.14 / `gfx1151`, JAX 0.10.0,
  JAXlib 0.10.0, and AMD's matching
  `jax-rocm7-{plugin,pjrt}==0.10.0+rocm7.14.0` artifacts.
- Found and fixed a strict-backend classifier defect: this JAX ROCm build
  reports generic `gpu` for both `default_backend()` and `device.platform`,
  while exposing `RocmDevice` / `rocm:0` as its device identity. The validator
  now uses the device identity to distinguish generic ROCm and CUDA platforms,
  preserving rejection of an unqualified GPU backend.
- Added a generic-platform ROCm regression case; all 10 accelerator tests
  pass. The physical compiled ROCm smoke resolved `rocm:0`, ran the JIT
  matrix/gradient workload, and produced finite results (loss 454.764,
  gradient norm 49.239).
- Completed bounded real-ROM DreamerV3 ROCm runs. The policy-enabled `size1m`
  one-step gate initialized the real model on `rocm:0`, saved the standard
  8.5 MB agent checkpoint, and exited without leaving a launcher process.

## 2026-07-23 — Interactive Prolog timed multi-button control

- Added validated `ControlSequence` values to the messaging layer. Controls
  normalize case, accept simultaneous Game Boy buttons, reject unknown and
  opposing directions, and bound durations to 1–10,000 milliseconds.
- Added `ZeldaEnv.press_buttons`, which converts milliseconds to the smallest
  covering number of emulated 60 Hz frames, holds the entire combination,
  releases all buttons at a `finally` boundary, and emits explicit manual
  control metadata without pretending the input was a learned discrete action.
- Added `ZeldaLogicInterface.press_buttons_json` and wrapper support so every
  successful control produces a normal immutable schema-v3 situation and can
  be published to the asynchronous supervisor as a `manual_control`
  transition.
- Added `zelda_press_buttons/7` to the Scryer runtime and prompt-friendly
  `press_button/2` to the manual example. The literal commands
  `press_button([up], 50)` and `press_button([up, a], 100)` target the active
  manual session; `manual_press_button/4` retains explicit session/successor
  bindings.
- Added an opt-in deterministic `combination_action_table`. Its default A/B
  profile crosses all nine valid neutral/cardinal/diagonal direction states
  with every A/B subset for 36 discrete actions, while preserving the existing
  default and task action indices for checkpoint compatibility.
- Fixed the manual diagnostic's frame-advance assertion after the real 100 ms
  test wrapped the game frame counter from 255 to 5. Validity now depends on a
  changed frame and distinct immutable situation rather than monotonic counter
  order.
- Fixed the documented ScryNeuro launch environment to expose the project
  virtualenv through both `VIRTUAL_ENV` and `PATH`.

Validation passed:

- all 115 Python tests on the CPU test backend;
- all 54 preserved save-state schema and grounding checks;
- the pure Zelda language and supervisor meta-interpreter Prolog tests;
- the real-ROM Prolog lifecycle test, including timed `UP+A`, opposing-input
  rejection without situation mutation, viewer/supervisor cleanup, and zero
  ScryNeuro handles;
- the automated manual prompt driver with 50 ms `UP`, 100 ms `UP+A`, and
  75 ms `LEFT+B`, producing three grounded successors across frame-counter
  wraparound and leaving no orphan process; and
- regenerated 43 pydoc pages, narrative HTML, and the searchable unencrypted
  15-page PDF, plus `git diff --check`.

## 2026-07-23 — Save-state-aware Prolog entrance and Dreamer policy control

- Reworked `examples/neurosymbolic_environment.pl` into a prompt-oriented
  entrance with `start(StatePath)`, combined `start(StatePath, RunDir)`,
  `load_policy`, `policy_step`, `press_button`, `reset`, `show`, and `close`.
  The chosen save state is now an explicit Prolog argument and the viewer
  remains an independent process.
- Added a lazy single-session Dreamer checkpoint runtime. It validates the
  requested CPU/CUDA/ROCm backend, reconstructs the recorded pixel/semantic/
  hybrid spaces without creating another PyBoy instance, restores the
  standard checkpoint tree, and maintains recurrent evaluation carry.
- Added Python and Prolog policy load/status/step boundaries. Checkpoint action
  indices are mapped by logical button sets into the general environment's
  action table, preserving the fixed Tail Cave policy meaning for combined
  actions such as `UP_B`.
- Verified a real 686,972-parameter `size1m` checkpoint restore and one-step
  inference on CPU through both the Python bridge and embedded
  Scryer/ScryNeuro. Both advanced the original live emulator to a distinct
  grounded situation without launching a second emulator.
- Repeated the physical ROCm gate on the Radeon 8060S / `gfx1151`: JAX resolved
  strict `rocm:0`, the compiled matrix/gradient smoke remained finite, and the
  embedded Prolog checkpoint path restored on GPU, selected `LEFT`, advanced
  to a distinct grounded situation, and closed with zero ScryNeuro handles.

Validation passed:

- all 118 Python tests and all 54 preserved save-state schema checks;
- the pure language/supervisor suites, real-ROM Prolog lifecycle, and manual
  prompt control driver;
- the literal high-level
  `start('save_states/azle.gbc.state'), press_button([up], 50), close`
  sequence, including the requested reset location and zero-handle cleanup;
- the compiled physical ROCm smoke and real embedded-Prolog policy step; and
- regenerated 44 pydoc pages, narrative HTML, and the searchable unencrypted
  15-page PDF, plus `git diff --check`.

## 2026-07-23 — Reversible neuro-symbolic shell activation

- Added `scripts/activate_neurosymbolic.sh` as a source-only Bash/Zsh entrypoint
  that locates the repository independently of the current directory,
  activates `.venv`, and configures the pinned ScryNeuro checkout and native
  library lookup path.
- Wrapped the venv's original `deactivate` function and preserved whether
  `SCRYNEURO_HOME` and `LD_LIBRARY_PATH` were previously unset, empty, or
  non-empty. Deactivation restores those states exactly, removes all private
  wrapper variables, and leaves the venv's normal PATH/prompt cleanup intact.
- Refused accidental subprocess execution and nesting inside a different
  active virtualenv, preventing a partially applied environment.

Validation passed in both Bash and Zsh for previously unset, empty, and
non-empty native variables; all eight activation-specific tests and all 126
Python tests pass. A real-ROM Scryer/ScryNeuro lifecycle launched through the
new script from `/tmp`, then `deactivate` restored sentinel native paths exactly
and removed the virtualenv. Regenerated 44 pydoc pages and the narrative
HTML/PDF documentation.

- Fixed interactive Zsh path discovery after reproducing a configured `chpwd`
  hook that printed during the helper's internal directory change and polluted
  its command-substitution result. Path resolution now uses an explicit builtin
  `cd` with output suppressed plus physical `pwd`, and the regression test
  installs a noisy hook deliberately.
- Diagnosed an apparent repeated `press_button/2` hang from the reported
  `error('$interrupt_thrown', repl/0)`: the interrupt occurred in Scryer's
  enhanced line editor before query dispatch, not in PyBoy or ScryNeuro.
  Repeated the exact `UP` 1000 ms, viewer-close, `UP+A` 100 ms sequence under
  `TERM=dumb`; both controls returned `true`, produced grounded successors,
  and immediately displayed the next prompt. Interactive documentation now
  scopes plain terminal mode and disabled history to the Scryer command only.

## 2026-07-23 — Detached Prolog environment worker and low-latency control

- Replaced the embedded `ZeldaLogicInterface` session object with a small
  `EnvironmentProcess` transport client. Each Prolog environment now launches
  a detached `python -m neurosymbolic.environment_worker` process in its own OS
  session; that worker exclusively owns PyBoy, retained grounding snapshots,
  viewer state, and optional Dreamer/JAX policy state.
- Added serialized newline-delimited JSON request/reply messaging for every
  environment lifecycle, timed-button, policy, state, grounding, image, and
  cleanup operation. A dedicated inherited pipe pair isolates protocol traffic
  from third-party stdout; worker stdout/stderr goes to ignored runtime
  storage. Status exposes PID/session/log information, normal close reaps the
  process, and pipe EOF closes worker-owned resources after an unexpected
  controller exit.
- Removed eager conversion of the 4,762-atom complete interpretation from the
  per-control hot path. Reset, discrete actions, simultaneous timed controls,
  and policy actions now import a 39-atom live location/player/sprite
  projection; `zelda_ground/2` and prompt `ground/0` retain explicit access to
  the complete domain, generic schema, room grid, progress, action, and raw
  facts. Direct schema/state RPC remains available without a full import.
- Added prompt `worker_status/0`, detached-worker lifecycle tests, compact
  projection tests, and documentation of the process and grounding boundary.

Validation on the real ROM reduced
`time(press_button([left,b],1000))` from 15.488 CPU seconds and 416,178,380
Scryer inferences to 0.187 CPU seconds and 3,918,727 inferences. The direct
worker path opened in 0.519 seconds, reset in 0.033 seconds, and completed a
combined 100 ms control in 0.012 seconds. The worker PID equalled its new
session ID, differed from the controller PID, and was reaped on close.

The physical ROCm checkpoint gate also passed after the process split. The
worker restored the 686,972-parameter policy on `rocm:0`, selected `LEFT`,
imported its successor in 0.158 Prolog CPU seconds, and closed with zero live
ScryNeuro handles or orphan worker/viewer processes. JAX model diagnostics were
captured in the worker log without entering the reply channel.

Validation passed all 127 Python tests, the pure language and supervisor
Prolog suites, the real-ROM runtime lifecycle, and the automated three-control
manual prompt driver. Regenerated 45 pydoc module pages plus narrative
Markdown, HTML, and PDF documentation.

## 2026-07-23 — Headless prompt startup and controller-exit cleanup

- Removed the automatic `zelda_show_image/2` call from prompt `start/1`.
  PyBoy already uses its null window backend; fresh high-level sessions are now
  fully headless, while explicit `show/0` preserves the isolated viewer.
- Added an abrupt-client-exit regression that starts a detached environment
  worker and exits without calling `close()`. Request-pipe EOF reached the
  worker cleanup boundary and the orphan check confirmed that the counterpart
  was gone within the bounded wait.
- Repeated the stronger host test with Scryer, a detached PyBoy worker, and an
  explicitly opened viewer. `halt.` was issued without `close.`; controller,
  worker, and viewer PIDs all disappeared immediately.

Five-second host sampling measured 0.00% current CPU for idle Scryer and 0.00%
for the idle PyBoy worker; the optional viewer averaged 0.40%. The reported
99.7% CPU consumer was an unrelated Emacs async-compilation test process. After
it was closed, CPU temperature measured 38.8°C and AMD GPU edge temperature
37.0°C. Sequential validation passed all 128 Python tests, the language and
supervisor Prolog suites, the real-ROM lifecycle, headless prompt startup, and
the final worker/viewer orphan check.

## 2026-07-23 — Prolog Zelda environment user manual

- Added `docs/prolog_zelda_environment.md` as the task-oriented manual for the
  high-level Scryer entrance. It covers setup, activation, headless startup,
  save-state selection, simultaneous timed buttons, explicit viewer use, live
  versus full grounding, Dreamer/ROCm policy loading, normal and abrupt
  shutdown, worker logs, CPU diagnosis, and common failure modes.
- Linked the manual from the README, the formal interface guide, and the
  prompt entrypoint documentation so users do not need to reconstruct the
  normal workflow from the low-level API reference.
- Added prompt-level explicit accelerator selection with
  `load_policy(RunDir, Accelerator, Device)` and combined
  `start(StatePath, RunDir, Accelerator, Device)`. CPU, CUDA, and ROCm can now
  be selected without constructing low-level policy JSON; the short forms
  continue to use automatic selection.
- Retained the original `start/1`, automatic `start/2`, and automatic
  `load_policy/1` entry points. Added `button/1`, `buttons/0`, and `buttons/1`
  so the eight canonical Game Boy controls and opposing-direction restriction
  are discoverable from the prompt.
- Added `help/0` and `help/1` plus PlDoc-style source comments, a SWI-style
  `docs/prolog_predicate_reference.md` catalogue, and generated HTML editions
  of both the task manual and predicate reference.
- Added a copyable neuro-symbolic predicate template in Python and Prolog. The
  example converts a validated learned probability into explicit
  `true`/`false`/`unknown` evidence, preserves confidence, source path, and
  model revision, keys results by immutable situation, and separates the full
  epistemic predicate from a caller-thresholded convenience rule. Added a
  development walkthrough plus pure Python and Scryer tests.

Validated the prompt serializer by round-tripping
`('runs/test', rocm, 0)` through Scryer's JSON grammar as
`run_dir`, `accelerator`, and string device selector fields; documentation and
source changes pass `git diff --check`. All 134 Python tests pass with the
backend-neutral unit-test setting, as do the Zelda language and supervisor
Prolog suites, prompt reference test, and neuro-symbolic predicate template
test. Regenerated 46 pydoc pages and the three linked Prolog/template HTML
manuals; the build used its `md2html` fallback because Pandoc was unavailable.

## 2026-07-24 — Explicit no-operation control

- Added reusable Python `NOOP_ACTION` while preserving the existing general
  and Tail Cave action indices: no-operation remains index 0 with an empty
  physical button set.
- Added `normalize_control_buttons()` so manual Python and message controls
  accept singleton `NOOP` as an explicit alias for the empty set and reject it
  when combined with a physical button.
- Added Prolog `noop` discovery and
  `press_button([noop], DurationMs)`. The call advances emulated time with no
  button held, produces a normal immutable successor, and retains the same
  duration, grounding, policy-carry reset, and error semantics as other manual
  controls.

Validation passed all 134 Python tests, the pure prompt reference test, the
real-ROM low-level Prolog lifecycle, and the literal high-level
`start(...), press_button([noop], 50), close` sequence. The no-op successor
advanced three 60 Hz frames for 50 ms, retained Link's position and health,
returned zero reward, and closed with zero live ScryNeuro handles. Regenerated
46 pydoc pages and the linked Prolog HTML manuals; the existing API PDF was
retained because Pandoc was unavailable.

## 2026-07-24 — Prolog framerate control

- Added prompt `set_framerate/1` and `framerate/1` controls plus matching
  low-level Prolog, detached-worker, bridge, environment, and PyBoy backend
  APIs.
- Preserved unlimited headless execution as the default. Zero restores
  unlimited speed; positive FPS values pace later manual, policy, and
  low-level steps against wall-clock time and persist across reset.
- Kept the Game Boy's fixed 60 Hz emulated timeline, timed-button frame
  conversion, policy `frame_skip`, logical successors, rewards, and detached
  viewer polling independent of the pacing limit.

Validation passed all 137 Python tests; the Zelda language, supervisor,
neuro-predicate, prompt-reference, manual-control, and real-ROM Prolog suites;
and a literal high-level
`start(...), set_framerate(120), framerate(120.0), reset, close` session with
zero live handles. A real-ROM 100 ms no-op measured 0.221 seconds at 30 FPS,
0.059 seconds at 120 FPS, and 0.010 seconds unlimited. Regenerated all 46
pydoc pages, the narrative API HTML/PDF, and the linked Prolog HTML manuals.
Extended generated-HTML whitespace normalization so the documentation build
remains compatible with `git diff --check`.
