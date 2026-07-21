# Python 3.14 Official DreamerV3 Plan

## Status

Implementation is active. The host exposes an RTX 6000 Ada (49 GB) and an RTX
4090 (24 GB), with NVIDIA driver 610.43.03 and CUDA 13.3 compatibility. Python
3.14.6, JAX 0.7.1, JAXlib 0.7.1, and the CUDA 12 JAX plugin are installed in the
project `.venv`; DreamerV3 remains pinned at commit
`e3f02248693a79dc8b0ebd62c93683888ddaccfe` under the ignored `.vendor/` tree.

The task wrapper, direct Embodied adapter, launcher, random baseline, external
JAX compatibility shim, dependency lock, and checkpoint evaluation command are
implemented. The 1M-model GPU sanity run compiled and trained on GPU 0, and
checkpoint resume succeeded. Generated runs remain local under `runs/`.

The environment now also has documented, configurable observation, action, and
reward APIs. Pixel-only input remains the canonical Tail Cave configuration;
semantic-only and hybrid modes are opt-in interfaces for future experiments.
See [`docs/training.md`](../../training.md) for tensor layouts, reward formulas,
training commands, checkpoint constraints, and extension instructions.

The first 100-episode checkpoint evaluation is a pre-training sanity result:
2% success, 98 room departures, 0 deaths, and 0 false successes. The random
baseline is also 2% success, so the scheduled 10,000-step run and multi-seed
training campaign remain outstanding.

## Progress Log

### 2026-07-21 — Transparent training APIs and documentation

- Added `ObservationConfig`, `define_input_space()`, and `encode_input()` with
  `pixels`, `semantic`, and `hybrid` presets.
- Added fixed-shape inputs for map location, runtime room tiles, object-ID
  counts, player state, inventory, and all 16 stable sprite slots. Padding masks
  and explicit normalization rules are part of the public contract.
- Added `SchemaObservationWrapper` and taught the Dreamer adapter, launcher, and
  evaluator to handle named semantic tensors while retaining pixels as the
  default.
- Added `define_action_space()` validation for action names, Game Boy buttons,
  duplicate definitions, and contradictory directions. Training components now
  derive the action count from the Tail Cave action table.
- Added `SchemaRewardConfig`, `define_reward_function()`, and named custom reward
  terms for map objects, sprite changes/statuses, inventory, player fields,
  health, death, and room transitions. Room-local tile and sprite rewards are
  suppressed during room changes to prevent false-positive unload rewards.
- Moved every Tail Cave reward coefficient into `TailCaveRewardConfig` without
  changing the canonical reward values.
- Added the detailed training and API guide at `docs/training.md` and updated the
  environment and state-schema documentation to distinguish base pixels from
  opt-in semantic policy inputs.
- Validation: 24 automated tests passed; Python compilation, command-line help,
  and whitespace checks passed. Real-ROM reset-and-step smoke tests passed for
  pixel, semantic, and hybrid input modes, with each observation accepted by its
  declared Gymnasium space.
- Training result is unchanged by this API milestone: the latest measured
  checkpoint and random baseline are both at 2% success. No new long training
  run was performed.
- Added a checkpoint playback viewer with the native game image, live task and
  reward metrics, object/sprite maps, full environment info, policy tensor
  summaries, pause/single-step/reset controls, and bounded asynchronous UI
  updates. This makes checkpoint behavior inspectable without altering policy
  observations or evaluation semantics.
- Extended the playback dashboard with a prominent current-reward indicator,
  color-coded running/success/failure tags, and a live 5,000-transition reward
  histogram with distribution statistics.

Next milestone: complete the scheduled 10,000-step pixel-only GPU sanity run,
evaluate it over 100 episodes, then begin the three-seed campaign if losses,
replay, checkpoint resume, and terminal metrics remain healthy.

## Runtime Strategy

- Use Python 3.14 for both `zelda_env` and training.
- Keep the official DreamerV3 source pinned at commit
  `e3f02248693a79dc8b0ebd62c93683888ddaccfe`.
- Replace its historical JAX `0.4.33` dependency lock with JAX `0.7.1`, the
  first release that shipped Python 3.14 wheels.
- Use the CUDA 12 JAX distribution and NumPy 2.x in the existing Python 3.14
  project virtual environment; the training lock is additive and does not
  require a second virtual environment.
- Keep compatibility patches outside the pinned upstream checkout. Patches may
  update removed JAX APIs and NumPy 2 incompatibilities, but must not change
  DreamerV3 losses, distributions, network structure, or update rules.
- Record the exact Python, JAX, jaxlib, CUDA plugin, NumPy, driver, and upstream
  revisions in every run.

## Tail Cave Room 2 Task

- Always reset from `game/states/tail_cave_room2.state`.
- Validate map `0`, room `0x16`, full health, and two active
  `ENTITY_HARDHAT_BEETLE` slots.
- Success means both initial beetles enter the falling state or disappear while
  Link remains in the room.
- Death or room departure is terminal failure; 750 agent steps is truncation.
- Expose only pixel observations, resized with nearest-neighbor sampling to
  `64 x 64 x 3` with dtype `uint8`.
- Use ten actions: `NOOP`, four directions, `B`, and four direction-plus-`B`
  actions, with `frame_skip=4`.

### Reward

- `+1.0` once for each cleared beetle.
- `+4.0` completion bonus.
- A small potential-based shaping reward for reducing beetle distance to the
  lower pit.
- `-0.001` per step.
- `-0.25` per heart lost.
- `-2.0` for death or leaving the room.
- Semantic state is available only to reward, termination, evaluation, and
  logging code. It must not enter the agent observation or replay image data.

## DreamerV3 Integration

- Add a direct Embodied adapter exposing `image`, `reward`, `is_first`,
  `is_last`, and `is_terminal`.
- Use a discrete `action` plus Embodied's `reset` action.
- Map time-limit truncation to `is_last=True`, `is_terminal=False`.
- Map success, death, and room departure to `is_last=True`,
  `is_terminal=True`.
- Inject the Zelda environment through a local launcher without modifying the
  pinned upstream tree.
- Store compatibility shims, the adapter, configuration, launcher, and
  dependency lock in a dedicated training package. Generated runs remain
  outside tracked source.

## Performance Todo: Parallel Environment Workers

The current configuration uses one PyBoy environment (`run.envs=1`) and
`run.debug=true`. Dreamer's ordinary driver disables its parallel execution
path in debug mode, so increasing only `run.envs` is not a sufficient or
production-safe implementation.

- [ ] Record a single-worker baseline: agent transitions/second, emulator
  frames/second, replay insert/sample rates, learner updates/second, GPU
  utilization, CPU utilization, memory use, and episode-outcome counts.
- [ ] Add an explicit launcher option such as `--env-workers`, defaulting to
  `1`, and persist the requested/effective worker count and worker mode in
  `run_metadata.json`.
- [ ] Prefer Dreamer's process-isolated parallel environment mode for real
  scaling. Give every worker its own `PyBoyBackend`, ROM handle, extractor,
  cached reset-state bytes, and episode state; never share a PyBoy instance or
  live backend across workers.
- [ ] Use a spawn-safe lifecycle: create environment processes without forking
  a process that has already initialized CUDA/JAX, keep CUDA model ownership in
  the learner/agent process, and guarantee worker shutdown on normal exit,
  exceptions, and interrupts.
- [ ] Preserve deterministic worker seeds using the existing derivation
  `base_seed + worker_index * 100_000`; record worker indices in diagnostics so
  trajectories can be reproduced independently.
- [ ] Add a non-debug parallel training preset while retaining the current
  single-worker debug preset for tracebacks, deterministic smoke tests, and
  checkpoint/viewer diagnosis.
- [ ] Verify the meaning of `run.steps`, random-prefill steps, train ratio,
  logging intervals, and checkpoint intervals under aggregate multi-worker
  collection. Do not accidentally multiply the experiment budget when adding
  workers.
- [ ] Test replay concurrency and backpressure: no corrupted sequences, mixed
  episode boundaries, dropped terminal transitions, duplicated reset records,
  or unbounded queues.
- [ ] Add adapter/launcher tests using multiple deterministic mock environments,
  followed by real-ROM smoke tests with 2 and 4 isolated workers.
- [ ] Benchmark a `1, 2, 4, 8` worker sweep. Select the smallest count that
  keeps learner utilization healthy; stop scaling when emulator throughput,
  CPU contention, memory use, or replay pressure stops improving end-to-end
  training throughput.
- [ ] Compare single- and multi-worker reward distributions, termination versus
  truncation counts, reset-state hashes, and evaluation success. Parallelism
  must change throughput, not task semantics.
- [ ] Treat the optimization as complete only when it improves measured
  environment collection and/or GPU utilization, preserves all correctness
  gates, resumes checkpoints cleanly, and leaves no orphan worker processes.

## Compatibility Gate

Before training:

1. Confirm Python 3.14 imports PyBoy, Gymnasium, JAX, jaxlib, DreamerV3,
   Embodied, and the local adapter.
2. Confirm JAX discovers the selected CUDA device and completes a compiled
   forward/backward update.
3. Run DreamerV3's dummy discrete environment for 1,000 steps with finite
   losses.
4. Verify checkpoint save, process restart, and resume.
5. Verify deterministic Zelda resets and identical initial task state across
   100 resets.
6. Run 1,000 Zelda steps and confirm valid replay sequences, finite model
   losses, and correct terminal flags.
7. Add regression tests for every compatibility patch.
8. Fail the gate on NaNs, recompilation loops, device fallback, replay
   corruption, or unexplained behavioral changes.

## Training Schedule

1. Run a 10,000-step GPU sanity experiment using the 1M model preset.
2. Train three independent 12M-model seeds for at most 500,000 environment
   steps each.
3. Use batch size 16, sequence length 64, replay capacity 500,000, train ratio
   64, and 5,000 random initialization steps.
4. Evaluate every 25,000 steps over 50 deterministic episodes.
5. Stop a seed after three consecutive evaluations reach at least 90% success.
6. Run seed 0 on the RTX PRO 6000 Ada and seed 1 on the RTX 4090 as independent
   processes. Run seed 2 on the first available GPU.
7. Save resumable checkpoints every 15 minutes and at evaluation boundaries.

## Acceptance Criteria

- Evaluate the selected checkpoint for 100 deterministic episodes from the
  exact save state.
- Require at least 80% success.
- Require median successful completion within 400 agent steps.
- Require zero false successes caused by leaving the room.
- Compare against a 100-episode random-action baseline.
- Report all seeds and retain failure logs.
- Keep ROMs, replay data, checkpoints, videos, screenshots, and other generated
  artifacts local unless explicitly requested for GitHub.

## Resume Checklist

1. Run `nvidia-smi` and record the selected GPU in each run metadata file.
2. Run the existing-environment bootstrap:
   `python -m training.dreamerv3_tail_cave_r2.bootstrap`.
3. Run the 100-episode random baseline:
   `python -m training.dreamerv3_tail_cave_r2.random_baseline --episodes 100`.
4. Run the GPU sanity experiment:
   `CUDA_VISIBLE_DEVICES=0 python -m training.dreamerv3_tail_cave_r2.launcher --steps 10000`.
5. Evaluate a checkpoint:
   `CUDA_VISIBLE_DEVICES=0 python -m training.dreamerv3_tail_cave_r2.evaluate runs/<run> --episodes 100`.
