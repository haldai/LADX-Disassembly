# Python 3.14 Official DreamerV3 Plan

## Status

Deferred until the GPU server is available. This document is the canonical
implementation and training plan. No training dependencies need to be installed
and no GPU work should be started until the project is resumed.

## Runtime Strategy

- Use Python 3.14 for both `zelda_env` and training.
- Keep the official DreamerV3 source pinned at commit
  `e3f02248693a79dc8b0ebd62c93683888ddaccfe`.
- Replace its historical JAX `0.4.33` dependency lock with JAX `0.7.1`, the
  first release that shipped Python 3.14 wheels.
- Use the CUDA 12 JAX distribution, NumPy 2.x, and a dedicated Python 3.14
  virtual environment so the repository's normal development environment
  remains undisturbed.
- Keep compatibility patches outside the pinned upstream checkout. Patches may
  update removed JAX APIs and NumPy 2 incompatibilities, but must not change
  DreamerV3 losses, distributions, network structure, or update rules.
- Record the exact Python, JAX, jaxlib, CUDA plugin, NumPy, driver, and upstream
  revisions in every run.

## Tail Cave Room 2 Task

- Always reset from `save_states/azle.gbc.tail_cave.r2.state`.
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

When the GPU server is available:

1. Record the server OS, NVIDIA driver, and CUDA compatibility reported by
   `nvidia-smi`.
2. Confirm Python 3.14 and JAX `0.7.1` CUDA wheels install on the server.
3. Implement and test the task wrapper before integrating DreamerV3.
4. Complete the compatibility gate before starting the full training schedule.
