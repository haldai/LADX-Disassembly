# Training and Extending Zelda Agents

This document is the implementation guide for the reinforcement-learning code
in this repository. It explains what the policy sees, how integer actions reach
the emulator, how rewards and episode boundaries are computed, and which APIs
to change for a new experiment.

The canonical Tail Cave DreamerV3 experiment remains **pixel-only**. Semantic
inputs are now implemented as an opt-in research interface so later experiments
can use the stable fields in [state_schema.md](state_schema.md) without coupling
policy code to emulator RAM addresses.

## 1. Data Flow

One agent step follows this path:

```text
Dreamer action index
  -> ZeldaEmbodiedEnv
  -> TailCaveRoom2Env
  -> ZeldaEnv
  -> ActionSpec button set
  -> PyBoy advances 4 emulator frames
  -> RGB screen + LadxStateExtractor semantic state
  -> task reward / termination logic
  -> optional SchemaObservationWrapper
  -> Dreamer replay and model update
```

The separation is intentional:

- `ZeldaEnv` owns emulator interaction, action-to-button mapping, base RGB
  observations, schema extraction, and a generic reward callback.
- A task wrapper such as `TailCaveRoom2Env` owns reset validation, task success,
  failure, time limits, and task-specific reward.
- `SchemaObservationWrapper` decides which pixel or semantic values the policy
  receives. Semantic state always remains available in `info["state"]` even
  when it is not given to the policy.
- `ZeldaEmbodiedEnv` translates Gymnasium spaces and transitions into the
  interface expected by DreamerV3.

The important implementation files are:

| Concern | File |
| --- | --- |
| Emulator/Gymnasium loop | `zelda_env/env.py` |
| Action definitions and validation | `zelda_env/actions.py` |
| Semantic extraction | `zelda_env/games/ladx/state_extractor.py` |
| Input-space definition and encoding | `zelda_env/observations.py` |
| Generic schema reward builder | `zelda_env/rewards.py` |
| Tail Cave task and reward | `zelda_env/tasks/tail_cave_room2.py` |
| Dreamer space/transition adapter | `training/dreamerv3_tail_cave_r2/adapter.py` |
| Dreamer launch configuration | `training/dreamerv3_tail_cave_r2/config.json` |
| CLI and reproducibility metadata | `training/dreamerv3_tail_cave_r2/launcher.py` |
| Checkpoint evaluation | `training/dreamerv3_tail_cave_r2/evaluate.py` |

## 2. Observation/Input API

### Choosing an input mode

`ObservationConfig` is the single source of truth for policy input selection.
The three presets are:

```python
from zelda_env.observations import ObservationConfig

pixel_config = ObservationConfig.pixel_only()       # current experiment
semantic_config = ObservationConfig.semantic_only() # structured state only
hybrid_config = ObservationConfig.hybrid()          # pixels and structured state
```

The corresponding command-line modes are:

```bash
python -m training.dreamerv3_tail_cave_r2.launcher --input-mode pixels
python -m training.dreamerv3_tail_cave_r2.launcher --input-mode semantic
python -m training.dreamerv3_tail_cave_r2.launcher --input-mode hybrid
```

`pixels` is the default. Changing the mode or any feature shape changes the
neural-network and replay signatures, so an existing checkpoint cannot be
resumed with a different input configuration. The launcher records `input_mode`
in `run_metadata.json`; evaluation reads it automatically.

### Defining a custom input space

Enable only the groups needed by the experiment:

```python
from zelda_env.observations import ObservationConfig, define_input_space

config = ObservationConfig(
    pixels=True,
    map_location=True,
    map_tiles=False,
    map_objects=True,
    player=True,
    inventory=False,
    sprites=True,
    progress=True,
    effects=True,
    flags=True,
    room_status=True,
    image_size=(64, 64),       # (width, height)
    map_shape=(8, 16),         # 128 room objects
    max_sprites=16,            # LADX slots 00..0F
    inventory_slots=12,
    normalize=True,
    strict=True,
)
space = define_input_space(config)
```

`define_input_space()` returns a `gymnasium.spaces.Dict`. `encode_input()` is
the pure function that produces a value in that space:

```python
from zelda_env.observations import encode_input

policy_observation = encode_input(rgb_frame, info, config)
assert space.contains(policy_observation)
```

It accepts either the complete `info` dictionary or `info["state"]`. The full
semantic presets cover stable `map`, `sprites`, `progress`, `effects`, and
`flags` sections. `raw` memory, string labels, and compatibility aliases are
deliberately excluded from policy tensors.

Use `strict=True` while developing an extractor or adding fields. It raises on
a missing schema path. The default `strict=False` zero-fills missing fields,
which is useful for portability but can hide a misspelled path if used during
development.

### Exact tensors

All semantic tensors use `float32`. With `normalize=True`, numeric byte-like
values are scaled into `[0, 1]`, while signed speeds use `[-1, 1]`.

| Key | Shape | Meaning |
| --- | --- | --- |
| `image` | `(64, 64, 3)` | nearest-neighbor RGB, `uint8`, range 0..255 |
| `map` | `(6,)` | current map/room and scroll state |
| `map_tiles` | `(8, 16)` | runtime room object ID at each tile |
| `map_tile_mask` | `(8, 16)` | 1 for an extracted tile, 0 for padding |
| `map_objects` | `(256,)` | histogram indexed by object ID |
| `player` | `(19,)` | Link position, movement, physics, health, powder |
| `inventory` | `(26,)` | inventory/equipment/key/resource scalars |
| `inventory_slots` | `(12,)` | item IDs in stable inventory order |
| `sprites` | `(16, 45)` | complete numeric state for every runtime slot |
| `sprite_mask` | `(16,)` | 1 for enabled slots, 0 for disabled rows |
| `progress` | `(33,)` | profile, health, currency, key, quest, spawn progress |
| `instruments` | `(8,)` | dungeon/instrument flags |
| `dungeon_items` | `(9, 5)` | map/compass/slab/boss-key/small-key fields |
| `photos` | `(12,)` | expanded collected-photo flags |
| `effects` | `(20,)` | combat/resource/timer effects |
| `flags` | `(7,)` | stable game-flow scalar flags |
| `room_status` | `(4, 256)` | overworld/interior/color-dungeon status bytes |
| `room_status_mask` | `(4, 256)` | valid entries; Color Dungeon uses first 32 |

Feature order is code, not dictionary iteration order. Import the constants
when inspecting a trajectory rather than copying numeric column positions:

```python
from zelda_env.observations import (
    MAP_FEATURES,
    PLAYER_FEATURES,
    INVENTORY_FEATURES,
    PROGRESS_FEATURES,
    EFFECT_FEATURES,
    FLAG_FEATURES,
    SPRITE_FEATURE_NAMES,
)

player_columns = [feature.name for feature in PLAYER_FEATURES]
sprite_type_column = SPRITE_FEATURE_NAMES.index("type")
```

The orders are:

- `map`: `is_indoor`, `map_id`, `room`, `is_side_scrolling`, `scroll_x`,
  `scroll_y`.
- `player`: `x`, `y`, `z`, `final_x`, `final_y`, `speed_x`, `speed_y`,
  `velocity_z`, `direction`, `motion_state`, `animation_state`,
  `ground_status`, `physics_modifier`, `interactive_motion_blocked`,
  `room_position`, `final_room_position`, `health_current`, `max_hearts`,
  `magic_powder`.
- `inventory`: `b_button_item`, `a_button_item`, `has_flippers`,
  `has_medicine`, trading state, collections, four dungeon keys, equipment,
  consumables, ocarina state, capacities, boomerang trade, and menu selection.
- each sprite row contains all stable numeric identity, position, velocity,
  acceleration, collision, health, rendering, lifecycle, falling/drop/throw,
  and private state/countdown fields documented in [state_schema.md](state_schema.md).
- `progress`, `effects`, and `flags` use their corresponding exported feature
  tuples; bulk instrument, photo, dungeon, and room-status tables remain
  separate fixed-shape tensors instead of being flattened into opaque columns.

Sprite category is encoded as `disabled=0`, `enemy=1`, `projectile=2`,
`item=3`, `npc=4`, `object=5`, and `unknown=6`, divided by 6 when normalized.
Disabled rows are zero and must be interpreted with `sprite_mask`. A slot is a
memory slot, not a persistent object identity: the game can later reuse it for
a different entity type.

`map_objects` is a normalized histogram when normalization is enabled. For
example, a value of `0.25` at index `0x0D` means object ID `0x0D` occupies 32 of
the configured 128 positions. It intentionally loses spatial arrangement;
select `map_tiles` too when geometry matters.

### Attaching the input wrapper outside Dreamer

```python
from zelda_env.observations import ObservationConfig, SchemaObservationWrapper
from zelda_env.env import ZeldaEnv

base_env = ZeldaEnv(...)
env = SchemaObservationWrapper(base_env, ObservationConfig.hybrid())
observation, info = env.reset()
```

For the Tail Cave factory, pass `observation_config=` directly. Passing `None`
retains its historical pixel array; passing `ObservationConfig.pixel_only()`
returns a dictionary containing the `image` key, which is what the Dreamer
adapter expects.

### Designing new semantic features

1. Promote a field into the stable `map`, `sprites`, `progress`, `effects`, or
   `flags` schema first. Do not train
   against a `raw` address: it ties a checkpoint to one ROM layout.
2. Add a `FeatureSpec(name, path, divisor, low, high)` to the appropriate tuple,
   or add a separate fixed-shape group in `ObservationConfig`.
3. Update `define_input_space()` and `encode_input()` together.
4. Add a test that calls `space.contains(encoded)` and verifies column order,
   padding, masks, normalization, missing-field behavior, and a boundary value.
5. Start a new run directory. A feature addition is a checkpoint schema change.

Avoid feeding fields that directly reveal the intended reward or future state
unless that is an explicit experimental choice. Semantic inputs can make a task
easier, but results are not directly comparable to a pixel-only agent.

## 3. Action-Space API

An action table is an ordered tuple of `ActionSpec`. The tuple index is the
integer action seen by Gymnasium and Dreamer:

```python
from zelda_env.actions import ActionSpec, NOOP_ACTION, define_action_space

actions = (
    NOOP_ACTION,
    ActionSpec("UP", frozenset({"UP"})),
    ActionSpec("B", frozenset({"B"})),
    ActionSpec("UP_B", frozenset({"UP", "B"})),
)
action_space = define_action_space(actions)  # Discrete(4)
```

`define_action_space()` rejects an empty table, duplicate or empty names,
unknown buttons, and simultaneous opposite directions. Valid physical buttons
are `UP`, `DOWN`, `LEFT`, `RIGHT`, `A`, `B`, `START`, and `SELECT`. The
checkpoint-stable `NOOP_ACTION` uses an empty physical button set.

`ZeldaEnv.step(i)` looks up `actions[i].buttons`, holds those buttons while the
emulator advances `frame_skip` frames, then releases all buttons. Therefore:

- Reordering the tuple changes the meaning of every saved policy action and is
  checkpoint-incompatible.
- Increasing `frame_skip` reduces decision frequency and can make precise
  movement impossible; decreasing it increases episode and replay length.
- Include `NOOP` when waiting is strategically useful.
- Exclude `START`/`SELECT` in a room task unless menus are part of the task.
- Add direction-plus-button combinations when holding both during the same
  emulator frames is required. Pressing one on adjacent agent steps is not
  equivalent.

The Tail Cave task uses 10 actions in this exact order:

```text
0 NOOP, 1 UP, 2 DOWN, 3 LEFT, 4 RIGHT, 5 B,
6 UP_B, 7 DOWN_B, 8 LEFT_B, 9 RIGHT_B
```

The Gymnasium environment, Embodied adapter, random baseline, and random-prefill
policy derive the count from the action table. If a task changes its count or
ordering, add an adapter test and start a new checkpoint before training.

Manual Python control accepts `["NOOP"]` through
`normalize_control_buttons()` as a readable alias for the empty set. It must
appear alone. This matches Prolog `press_button([noop], DurationMs)` and does
not insert or reorder any discrete action.

## 4. Reward API

### Generic schema-driven rewards

`define_reward_function()` builds a callback accepted by `ZeldaEnv(reward_fn=)`.
It compares consecutive stable semantic states and returns both the scalar sum
and named terms for debugging:

```python
from zelda_env.env import ZeldaEnv
from zelda_env.rewards import SchemaRewardConfig, define_reward_function

reward_config = SchemaRewardConfig(
    step_penalty=-0.001,
    new_room_reward=0.2,
    changed_map_tile_reward=0.01,
    # coefficient multiplies new_count - old_count
    map_object_deltas={0xA0: -0.5},
    removed_sprite_reward=0.1,
    removed_sprite_categories={"enemy": 0.5, "item": -0.1},
    sprite_status_entries={2: 1.0},
    new_inventory_item_reward=2.0,
    inventory_deltas={"bombs": 0.02, "sword_level": 3.0},
    player_deltas={"resources.magic_powder": 0.01},
    health_lost_per_heart=-0.25,
    health_gained_per_heart=0.05,
    death_penalty=-2.0,
)

env = ZeldaEnv(..., reward_fn=define_reward_function(reward_config))
```

Each mapping value is a coefficient:

- `map_object_deltas[id]` multiplies `new count - old count`. Use a negative
  coefficient to reward removal of an object ID and a positive coefficient to
  reward creation.
- `removed_sprite_categories[category]` rewards an enabled entity disappearing
  or its slot changing to a different type.
- `sprite_status_entries[status]` rewards a same-type entity entering that
  status. It triggers on the transition, not on every subsequent step.
- `inventory_deltas[path]` and `player_deltas[path]` multiply scalar change.
  Paths are relative to `sprites.player.inventory` and `sprites.player`.
- health coefficients operate in hearts. LADX uses eight health units per
  heart; this is configurable through `health_units_per_heart`.

Room-local tile and sprite terms are suppressed when `(is_indoor, map_id, room)`
changes. Otherwise unloading a room could look like destroying every object and
enemy. Inventory, player, health, death, and custom terms still run across a
room transition.

Only non-zero terms are emitted, except `step`, which is always present. Every
transition's decomposition is available as `info["reward_terms"]`; inspect this
before judging learning from total return alone.

### Custom reward terms

Use a named custom term when the generic deltas cannot express task geometry or
multi-object logic:

```python
from zelda_env.rewards import CustomRewardTerm, define_reward_function

def key_door_bonus(before, after, action):
    del action
    old_keys = before["sprites"]["player"]["inventory"]["small_keys"]
    new_keys = after["sprites"]["player"]["inventory"]["small_keys"]
    changed_room = before["map"]["location"]["room"] != after["map"]["location"]["room"]
    return 1.0 if changed_room and new_keys < old_keys else 0.0

reward_fn = define_reward_function(
    reward_config,
    custom_terms=(CustomRewardTerm("key_door", key_door_bonus),),
)
```

A custom evaluator receives `(previous_state, current_state, action_index)` and
must return one finite scalar. Give every term a unique stable name so logs can
be compared between runs. Keep success detection separate from reward whenever
possible: a high return is not automatically task completion.

### Tail Cave reward

Tail Cave uses task-specific temporal bookkeeping because it must remember the
two beetle slots present at reset and reward each exactly once. Its coefficients
are all exposed in `TailCaveRewardConfig`:

```python
from zelda_env.tasks.tail_cave_room2 import (
    TailCaveRewardConfig,
    make_tail_cave_room2_env,
)

reward = TailCaveRewardConfig(
    step_penalty=-0.001,
    beetle_cleared=1.0,
    completion=4.0,
    pit_potential_scale=0.05,
    damage_per_heart=-0.25,
    failure=-2.0,
)
env = make_tail_cave_room2_env(reward_config=reward)
```

At transition `t`, the reward is:

```text
-0.001
+ 1.0 * newly cleared initial beetles
+ 4.0 if both initial beetles are cleared
+ 0.05 * (pit potential after - pit potential before)
- 0.25 * hearts lost on this transition
- 2.0 if Link dies or leaves map 0, room 0x16
```

Pit potential is the negative sum of each uncleared beetle's Euclidean distance
to `(136, 96)`, divided by 160. Because the shaping is a potential difference,
moving a beetle closer is positive and moving it away is negative. Completion,
death, or room departure terminates the episode; 750 steps is a non-terminal
time-limit truncation.

Reward changes should be treated as experiment changes. Record the full config,
compare term distributions, and rerun the random baseline. Large dense shaping
can overwhelm the sparse objective or be exploited by oscillation. A reward
should make the desired behavior easier to discover without replacing the
acceptance metric (`task.success`).

## 5. Episode Semantics

Gymnasium returns `(observation, reward, terminated, truncated, info)`:

- `terminated=True` means a task terminal state: success, death, or room
  departure in Tail Cave.
- `truncated=True` means the time limit was reached without a terminal state.
- Dreamer receives `is_last = terminated or truncated`.
- Dreamer receives `is_terminal = terminated` only. This distinction matters
  for value bootstrapping at time limits.

The Tail Cave reset validates map ID `0`, room `0x16`, full health, and exactly
two active `ENTITY_HARDHAT_BEETLE` entities. A bad save state therefore fails
immediately instead of silently training a different task.

## 6. DreamerV3 Training

### Environment and dependency setup

Use the existing project `.venv`:

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap --accelerator cuda
```

Bootstrap verifies Python 3.14, installs the locked training requirements into
that environment, installs this repository editable, and checks out the pinned
DreamerV3 revision under ignored `.vendor/` storage. It does not create another
virtual environment. Use `--accelerator cpu`, `cuda`, or `rocm` to select one
active dependency profile. `auto` prefers an already installed JAX plugin,
then detected hardware, then CPU. Bootstrap removes the other vendor's PJRT
plugin because CUDA uses JAX 0.7.1 while ROCm 7.14 uses JAX 0.10.0; leaving
both versioned plugins installed would make JAX initialization ambiguous.

The dependency inputs and generated locks are deliberately split:

| File | Purpose |
| --- | --- |
| `requirements-common.in` | backend-neutral Dreamer dependencies |
| `requirements-cpu.in/.txt` | JAX 0.7.1 CPU regression profile |
| `requirements-cuda.in/.txt` | established JAX 0.7.1 CUDA 12 profile |
| `requirements-rocm-runtime.txt` | ROCm 7.14 libraries and `gfx1151` kernels |
| `requirements-rocm.in/.txt` | JAX 0.10.0 and ROCm 7.14 PJRT/plugin |
| `requirements.in/.txt` | backward-compatible CUDA aliases |

### ROCm 7.14 on Ryzen AI Max+ 395

The Radeon 8060S integrated GPU is an RDNA 3.5 `gfx1151` device. This profile
is for native x86-64 Linux. It does not use `HSA_OVERRIDE_GFX_VERSION`: the
actual architecture is officially packaged, and disguising it as another GPU
would defeat the compatibility checks.

The version pins follow AMD's
[ROCm 7.14 installation guide](https://rocm.docs.amd.com/en/latest/install/rocm.html)
and [release matrix](https://rocm.docs.amd.com/en/docs-7.14.0/about/release-notes.html),
plus JAX's
[ROCm backend contract](https://docs.jax.dev/en/latest/installation.html#amd-gpu-linux).

ROCm userspace libraries can live in this project's existing `.venv`, but the
kernel driver cannot. On Ubuntu 24.04, install the kernel version required by
AMD's ROCm 7.14 compatibility matrix (currently the 6.14 OEM/inbox driver),
reboot, and ensure the training user can access `/dev/kfd` and the DRM render
device. Membership in the `render` and `video` groups is the normal
least-privilege setup. These are host-administration steps and are intentionally
not performed by project bootstrap.

Check the host before installing Python packages:

```bash
uname -r
ls -l /dev/kfd /dev/dri/renderD*
id
```

Then install both checked-in ROCm locks into the same existing environment:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.bootstrap \
  --accelerator rocm
```

The runtime lock requests
`rocm[libraries,device-gfx1151]==7.14.0` from AMD's multi-architecture index.
The application lock requests `jax==0.10.0`, `jaxlib==0.10.0`, and the exact
`0.10.0+rocm7.14.0` PJRT/plugin builds. Do not replace those with PyPI's
similarly named legacy ROCm plugin.

Run the accelerator gate before Dreamer:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.accelerator_smoke \
  --accelerator rocm \
  --device 0
```

The command must print `resolved: "rocm"`, a `RocmDevice`, the exact package
versions, and finite compiled loss/gradient values. An explicit accelerator
sets `JAX_PLATFORMS=rocm`; missing drivers, plugins, permissions, or devices
therefore fail instead of falling back to CPU.

Start an AMD run with:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.launcher \
  --accelerator rocm \
  --device 0 \
  --input-mode pixels \
  --model-size size1m \
  --steps 10000 \
  --env-workers 4 \
  --seed 0
```

PyBoy and the environment workers remain CPU processes. Only the learner's JAX
arrays and compiled Dreamer computations use ROCm. The same observation,
action, reward, replay, checkpoint, and Prolog interfaces are used on CPU,
CUDA, and ROCm.

Before a long run:

```bash
nvidia-smi
.venv/bin/python -m training.dreamerv3_tail_cave_r2.accelerator_smoke \
  --accelerator cuda --device 0
.venv/bin/python -m pytest -q
.venv/bin/python -m training.dreamerv3_tail_cave_r2.random_baseline --episodes 100
```

### Start a run

The current pixel-only CUDA sanity command is:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.launcher \
  --accelerator cuda \
  --device 0 \
  --input-mode pixels \
  --model-size size1m \
  --steps 10000 \
  --seed 0
```

Useful launcher flags:

- `--accelerator`: `auto`, `cpu`, `cuda`, or `rocm`. An explicit choice
  rejects silent fallback.
- `--device`: comma-separated device IDs. It sets `CUDA_VISIBLE_DEVICES` for
  CUDA or both `ROCR_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` for ROCm.
- `--gpu`: deprecated compatibility alias for `--device`.
- `--seed`: environment, prefill, and Dreamer seed.
- `--steps`: overrides `run.steps` from `config.json`.
- `--model-size`: official Dreamer model preset, currently `size1m` by default.
- `--input-mode`: `pixels`, `semantic`, or `hybrid`.
- `--random-prefill-steps`: uniformly random actions before learned actions;
  default 5,000.
- `--env-workers`: independent PyBoy collection environments, from 1 through
  64; default 1.
- `--worker-mode`: `auto`, `serial`, or `process`. `auto` keeps one worker
  serial for easier debugging and uses spawned processes for two or more.
- `--logdir`: explicit output directory. The default includes seed and UTC time.
- `--random-agent`: diagnostic Dreamer run with random policy behavior.

Unrecognized flags are forwarded to Dreamer, so individual config values can
be overridden without editing `config.json`. Keep overrides in the run command
or metadata when comparing experiments.

### Current default training configuration

`config.json` currently selects:

| Setting | Value |
| --- | ---: |
| batch size | 16 |
| sequence length | 64 |
| replay capacity | 500,000 transitions |
| train ratio | 64 |
| random prefill | 5,000 agent steps |
| environment workers | 1 |
| evaluation environments | 1 |
| evaluation episodes | 50 |
| checkpoint interval | 900 seconds |
| JAX platform/dtype | selected accelerator / float32 |

One agent step advances four emulator frames. Training `steps` means agent
transitions, not Game Boy frames and not gradient updates. The train ratio
controls replayed training work relative to collected transitions.

Each run writes Dreamer logs/checkpoints plus `run_metadata.json`, including
the requested and resolved accelerator, default JAX backend, device platforms,
visible JAX devices, CUDA/ROCm visibility variables, JAX and vendor-plugin
versions, bounded `nvidia-smi` or ROCm probes, pinned Dreamer revision, input
mode, command arguments, and SHA-256 hashes of the ROM and reset state.
Generated runs remain under ignored `runs/` unless explicitly selected for
version control.

### Parallel environment collection

Run four independent emulator workers with either GPU backend:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.launcher \
  --accelerator cuda --device 0 \
  --steps 10000 \
  --env-workers 4
```

Each process owns its own PyBoy instance, ROM handle, semantic extractor,
reset-state data, and episode state. The learner process alone owns the
Dreamer agent and JAX accelerator state. Process mode explicitly selects
Python's `spawn` start method before importing Dreamer or initializing JAX,
preventing workers from inheriting live CUDA, ROCm, or emulator state.

Worker `i` receives seed `base_seed + i * 100000`. The requested and effective
mode, start method, seed stride, and complete seed list are recorded under
`environment_workers` in `run_metadata.json`. `run.steps` and
`--random-prefill-steps` remain aggregate transition budgets across all
workers; they are not multiplied by the worker count. The prefill wrapper
partially fills its final vectorized action batch when necessary, so even a
budget not divisible by the number of workers is exact.

`--worker-mode serial` is useful for direct tracebacks and deterministic
single-process diagnosis. Raw `--run.envs`, `--run.debug`, and `--script`
forwarding is rejected because those flags can silently violate the launcher's
worker-safety contract.

Measure collection independently from model compilation with:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.benchmark_env_workers \
  --workers 4 --mode process --steps 10000 --warmup-steps 1000
```

The July 2026 real-ROM sweep on this machine measured:

| Spawned workers | Transitions/s | Emulator frames/s | Relative throughput |
| ---: | ---: | ---: | ---: |
| 1 | 487.6 | 1,950.5 | 1.00x |
| 2 | 843.0 | 3,371.9 | 1.73x |
| 4 | 1,415.9 | 5,663.7 | 2.90x |
| 8 | 2,186.3 | 8,745.2 | 4.48x |

Four workers are the current balanced experimental choice, but the default
remains one. Collection-only scaling does not prove faster end-to-end learning;
choose a production default only after a longer learner-active comparison of
GPU utilization, replay pressure, updates per second, and task outcomes.

### Resume

Launch again with the same `--logdir`, input mode, model size, action table, ROM,
and state file. Dreamer's checkpoint manager resumes the run. Verify the hashes
in `run_metadata.json` rather than relying only on filenames.

Do not resume across changes to observation keys/shapes, action ordering/count,
Dreamer model size, or incompatible network configuration. Reward-only changes
may load mechanically but mix two objectives in one replay/checkpoint, so start
a new run for interpretable results.

### Evaluate

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.evaluate \
  runs/dreamerv3_tail_cave_r2/<run> \
  --accelerator cuda --device 0 \
  --episodes 100
```

Evaluation reports success rate, median successful completion steps, mean
return, room departures, deaths, and false successes. It restores the input
mode from run metadata. Supply `--input-mode` only to recover an older run whose
metadata lacks the field.

The acceptance target for the project is at least 80% success over 100 episodes,
median successful completion within 400 agent steps, and zero successes caused
by leaving the room. Always report random baseline and all training seeds; a
single lucky checkpoint is not sufficient evidence.

### Visualize a checkpoint

Use the checkpoint viewer to watch deterministic evaluation while inspecting
the exact state and signals used by the environment:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.checkpoint_viewer \
  runs/dreamerv3_tail_cave_r2/<run> \
  --accelerator cuda --device 0
```

The viewer restores `ckpt/latest` by default and opens a live dashboard with:

- the native `160 x 144` emulator RGB image, independently of policy input mode;
- applied and next policy action indices, names, and the action table;
- transition reward, named reward terms, task outcome, episode return/length,
  cumulative successes, and success rate;
- a prominent color-coded current-reward indicator and
  `RUNNING`/`SUCCESS`/`FAIL` outcome badge, plus a persistent last-episode result
  badge so a terminal outcome remains visible after the automatic reset;
- a live histogram over the latest 5,000 transition rewards with mean, standard
  deviation, range, and negative/zero/positive counts and proportions;
- player, health, inventory, map location, active sprites, and runtime metadata;
- room-object and sprite-position maps;
- the complete unfiltered environment `info` dictionary, including semantic and
  raw diagnostic state;
- policy transition tensor names, shapes, dtypes, ranges, and small tensor
  values.

Controls allow pause/resume, one-agent-step advancement, forced episode reset,
and playback-delay adjustment. Useful options include:

```bash
# Begin paused for frame-by-frame inspection.
.venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer \
  runs/dreamerv3_tail_cave_r2/<run> --start-paused

# Play exactly 10 episodes with no artificial delay.
.venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer \
  runs/dreamerv3_tail_cave_r2/<run> --episodes 10 --step-delay-ms 0

# Restore a specific checkpoint rather than ckpt/latest.
.venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer \
  runs/dreamerv3_tail_cave_r2/<run> --checkpoint <checkpoint-directory>
```

Checkpoint inference and emulator stepping run in the main process. Tk runs in
a separately spawned process, and the bounded update queue drops stale frames
if rendering falls behind. Closing the dashboard closes the environment cleanly.
As in evaluation, input mode is restored from `run_metadata.json`; overriding it
with an incompatible mode will fail the model/observation contract.

## 7. Debugging and Transparency Checklist

Before training a changed API:

1. Print action index, action name, and buttons for a short manual trajectory.
2. Assert `env.observation_space.contains(observation)` after reset and step.
3. Inspect every semantic tensor beside the matching `info["state"]` paths.
4. Run with `strict=True` until all intended paths are present.
5. Log and plot individual `reward_terms`; check their scale and frequency.
6. Test room changes so entity unloads do not create false rewards.
7. Test slot reuse where a new entity type appears in the same sprite slot.
8. Test success, death, room departure, and timeout separately.
9. Recompute a random-policy baseline after action or reward changes.
10. Run `accelerator_smoke` with an explicit backend and confirm that JAX uses
    the intended device and produces finite compiled values before scaling up.

The relevant regression tests are:

- `tests/test_observations_schema_rewards.py`
- `tests/test_tail_cave_room2.py`
- `tests/test_dreamerv3_adapter.py`
- `tests/test_accelerator.py`

Run all tests with:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q
```

For trajectory-level inspection, wrap an environment with
`InfoStateRecorder`; compact recordings retain policy-relevant semantic state,
reward terms, and events without dumping all raw entity tables.

## 8. Common Design Traps

- **Reward leakage:** putting a task success flag into the input makes the
  detection problem trivial and changes the research question.
- **Room unload false positives:** never count all disappearing slots as kills
  across a room change.
- **Slot identity:** `slot_03` can hold different entity types over time. Match
  type as well as slot for transition rewards.
- **Object ID context:** a numeric room object ID is game/version-specific and
  can have contextual behavior. Confirm it with the debug viewer and symbols.
- **Health units:** LADX stores eighth-heart units. Do not treat a delta of 8 as
  eight hearts.
- **Masks:** padding zeros are real numeric zeros. Use tile/sprite masks so a
  model can distinguish absence from an object or coordinate encoded as zero.
- **Normalization drift:** changing a divisor changes the learned feature
  distribution even when the tensor shape stays the same.
- **Replay mixing:** input, action, and reward changes can make old replay
  semantically invalid even if deserialization succeeds.
- **Pixels are partially observable:** a single frame omits off-screen layout,
  velocity, and history. Dreamer's recurrent world model is expected to infer
  hidden state; semantic modes explicitly provide more of it.
- **Return is not success:** shaping can increase mean return without clearing
  the room. Use the separate success metric for model selection.
