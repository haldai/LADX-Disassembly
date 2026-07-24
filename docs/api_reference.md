---
title: Zelda RL and Neuro-Symbolic Python API Reference
subtitle: Environment, semantic schema, logical grounding, training, and visualization
author: Zelda RL Project
lang: en
---

![Zelda RL architecture comic](../assets/zelda-rl-architecture-comic.png)

# Purpose and generated formats

This reference explains the Python API of the standalone Zelda reinforcement-learning and neuro-symbolic project. It is written for people changing observations, actions, rewards, tasks, emulator backends, logical grounding, DreamerV3 training, or debugging tools. The exact semantic field contract remains in [state_schema.md](state_schema.md), experiment-oriented instructions remain in [training.md](training.md), and the complete Python/Prolog logic interface is explained in [neurosymbolic_interface.md](neurosymbolic_interface.md).

The documentation build produces three complementary artifacts:

- `docs/api_reference.md`: reviewable narrative source;
- `docs/api_reference.html`: single-page browsable reference;
- `docs/api_reference.pdf`: portable version of the same reference;
- `docs/pydoc/index.html`: standard-library pydoc pages generated directly from every project module and docstring.

Regenerate all outputs with the existing project environment:

```bash
.venv/bin/python docs/generate_api_docs.py
```

The generator imports every documented module. An import error fails the build so broken or missing API pages cannot pass silently.

# Runtime architecture

The dependency direction is deliberately one-way:

```text
game/rom + game/symbols + save state
                 |
                 v
       PyBoyBackend / EmulatorBackend
                 |
                 v
     ZeldaEnv + LadxStateExtractor
                 |
       +---------+-------------------------+
       |                                   |
       v                                   v
schema v3 -> SchemaV3Grounder      task wrapper
       |                                   |
       v                                   v
ScryNeuro / Scryer Prolog        optional SchemaObservationWrapper
                                           |
                                           v
 Gymnasium reset/step API -> ZeldaEmbodiedEnv -> DreamerV3
                 |
                 +-> replay -> training -> checkpoint
                 |
                 +-> evaluator / checkpoint viewer / recorder
```

The base environment returns native `160 x 144 x 3` RGB pixels. The Tail Cave task resizes them to `64 x 64 x 3`. Semantic memory-derived state is always available in `info["state"]`; it enters the policy observation only when an explicit semantic or hybrid `ObservationConfig` is installed.

# Minimal environment lifecycle

```python
from zelda_env.observations import ObservationConfig
from zelda_env.tasks import make_tail_cave_room2_env

env = make_tail_cave_room2_env(
    observation_config=ObservationConfig.pixel_only(),
)
try:
    observation, info = env.reset(seed=0)
    assert env.observation_space.contains(observation)

    terminated = truncated = False
    while not (terminated or truncated):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        state = info["state"]
        terms = info["reward_terms"]
        task = info["task"]
finally:
    env.close()
```

`terminated` means success, death, room departure, or another task terminal state. `truncated` means the time limit was reached. Consumers must not collapse the distinction before computing bootstrapping targets.

# Package map

| Module | Responsibility |
| --- | --- |
| `zelda_env.actions` | Stable logical action tables and discrete Gymnasium action spaces. |
| `zelda_env.backends` | Emulator-neutral protocol plus the PyBoy implementation. |
| `zelda_env.env` | Base Gymnasium lifecycle, native pixels, semantic `info`, and reward callback. |
| `zelda_env.games.ladx` | LADX symbols, memory fields, frozen names, and semantic extraction. |
| `zelda_env.schema` | Whole-game schema v3 defaults, completion, and structural validation. |
| `zelda_env.observations` | Pixel, semantic, and hybrid fixed-shape policy inputs. |
| `zelda_env.rewards` | Schema-based configurable reward factory and named terms. |
| `zelda_env.tasks.tail_cave_room2` | Current task, action subset, reward, reset checks, and success logic. |
| `zelda_env.wrappers` | JSONL semantic trajectory recording. |
| `neurosymbolic.grounding` | Finite typed schema-v3 domains, ground atoms, truth status, and provenance. |
| `neurosymbolic.wrapper` | Immutable situation history added to Gymnasium `info` without changing the RL contract. |
| `neurosymbolic.bridge` | ScryNeuro-facing environment, state, action, image, and viewer lifecycle. |
| `neurosymbolic.messaging` | Detached environment request/reply client, atomic supervisor mailbox, launcher, and validated control sequences. |
| `neurosymbolic.bootstrap` | Pinned ScryNeuro build and existing-virtualenv compatibility probe. |
| `neurosymbolic.viewer` | Process-isolated nonblocking desktop frame viewer. |
| `training.dreamerv3_tail_cave_r2` | Embodied adapter, bootstrap, prefill, launcher, evaluation, and viewer. |
| `examples` | Minimal random agent and manual semantic debugger. |

# Neuro-symbolic grounding: `neurosymbolic`

The neuro-symbolic package interprets schema v3 without changing observations,
actions, rewards, or episode signals. Every reset or step receives a unique
immutable situation identifier and a finite structure `M_s = <D_s, I_s>`.
`D_s` contains typed Zelda terms; `I_s` contains ground atoms with explicit
truth, confidence, schema source path, and `semantic` versus `raw` evidence.

```python
from neurosymbolic import NeuroSymbolicEnvWrapper, SchemaV3Grounder

wrapped = NeuroSymbolicEnvWrapper(
    env,
    grounder=SchemaV3Grounder(include_raw=True),
    history_limit=256,
    include_interpretation_in_info=False,
)
observation, info = wrapped.reset(seed=0)
situation = info["logic"]["situation"]
interpretation = wrapped.interpretation(situation)
```

`SchemaV3Grounder` validates the complete state and grounds only canonical
`meta`, `map`, `sprites`, `progress`, `effects`, `flags`, and `raw` roots.
Compatibility aliases are deliberately excluded. Generic `schema_value` atoms
cover every scalar leaf, while curated atoms provide typed terms for Link,
location, room objects and cells, inventory, sprites, progress, flags, raw
entity tables, and actions. JSON null is represented as explicit `unknown`,
not silently equated with logical falsity.

`ZeldaLogicInterface` is the stable JSON boundary hosted by the detached
environment worker:

```python
from neurosymbolic import ZeldaLogicInterface

bridge = ZeldaLogicInterface({"state_path": "save_states/azle.gbc.state"})
try:
    reset = bridge.reset_json(seed=0)
    pacing = bridge.set_framerate_json(60)
    controlled = bridge.press_buttons_json('["UP","A"]', 100)
    policy = bridge.load_policy_json(
        '{"run_dir":"runs/my-run","accelerator":"auto"}'
    )
    successor = bridge.policy_step_json()
    state = bridge.state_json()
    interpretation = bridge.interpretation_json()
    health = bridge.schema_value_json("sprites.player.health.current")
    viewer = bridge.show_frame_json()
finally:
    bridge.close()
```

`ZeldaBridgeConfig` accepts ROM, symbol, saved-state, seed, frame-skip,
time-limit, history-limit, and raw-data fields. Unknown keys fail immediately.
The full interpretation and state snapshots are bounded by `history_limit`;
expired identifiers raise `KeyError` rather than aliasing mutable current
state.

`set_framerate_json` limits wall-clock emulation pacing in frames per second;
zero restores the unlimited headless default. `framerate_json` reports the
active limit. Pacing persists across reset without changing the fixed 60 Hz
emulated timeline, timed controls, or policy frame skip.

`load_policy_json` lazily restores a Dreamer checkpoint into the bridge
process. `policy_step_json` encodes the current live frame/state with the
checkpoint's recorded input mode, advances recurrent policy state, maps the
Tail Cave action by its logical button set, and steps the existing emulator
exactly once. `policy_status_json` reports the resolved checkpoint and
accelerator. Resetting the environment also resets recurrent policy state.

ScryNeuro embeds `EnvironmentProcess`, not `ZeldaLogicInterface`. This small
client launches `python -m neurosymbolic.environment_worker` in a new OS
session and exchanges serialized newline-delimited JSON over a dedicated
request/reply pipe pair. Worker stdout and stderr go to its ignored diagnostic
log, so JAX and checkpoint output cannot corrupt protocol replies. The worker
exclusively owns PyBoy, grounding snapshots, viewer state, and the optional JAX
policy. Its status reports the child PID, matching session ID, running state,
and log path; `close()` shuts down and reaps the worker.

The prompt-oriented Prolog entrance starts headless. A desktop window appears
only after explicit `show/0`. If Scryer exits without calling `close/0`, closing
the inherited request pipe delivers EOF to the worker, whose cleanup boundary
closes PyBoy and any viewer before exiting.

Automatic reset and control calls return a low-latency projection containing
live location, player, sprite, and sprite-category facts. Full finite domains,
room grids, inventory, progress, effects, flags, actions, generic schema atoms,
and raw atoms stay in the worker until Prolog explicitly requests full
grounding. Direct state and schema-path lookup do not require full import.

`ViewerProcess` launches `python -m neurosymbolic.viewer` separately and shares
only an atomically replaced latest-frame PNG. User window closure therefore
cannot terminate or block Scryer, embedded Python, or PyBoy.

`AtomicJsonMailbox` and `ControllerChannel` implement the asynchronous
two-Scryer control plane. The object-level process publishes a compact
situation interpretation through an acknowledged, at-least-once JSON queue.
The independent supervisor meta-interprets qualitative changes and sends
correlated intervention proofs. The controller deduplicates message IDs,
rejects requests for stale situations, and changes its symbolic active policy
only when `zelda_policy_boundary/3` is explicitly called.

`ControlSequence` is the shared validated message value for prompt-to-PyBoy
input. It accepts a simultaneous button list and a duration from 1 through
10,000 ms, normalizes button case, accepts singleton `NOOP` as an empty physical
button set, rejects invalid combinations and unknown/opposing inputs, and emits
a JSON-safe payload. `ZeldaLogicInterface.press_buttons_json(...)` consumes
the same value, advances emulated 60 Hz frames, releases all buttons, and
records the successor without changing the learned discrete-action contract.

The supervisor's constrained event language covers feature equality/change,
increase/decrease, transition to zero, threshold crossings, conjunction,
disjunction, and explicit negation-as-no-proof. Rules carry priority,
confidence, and provenance; the highest-priority proved transition wins. The
general built-in example requests `open_chest` after `enemy_count` changes
from nonzero to zero while `kill_enemies` is active.

For manual validation, `examples/neurosymbolic_manual_test.pl` boots the real
ROM and exposes commands for schema/raw inspection, action listing, stepping,
viewer isolation, an unconditional live supervisor round-trip, safe-boundary
policy switching, and zero-handle shutdown. Run `manual_help/0` after loading
the file for its interactive command list.

ScryNeuro source and the tested Scryer/Python contract are tracked in
`neurosymbolic/dependencies.toml`. `python -m neurosymbolic.bootstrap` builds
against the existing `.venv/bin/python`; it does not create a second
environment. Source `scripts/activate_neurosymbolic.sh` to activate that venv
and its native library paths together; the wrapped `deactivate` restores the
previous `SCRYNEURO_HOME` and `LD_LIBRARY_PATH` values exactly. See
[the neuro-symbolic interface guide](neurosymbolic_interface.md)
for every Prolog predicate, the formal signature, truth semantics, raw-table
policy, example shell, and learned neuro-predicate extension contract.

# Actions: `zelda_env.actions`

## `ActionSpec`

```python
ActionSpec(name: str, buttons: frozenset[str])
```

An immutable logical action. `name` is the experiment-stable label used in logs and viewers. `buttons` is a simultaneous platform-neutral button set such as `frozenset({"UP", "B"})`.

Action indices are part of checkpoint compatibility. Reordering, inserting, or deleting entries changes policy meaning even when the action-space size remains the same. Start a new run after changing a table.

`NOOP_ACTION` is the reusable no-operation specification with stable name
`NOOP` and an empty physical button set. It remains index 0 in the existing
general and Tail Cave action tables.

## `define_action_space(actions)`

Validates that an action table is non-empty, has unique names, and contains only supported logical buttons, then returns `gymnasium.spaces.Discrete(len(actions))`.

## `buttons_for_action(action, actions)`

Returns the button set for an integer index. Invalid indices raise `IndexError`; non-integer-like inputs fail during conversion at the caller boundary.

The general `DEFAULT_ACTIONS` table contains single buttons and direction-plus-action combinations. `TAIL_CAVE_ROOM2_ACTIONS` is a smaller task-specific ten-action table focused on movement and shield pushes.

## `normalize_buttons(buttons)`

Normalizes case and returns a `frozenset`. Unknown Game Boy buttons and
opposing vertical or horizontal directions fail before emulator execution.

## `normalize_control_buttons(buttons)`

Normalizes a manual Python/Prolog control set. A singleton `["NOOP"]` is a
readable alias for the empty physical button set. Combining `NOOP` with a real
button fails before emulator execution.

## `combination_action_table(buttons=("A", "B"))`

Builds an opt-in, deterministic discrete table containing all nine valid
direction states (neutral, four cardinals, and four diagonals) crossed with
every subset of the requested non-direction buttons. The default A/B profile
therefore has 36 actions, including simultaneous inputs such as
`UP+LEFT+A+B`. Existing default and task-specific tables are unchanged so
their action indices and checkpoints remain compatible.

# Emulator contract: `zelda_env.backends`

## `EmulatorBackend`

`EmulatorBackend` is a runtime-checkable `Protocol`. A future Game Boy, SNES, Libretro, BizHawk, or remote emulator adapter must provide:

| Member | Contract |
| --- | --- |
| `platform` | Stable platform label. |
| `buttons` | Tuple of supported physical button names. |
| `reset()` | Reset emulator execution state. |
| `press(buttons)` | Apply a complete set of currently pressed buttons. |
| `release_all()` | Release every pressed button. |
| `advance(frames)` | Advance exactly the requested emulator frame count. |
| `read_u8(address)` | Read one unsigned memory byte. |
| `read_u16(address, endian="little")` | Read a 16-bit value with explicit byte order. |
| `read_bytes(address, length)` | Read a contiguous byte sequence. |
| `save_state()` | Return an opaque serialized emulator state. |
| `load_state(data)` | Restore an opaque state produced by a compatible backend/version. |
| `screen_rgb()` | Return the current RGB frame. |
| `close()` | Release emulator and window resources. |

## `PyBoyBackend`

```python
PyBoyBackend(rom_path, *, sym_path=None, window="null", cgb=True)
```

This implementation translates logical buttons to PyBoy events, advances frames, exposes memory reads, serializes save states through in-memory byte streams, and returns NumPy-compatible RGB frames. Use `window="null"` for training and an interactive PyBoy window only for manual debugging.

# Base Gymnasium environment: `zelda_env.env`

## `ZeldaEnv`

```python
ZeldaEnv(
    *, game="ladx", backend="pyboy", rom_path,
    sym_path=None, initial_state_path=None, render_mode=None,
    frame_skip=4, max_episode_steps=None, reward_fn=None,
    actions=DEFAULT_ACTIONS, repo_root=None,
)
```

| Parameter | Meaning |
| --- | --- |
| `rom_path` | Required compiled game binary. No assembly source is consulted. |
| `sym_path` | Compiled RGBDS symbol map used to translate names to addresses. |
| `initial_state_path` | Optional deterministic reset state, cached as bytes during construction. |
| `frame_skip` | Emulator frames advanced per agent action. |
| `max_episode_steps` | Optional base time limit; task wrappers may own this instead. |
| `reward_fn` | Callback `(previous_info, info, action) -> (reward, terms)`. |
| `actions` | Ordered tuple of `ActionSpec` values. |
| `repo_root` | Compatibility path for symbol discovery; normally unnecessary with explicit assets. |

### `reset(seed=None, options=None)`

Resets PyBoy, then loads either `options["state"]` or the configured initial-state bytes. The per-call option takes precedence and must contain backend-compatible serialized bytes. Returns native RGB pixels and an info dictionary. Emulator save states dominate the initial world state; Gymnasium seeding affects wrapper/agent randomness rather than making emulator memory stochastic.

### `step(action)`

Resolves the discrete action, presses its buttons, advances `frame_skip` frames, releases buttons, extracts the next semantic state, evaluates the reward callback, and returns:

```python
(observation, float_reward, terminated, truncated, info)
```

The base environment terminates on zero player health. Task wrappers can replace or extend terminal logic.

### `set_framerate(frames_per_second)`

Sets PyBoy's wall-clock emulation limit. Zero selects unlimited execution; a
positive finite value requests that many emulated frames per wall-clock
second. The setting affects later frame advancement but does not change
`frame_skip` or the fixed 60 Hz emulated timeline.

### `info` contract

```python
{
    "state": {...},
    "reward_terms": {"step": -0.001, ...},
    "events": {"action": 3, "elapsed_steps": 42},
}
```

`state` follows schema v3. `reward_terms` makes the scalar reward auditable. `events.action` is the applied index, which is useful when a policy viewer is displaying both the action just applied and the next selected action.

# Symbols and semantic extraction: `zelda_env.games.ladx`

## `Symbol` and `SymbolTable`

`Symbol(name, address, bank)` stores one compiled RGBDS symbol. `SymbolTable.from_sym_file(path)` parses `BB:AAAA name` lines. `resolve(name)` raises a descriptive `KeyError` for an unknown required symbol; `get(name, default)` supports optional fields.

`default_ladx_symbol_table(repo_root)` checks `game/symbols/ladx.sym` first and the historical root location second. The isolated runtime uses the compiled symbol file and does not parse assembly.

## `LadxStateExtractor`

```python
LadxStateExtractor(symbols=None, *, repo_root=".")
state = extractor.extract(backend)
```

The extractor reads named memory locations through `EmulatorBackend`, assembles map/player/inventory/sprite/progress/effect/flag sections, applies frozen entity/object display names, calls schema completion, and returns a JSON-serializable state. All 16 sprite slots remain stable even when disabled; this prevents list reordering from changing feature identity.

Treat numeric IDs and raw/private entity values as game-version-specific. Public cross-task reward code should prefer the stable schema path and use IDs only when the intended LADX behavior has been verified.

# Whole-game state contract: `zelda_env.schema`

## `empty_ladx_state(backend="unknown")`

Returns a complete zero/default schema-v3 state with all fixed tables and slot keys present. Use it in tests, synthetic transitions, or a new extractor implementation.

## `complete_ladx_state(state)`

Fills missing schema-v3 sections without overwriting extracted values and refreshes compatibility aliases. This is a migration/completion helper, not a substitute for extracting meaningful fields.

## `validate_state_schema(state)` and `assert_state_schema(state)`

`validate_state_schema` returns every structural violation as a list of strings. `assert_state_schema` raises when that list is non-empty. Validation covers fixed table lengths, required mappings, every sprite slot, and stable numeric sections.

Validate the entire checked-in corpus with:

```bash
.venv/bin/python -m zelda_env.validate_states
```

The complete path-by-path contract, units, aliases, and extension rules live in [state_schema.md](state_schema.md). Schema changes require a version increment, default values, extractor updates, observation decisions, corpus validation, and documentation.

# Policy inputs: `zelda_env.observations`

## `ObservationConfig`

`ObservationConfig` is the single design surface for policy input. It has group switches for pixels, map location, tiles, object counts, player, inventory, sprites, progress, effects, flags, and room-status tables. Shape controls include `image_size`, `map_shape`, `max_sprites`, and `inventory_slots`.

Presets:

- `ObservationConfig.pixel_only()` — current training default;
- `ObservationConfig.semantic_only()` — all stable numeric semantic groups;
- `ObservationConfig.hybrid()` — pixels plus all semantic groups;
- `observation_config_for_mode("pixels" | "semantic" | "hybrid")` — CLI-facing selection.

Set `strict=True` while developing an extractor so missing scalar paths raise immediately. Production cross-game configurations may use zero filling deliberately. With `normalize=True`, numeric values are `float32` and scaled to documented ranges.

## `define_input_space(config)`

Returns the exact `gymnasium.spaces.Dict` for a configuration. Default full semantic/hybrid shapes are:

| Key | Shape | Meaning |
| --- | ---: | --- |
| `image` | `(64, 64, 3)` | Nearest-neighbor RGB pixels. |
| `map` | `(6,)` | Location/scroll features. |
| `map_tiles` | `(8, 16)` | Ordered runtime room objects/tiles. |
| `map_tile_mask` | `(8, 16)` | Valid entries versus padding. |
| `map_objects` | `(256,)` | Object-ID histogram. |
| `player` | `(19,)` | Position, motion, direction, health, resource features. |
| `inventory` | `(26,)` | Equipped items, upgrades, keys, consumables, selection. |
| `inventory_slots` | `(12,)` | Stable inventory slot IDs. |
| `sprites` | `(16, 45)` | Stable slot-by-feature tensor. |
| `sprite_mask` | `(16,)` | Enabled slots. |
| `progress` | `(33,)` | Health/currency/keys/quest/spawn/equipment. |
| `instruments` | `(8,)` | Instrument collection state. |
| `dungeon_items` | `(9, 5)` | Per-dungeon item flags. |
| `photos` | `(12,)` | Photo collection flags. |
| `effects` | `(20,)` | Transient combat/resource effects. |
| `flags` | `(7,)` | Gameplay-flow counters and flags. |
| `room_status` | `(4, 256)` | Overworld, two indoor banks, Color Dungeon. |
| `room_status_mask` | `(4, 256)` | Valid table cells; Color Dungeon uses 32. |

## `encode_input(pixels, state_or_info, config)`

Accepts either the semantic state itself or an info dictionary containing `state`. It resizes pixels, resolves documented dotted paths, pads fixed tensors, creates masks, encodes sprite categories, converts signed velocities, and returns a dictionary guaranteed to match `define_input_space` when the inputs are valid.

## `SchemaObservationWrapper`

Wraps any compatible Gymnasium environment and transforms only the observation. It preserves the original reward, termination flags, and info dictionary. Always assert `env.observation_space.contains(observation)` after reset and representative steps when changing a feature definition.

# Reward design: `zelda_env.rewards`

## `SchemaRewardConfig`

All generic coefficients are explicit and immutable. The defaults enable only a small step penalty plus health/death terms; map, sprite, inventory, and player rewards are opt-in experiment decisions.

| Field group | Behavior |
| --- | --- |
| `step_penalty`, `new_room_reward` | Time cost and exploration. |
| `changed_map_tile_reward`, `map_object_deltas` | Room-object transitions. |
| `removed_sprite_reward`, `removed_sprite_categories` | Entity disappearance by count/category. |
| `sprite_status_entries` | Reward first entry into a status for the same slot/type. |
| `new_inventory_item_reward`, `inventory_deltas` | Item acquisition and named inventory field deltas. |
| `player_deltas` | Named player-field differences. |
| `health_lost_per_heart`, `health_gained_per_heart` | Health changes converted using `health_units_per_heart`. |
| `death_penalty` | One transition from positive to zero health. |
| `room_tile_count` | Maximum ordered room entries considered. |

## `define_reward_function(config, custom_terms=())`

Builds a `ZeldaEnv` callback using semantic state only. It returns `(total, terms)`, where `total == sum(terms.values())`. Room-local tile and sprite terms are suppressed across room transitions so unloading a room cannot masquerade as destroying enemies or objects.

`CustomRewardTerm(name, evaluate)` adds a named callable of `(previous_state, current_state, action) -> float`. Names must be unique. Custom terms should be deterministic, side-effect free, and based on documented schema paths.

```python
from zelda_env.rewards import CustomRewardTerm, SchemaRewardConfig, define_reward_function

reward_fn = define_reward_function(
    SchemaRewardConfig(
        step_penalty=-0.001,
        new_inventory_item_reward=0.25,
        health_lost_per_heart=-0.5,
    ),
    custom_terms=(
        CustomRewardTerm(
            "rupee_delta",
            lambda before, after, action:
                0.001 * (
                    after["progress"]["currency"]["rupees"]
                    - before["progress"]["currency"]["rupees"]
                ),
        ),
    ),
)
```

Do not reward a field merely because it is easy to read. Define the desired behavior first, test positive and adversarial transitions, inspect term distributions, and compare against a random-policy baseline.

# Tail Cave task: `zelda_env.tasks.tail_cave_room2`

## `make_tail_cave_room2_env(...)`

Constructs the base `ZeldaEnv` with the ten-action Tail Cave table and zero base reward, wraps it with `TailCaveRoom2Env`, and optionally adds `SchemaObservationWrapper`.

## `TailCaveRoom2Env`

The goal is to push both initial Hardhat Beetles into a pit without leaving map `0`, room `0x16`. Reset validation checks location, full health, and exactly two active target entities. `strict_reset=False` is useful only for diagnosis; training should keep it enabled.

Success is recorded only when both original sprite slots enter the falling status or disable while the player remains in the room. Slot identity and type-aware setup prevent unrelated disappearing entities from producing success.

## `TailCaveRewardConfig`

| Field | Default | Meaning |
| --- | ---: | --- |
| `step_penalty` | `-0.001` | Per-agent-step cost. |
| `beetle_cleared` | `+1.0` | First clearance of each original beetle. |
| `completion` | `+4.0` | Both beetles cleared. |
| `pit_potential_scale` | `+0.05` | Difference in negative normalized distance to the lower pit. |
| `damage_per_heart` | `-0.25` | Damage penalty in hearts. |
| `failure` | `-2.0` | Death or room departure. |

Task info adds `name`, `outcome`, `success`, elapsed steps, initial/cleared slots, damage in hearts, room-departure flag, and death flag. Timeout is truncation; success/death/departure are termination.

# Recording and save-state utilities

## `InfoStateRecorder`

```python
InfoStateRecorder(env, output_path, *, state_mode="full")
```

Writes one flushed JSONL event per reset/step without changing observations. `full` preserves all info. `compact` uses `compact_v2_state` to retain reward/debugging state and active sprites while dropping large raw tables and disabled slots. Always call `close()` so both the file and wrapped environment close.

## `generate_ladx_state`

`zelda_env.setup_state.generate_ladx_state` boots a ROM for a fixed number of frames and writes a reusable emulator state. Save states are tied to the ROM and emulator serialization format; retain hashes and validate them through the extractor before using them as curriculum resets.

# DreamerV3 bridge and training API

## `ZeldaEmbodiedEnv`

The adapter translates Gymnasium spaces and transitions into Embodied conventions. Policy observation keys are copied from `ObservationConfig`; it then adds:

- `reward`, `is_first`, `is_last`, `is_terminal`;
- `log/success`, `log/beetles_cleared`, `log/damage_hearts`;
- `log/room_departure`, `log/death`.

`is_last = terminated or truncated`; `is_terminal = terminated`. The adapter automatically resets on the next `step` after a completed episode. Its `info` property exposes the latest untouched Gymnasium info for visualization.

## `RandomPrefillAgent`

Wraps a Dreamer agent and replaces its first configured number of actions with reproducible uniform random actions. All state initialization, training, reporting, and save/load calls delegate to the real agent. Prefill changes data collection, not the model implementation.

## `DreamerPolicyConfig` and `DreamerPolicyRuntime`

`DreamerPolicyConfig.from_value(...)` validates the interactive checkpoint
configuration: `run_dir` is required; `checkpoint`, `accelerator`, `device`,
`input_mode`, and `dreamer_root` are optional. A relative checkpoint is
resolved from its run directory.

`DreamerPolicyRuntime` constructs the saved agent against a space-only
Embodied environment, restores the normal `RandomPrefillAgent` checkpoint
tree, and retains one recurrent policy carry. `decide(pixels, state_or_info)`
returns a `PolicyDecision` without owning or stepping an emulator. This lets
the Prolog bridge apply the decision to the already-open PyBoy session and
keeps manual and learned controls on one timeline.

## Bootstrap

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap --accelerator cuda
.venv/bin/python -m training.dreamerv3_tail_cave_r2.bootstrap --accelerator rocm
```

Uses the existing `.venv`, selects the CPU, CUDA, or ROCm dependency lock, removes conflicting vendor PJRT plugins, installs this project editable, and checks out the pinned DreamerV3 revision into ignored `.vendor/dreamerv3`. It does not create another environment. The native-Linux ROCm profile pins ROCm 7.14 userspace and `gfx1151` kernels for the Ryzen AI Max+ 395, followed by JAX 0.10.0 and AMD's exact `0.10.0+rocm7.14.0` plugin/PJRT artifacts.

## Accelerator selection

`training.dreamerv3_tail_cave_r2.accelerator` owns all backend configuration before JAX import:

- `configure_accelerator(requested, device_selector)` sets strict `JAX_PLATFORMS` and vendor visibility variables;
- `validate_accelerator(...)` returns immutable `AcceleratorRuntime` data and rejects an explicit CUDA/ROCm request if JAX falls back to CPU;
- `diagnostic_metadata(runtime)` records packages, devices, environment variables, and bounded vendor probes;
- `detect_install_accelerator()` selects a bootstrap profile from installed plugins or host devices;
- `requirement_lock(package_dir, accelerator)` maps a concrete backend to its generated lock.

Run a compiled matrix/gradient synchronization gate independently of Dreamer:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.accelerator_smoke \
  --accelerator rocm --device 0
```

The command returns JSON only after device discovery, JIT execution, automatic differentiation, host synchronization, and finite-value checks pass.

## Launcher

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.launcher \
  --accelerator rocm --device 0 --input-mode pixels --model-size size1m \
  --steps 10000 --seed 0 --env-workers 4
```

Important options are `--rom-path`, `--sym-path`, `--state-path`, `--logdir`, `--accelerator`, `--device`, `--seed`, `--steps`, `--model-size`, `--input-mode`, `--random-agent`, `--random-prefill-steps`, `--env-workers`, and `--worker-mode`. `--gpu` remains a deprecated alias for `--device`. Unknown arguments are forwarded to Dreamer, enabling explicit config overrides without editing the pinned checkout. The launcher reserves `--run.envs`, `--run.debug`, and `--script`; use its worker options so raw Dreamer overrides cannot bypass the safe lifecycle.

`--worker-mode auto` uses serial debug execution for one worker and spawned processes for two or more. Every process creates an independent emulator and receives seed `base_seed + worker_index * 100000`. The launcher selects `spawn` before Dreamer imports or accelerator initialization, while JAX and the agent stay in the learner process. Both `run.steps` and random prefill are aggregate transition budgets; the vectorized prefill implementation preserves an exact final partial batch.

Each run writes `run_metadata.json` with the ROM/reset hashes, Python and package versions, pinned Dreamer revision, requested/resolved accelerator, JAX backend/devices, CUDA/ROCm visibility, bounded vendor diagnostics, input mode, full argument list, and resolved environment-worker topology and seeds. The launcher replaces the CUDA value stored in `config.json` with the validated runtime backend before Dreamer builds the agent. Evaluation and visualization do the same, allowing a compatible checkpoint to run on another JAX backend. Checkpoints are compatible only when observation keys/shapes, action ordering/count, model preset, and network configuration match.

## Environment worker benchmark

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.benchmark_env_workers \
  --workers 4 --mode process --steps 10000 --warmup-steps 1000 \
  --output /tmp/zelda-workers-4.json
```

This command runs the same Embodied driver and real Zelda/PyBoy adapter as training, but uses a reproducible random policy so it measures emulator, adapter, batching, and IPC throughput without Dreamer compilation. Its JSON result includes requested and measured transitions, elapsed time, transitions and emulator frames per second, episode ends, successes, start method, and every worker seed. It always closes the driver and its worker processes in a `finally` block.

## Evaluation and random baseline

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.random_baseline --episodes 100
.venv/bin/python -m training.dreamerv3_tail_cave_r2.evaluate runs/<run> --episodes 100
```

Evaluation reports success rate, completion length, return, departures, deaths, and false successes. Use the same episode count and seeds when comparing reward/action changes. The current project acceptance target is documented in [training.md](training.md), not hard-coded into the environment.

# Checkpoint visualization API

```bash
.venv/bin/python -m training.dreamerv3_tail_cave_r2.checkpoint_viewer runs/<run>
```

`CheckpointViewerApp` is the Tk dashboard. Checkpoint inference and emulator stepping remain in the main process; the UI is spawned separately so Tk cannot block policy execution and JAX is not forked after CUDA or ROCm initialization.

`PlaybackStats` tracks current/cumulative episodes and a bounded 5,000-transition reward history. `RewardHistogramPanel` renders negative/zero/positive reward bins without plotting dependencies. `RoomMapPanel` and `SpriteMapPanel` show semantic geometry alongside the native image.

The viewer displays runtime/checkpoint metadata, applied and selected actions, native image, current reward, named terms, persistent outcome tags, success rate, reward histogram/statistics, task state, player/inventory/location, room objects, sprites, complete info JSON, and policy tensor summaries.

# Example programs

## `examples/random_agent.py`

The smallest automated real-ROM smoke test. It constructs the environment using centralized default paths, samples the action space, handles termination/truncation, and closes resources. Use it after changing paths, actions, backend events, or save-state loading.

## `examples/manual_debug_viewer.py`

Interactive PyBoy play with semantic debugging windows. It is the fastest way to compare what a human sees against extracted player, map, object, sprite, inventory, progress, effect, and flag fields before those fields are used for rewards.

# Extension recipes

## Change the action space

1. Create a new immutable tuple of `ActionSpec` values.
2. Call `define_action_space` in a test.
3. Document every index and button combination.
4. Pass the table to `ZeldaEnv` or a task factory.
5. Update viewer labels and training metadata if task-specific constants change.
6. Start new checkpoints; old policy outputs no longer have guaranteed meaning.

## Add a semantic observation

1. Add or confirm a stable path in `state_schema.md` and `zelda_env.schema`.
2. Extract and zero-fill it with a stable type.
3. Add a `FeatureSpec` or fixed tensor in `observations.py`.
4. Add the matching `spaces.Box` in `define_input_space` and encoder output in `encode_input`.
5. Decide normalization/divisor and clipping explicitly.
6. Test missing fields with both `strict=True` and `strict=False`.
7. Assert space containment across all 54 save states.
8. Change the input-mode/checkpoint compatibility identifier by starting a new run.

## Add or change a reward

1. State the behavior being encouraged and likely exploit paths.
2. Use stable state transitions, not raw pixels or transient list positions.
3. Give every term a unique human-readable name.
4. Suppress room-local disappearance signals across room changes.
5. Test no-op, positive, negative, room-transition, death, and terminal cases.
6. Plot term magnitudes/frequencies and rerun a random baseline.
7. Start a new replay/checkpoint for an interpretable experiment objective.

## Add a task

1. Wrap `ZeldaEnv`; keep generic extraction in the base package.
2. Validate the reset state aggressively.
3. Define task-specific actions and immutable reward configuration.
4. Track entity identity by stable slot plus type where necessary.
5. Separate success/failure termination from time-limit truncation.
6. Add task info sufficient to audit every terminal outcome.
7. Provide a factory, tests, random baseline, launcher config, and viewer labels.

## Add another game or emulator

1. Implement `EmulatorBackend` without leaking emulator types upward.
2. Add a game-specific symbol/memory-map and extractor package.
3. Produce the shared schema with complete defaults.
4. Freeze or compile runtime metadata so training does not require a source tree.
5. Validate action translation, frame advance, screen shape, memory reads, and save-state round trips.
6. Reuse `ZeldaEnv`, observation/reward APIs, recorder, and agent adapters wherever the contracts match.

# Validation checklist

Run these gates before committing API changes:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m zelda_env.validate_states
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python examples/random_agent.py --steps 10
.venv/bin/python docs/generate_api_docs.py
```

For training changes, also confirm `jax.devices()` reports the intended CUDA device, run a bounded real-ROM training smoke job, load its checkpoint, and inspect the live viewer.

The generated pydoc index is [pydoc/index.html](pydoc/index.html). Public names documented here are intended extension points. Leading-underscore helpers and private class state are implementation details and may change without a compatibility promise.
