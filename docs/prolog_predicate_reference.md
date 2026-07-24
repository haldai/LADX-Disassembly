# Prolog Zelda Predicate Reference

This is the predicate-oriented companion to the
[Prolog Zelda Environment Manual](prolog_zelda_environment.md). It follows the
mode-and-determinism style used by Prolog library references.

The prompt predicates are defined by
`examples/neurosymbolic_environment.pl`. Lower-level lifecycle predicates live
in `neurosymbolic/prolog/zelda_runtime.pl`; state predicates live in
`neurosymbolic/prolog/zelda_schema_primitives.pl`.

## Notation

| Mark | Meaning |
| --- | --- |
| `+Arg` | Argument must be instantiated. |
| `-Arg` | Argument is produced by the predicate. |
| `?Arg` | Argument may be bound or unbound. |
| `det` | Succeeds exactly once or throws. |
| `semidet` | Succeeds at most once. |
| `nondet` | May produce multiple answers on backtracking. |

## Buttons

### `button(?Button)` is nondet

Enumerates the explicit no-operation token and every physical button accepted
by `press_button/2`:

```prolog
?- button(Button).
   Button = noop
;  Button = up
;  Button = down
;  Button = left
;  Button = right
;  Button = a
;  Button = b
;  Button = start
;  Button = select.
```

Control atoms are case-insensitive when passed to the Python boundary, but the
enumerator deliberately returns the canonical lower-case spelling. `noop` is
a logical action token rather than a physical Game Boy button.

### `buttons` is det

Prints the complete button list and simultaneous-direction restriction:

```prolog
?- buttons.
Buttons=[noop,up,down,left,right,a,b,start,select]
noop must be alone; other subsets may be simultaneous except opposing directions.
```

### `buttons(-Buttons)` is det

Returns the complete ordered list:

```prolog
?- buttons(Buttons).
   Buttons = [noop,up,down,left,right,a,b,start,select].
```

`noop` must appear alone. Other subsets may be held simultaneously except a
set containing both `up` and `down`, or both `left` and `right`.

## Prompt help

### `help` is det

Lists every high-level predicate documented by `help/1`.

### `help(+PredicateIndicator)` is det

Prints the mode, determinism, description, and examples for one predicate:

```prolog
?- help(press_button/2).
```

Throws `existence_error(predicate_manual, PredicateIndicator)` when the
indicator is not part of the prompt interface.

## Session lifecycle

### `start(+StatePath)` is det

Starts a headless environment at `StatePath`.

```prolog
?- start('save_states/azle.gbc.state').
```

This original one-argument form is retained. It does not load a policy. A later
`load_policy/1` uses automatic accelerator selection.

Throws if another high-level session is already active or the environment
cannot be constructed. Partial startup is cleaned up before the error is
re-thrown.

### `start(+StatePath, +RunDir)` is det

Starts a headless environment and restores `RunDir/ckpt/latest` with
`accelerator=auto`.

```prolog
?- start(
     'game/states/tail_cave_room2.state',
     'runs/my-run'
   ).
```

The original automatic form is retained. If policy restoration fails, the
newly created environment is closed.

### `start(+StatePath, +RunDir, +Accelerator, +Device)` is det

Starts an environment and restores a policy on an explicit backend.

```prolog
?- start(
     'game/states/tail_cave_room2.state',
     'runs/my-run',
     rocm,
     0
   ).
```

`Accelerator` is one of `auto`, `cpu`, `cuda`, or `rocm`. `Device` is an
integer or text selector. The corresponding runtime profile must already be
installed.

### `reset` is det

Reloads the saved state originally passed to `start/1`, resets recurrent policy
carry, creates a new immutable situation, and imports its live projection.

### `close` is det

Closes the viewer, loaded policy, PyBoy, detached worker, and ScryNeuro handle.
It removes the active high-level session and prints the remaining handle count.

Use this for normal shutdown:

```prolog
?- close.
Closed. Live ScryNeuro handles: 0
```

Controller exit by `halt.`, terminal EOF, or process termination is also safe:
request-pipe EOF closes the worker counterpart.

## Manual control

### `press_button(+Buttons, +DurationMs)` is det

Holds one simultaneous button set for emulated time and imports exactly one
live successor projection.

```prolog
?- press_button([noop], 50).
?- press_button([up], 50).
?- press_button([up, a], 100).
?- press_button([left, b], 1000).
```

`DurationMs` must be from 1 through 10,000. The worker converts it to the
smallest covering number of 60 Hz frames. Frames run without a wall-clock
limit by default; `set_framerate/1` can pace them.

`[noop]` explicitly advances those frames with no physical button held and is
equivalent to the empty set `[]`. It cannot be combined with another token.

The call rejects:

- an unknown button;
- `noop` together with a physical button;
- `up` together with `down`;
- `left` together with `right`;
- a duration outside the accepted range.

Validation happens before PyBoy advances. Buttons are released in a cleanup
boundary even if frame advancement fails.

## Framerate control

### `set_framerate(+FramesPerSecond)` is det

Sets the detached worker's wall-clock emulation limit:

```prolog
?- set_framerate(60).
Framerate=pairs([string("framerate")-number(60.0),string("unlimited")-boolean(false)])
```

Zero restores unlimited execution. A positive finite value requests that many
emulated frames per wall-clock second: `60` is approximately real time, `30`
is half speed, and `120` is double speed. Negative and non-finite values are
rejected before changing the active limit.

The setting persists across `reset/0` and affects later manual, policy, and
low-level steps. It does not change the fixed 60 Hz emulated timeline,
`DurationMs` conversion, policy `frame_skip`, logical state, or viewer polling.

### `framerate(-FramesPerSecond)` is det

Returns the active positive FPS limit, or `0.0` when execution is unlimited:

```prolog
?- framerate(FPS).
   FPS = 60.0.
```

## Policy control

### `load_policy(+RunDir)` is det

Restores `RunDir/ckpt/latest` using automatic accelerator selection:

```prolog
?- load_policy('runs/my-run').
```

### `load_policy(+RunDir, +Checkpoint)` is det

Restores an explicit checkpoint with automatic accelerator selection:

```prolog
?- load_policy(
     'runs/my-run',
     'ckpt/20260723T190152F038009'
   ).
```

A relative checkpoint is resolved from `RunDir`.

### `load_policy(+RunDir, +Accelerator, +Device)` is det

Restores the latest checkpoint on an explicit backend:

```prolog
?- load_policy('runs/my-run', cpu, 0).
?- load_policy('runs/my-run', cuda, 0).
?- load_policy('runs/my-run', rocm, 0).
```

JAX backend initialization is process-global. Close and start a new session
before changing vendor backends.

### `policy_step` is det

Asks the loaded recurrent policy for one decision, maps its stable logical
button set to the current environment action table, applies it exactly once,
and imports the live successor projection.

Throws when no policy is loaded or the checkpoint/runtime contract is invalid.

## Inspection and visualization

### `current_situation(-Situation)` is semidet

Returns the latest immutable situation identifier for the active session.

### `ground` is det

Imports the complete retained interpretation for the current situation.
Automatic controls import only location, player, sprite, and sprite-category
facts; use `ground/0` before querying the other schema predicates.

### `worker_status` is det

Prints the detached worker's:

- `pid`;
- `session_id`;
- `running` state;
- ignored diagnostic `log_path`.

For a healthy detached worker, `pid` and `session_id` are equal.

### `show` is det

Starts or refreshes the optional process-isolated viewer. `start/*` is
headless, so this is the only high-level predicate that opens a window.

Closing the viewer window does not close Scryer or PyBoy.

## Low-level environment runtime

Import:

```prolog
:- use_module('neurosymbolic/prolog/zelda_runtime.pl').
```

All emulator side effects are deterministic and cut after one successful
execution. Backtracking never repeats an action.

| Predicate | Determinism | Contract |
| --- | --- | --- |
| `zelda_open(+ConfigJson, -Session)` | `det` | Launch a detached Python-owned environment. |
| `zelda_reset(+Session, +Seed, -Situation)` | `det` | Reset and import the live projection. |
| `zelda_step(+Session, +Action, -Situation, -Reward, -Terminated, -Truncated)` | `det` | Apply one discrete action. |
| `zelda_press_buttons(+Session, +Buttons, +DurationMs, -Situation, -Reward, -Terminated, -Truncated)` | `det` | Apply one timed simultaneous set. |
| `zelda_set_framerate(+Session, +FramesPerSecond, -Status)` | `det` | Set wall-clock emulation pacing; zero is unlimited. |
| `zelda_framerate(+Session, -FramesPerSecond)` | `det` | Query the active FPS limit. |
| `zelda_load_policy(+Session, +RunDir, -Status)` | `det` | Load latest policy with `auto`. |
| `zelda_load_policy(+Session, +RunDir, +Checkpoint, -Status)` | `det` | Load an explicit checkpoint with `auto`. |
| `zelda_load_policy_json(+Session, +ConfigJson, -Status)` | `det` | Advanced policy configuration. |
| `zelda_policy_status(+Session, -Status)` | `det` | Inspect the loaded policy. |
| `zelda_policy_step(+Session, -Situation, -Action, -Name, -Reward, -Terminated, -Truncated)` | `det` | Apply one policy decision. |
| `zelda_state(+Session, +Situation, -JsonTerm)` | `det` | Return the complete schema as parsed JSON. |
| `zelda_state_json(+Session, +Situation, -Chars)` | `det` | Return the complete schema as JSON characters. |
| `zelda_ground(+Session, +Situation)` | `det` | Import one complete retained interpretation. |
| `zelda_schema_json_value(+Session, +Situation, +Path, -JsonTerm)` | `det` | Query one schema path without full import. |
| `zelda_actions(+Session, -JsonTerm)` | `det` | Return the discrete action table. |
| `zelda_save_image(+Session, +Path, -SavedPath)` | `det` | Save the latest RGB frame. |
| `zelda_show_image(+Session, -Status)` | `det` | Start or update the viewer. |
| `zelda_viewer_status(+Session, -Status)` | `det` | Inspect viewer state. |
| `zelda_worker_status(+Session, -Status)` | `det` | Inspect worker PID/session/log. |
| `zelda_close_image(+Session, -Status)` | `det` | Close only the viewer. |
| `zelda_current_situation(+Session, -Situation)` | `semidet` | Return the latest situation. |
| `zelda_close(+Session)` | `det` | Close and reap one session. |
| `zelda_handle_count(-Count)` | `det` | Count live ScryNeuro handles. |

Advanced asynchronous supervisor predicates are documented in
[neurosymbolic_interface.md](neurosymbolic_interface.md#prolog-apis).

## Logical schema predicates

Import:

```prolog
:- use_module(
     'neurosymbolic/prolog/zelda_schema_primitives.pl'
   ).
```

The live projection provides location/player and sprite/category predicates.
The predicates marked **full** require `ground/0` or `zelda_ground/2` for that
situation.

| Predicate | Availability | Meaning |
| --- | --- | --- |
| `current_room(+Situation, -Room)` | live | Current room term. |
| `current_location(+Situation, -Location)` | live | Current location term. |
| `location_identity(+Situation, +Location, -Indoor, -MapId, -RoomId)` | live | Stable location identity. |
| `player(+Situation, -Link)` | live | Player agent. |
| `player_position(+Situation, +Link, -X, -Y, -Z)` | live | Player coordinates. |
| `player_health(+Situation, +Link, -Current, -Maximum)` | live | Eighth-heart current health and full-heart maximum. |
| `player_direction(+Situation, +Link, -Direction)` | live | Direction code. |
| `sprite(+Situation, -Sprite, -Slot, -TypeId, -Enabled)` | live | Sprite slot and enabled state. |
| `sprite_category(+Situation, +Sprite, -Category)` | live | Semantic sprite category. |
| `schema_value(+Situation, +Path, -Value)` | **full** | Generic canonical scalar lookup. |
| `schema_value(+Situation, +Path, -Value, -Truth, -Confidence, -Evidence)` | **full** | Generic lookup with grounding metadata. |
| `inventory_slot(+Situation, +Link, -Slot, -Index, -ItemId)` | **full** | Inventory slot record. |
| `inventory_item(+Situation, +Link, -Slot, -Item, -ItemId)` | **full** | Non-empty inventory item. |
| `equipped_item(+Situation, +Link, -Button, -ItemId)` | **full** | Equipped A/B item. |
| `room_object(+Situation, +Room, -Index, -ObjectId)` | **full** | Runtime room object. |
| `room_cell(+Situation, +Room, -Cell, -Row, -Column, -TileId)` | **full** | Policy-grid cell. |
| `sprite_position(+Situation, +Sprite, -X, -Y, -Z)` | **full** | Sprite coordinates. |
| `sprite_status(+Situation, +Sprite, -StatusId, -StatusName)` | **full** | Sprite status. |
| `progress_value(+Situation, -Path, -Value)` | **full** | Persistent progress value. |
| `effect_value(+Situation, -Path, -Value)` | **full** | Transient effect value. |
| `flag_value(+Situation, -Path, -Value)` | **full** | Gameplay flag. |
| `raw_entity_value(+Situation, -Table, -Slot, -Value)` | **full** | Raw entity-table value. |
| `primitive_action(+Situation, -Action, -Index, -Name)` | **full** | Discrete action definition. |
| `action_button(+Situation, +Action, -Button)` | **full** | Button belonging to an action. |

Failure of a logical predicate means the fact is absent from the imported
interpretation; it does not establish classical negation.

## Neuro-symbolic predicate template

The project includes a copyable learned predicate example:

- Python evidence producer:
  `examples/neurosymbolic_predicate_template.py`;
- Prolog evidence consumer:
  `examples/neurosymbolic_predicate_template.pl`;
- development walkthrough:
  [Neuro-Symbolic Predicate Development Template](neurosymbolic_predicate_template.md).

It demonstrates explicit `true`/`false`/`unknown` results, confidence,
model-revision provenance, immutable-situation keys, replacement and cleanup,
and a confidence-gated rule without presenting uncertain failure as negation.

Import:

```prolog
:- use_module('examples/neurosymbolic_predicate_template.pl').
```

| Predicate | Determinism | Contract |
| --- | --- | --- |
| `import_example_enemy_nearby_json(+JsonChars)` | `det` | Parse, validate, and retain one prediction envelope. |
| `import_example_enemy_nearby(+JsonTerm)` | `det` | Import the equivalent parsed Scryer JSON term. |
| `example_enemy_nearby(+Situation, ?Sprite, -Truth, -Confidence, -Source, -Evidence)` | `nondet` | Query the complete learned result and provenance. |
| `trusted_enemy_nearby(+Situation, ?Sprite, +MinimumConfidence)` | `nondet` | Query only explicitly true results meeting a caller-selected threshold. |
| `forget_example_predictions(+Situation)` | `det` | Remove retained example predictions for one situation. |
