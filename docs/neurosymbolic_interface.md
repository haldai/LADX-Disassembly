# Neuro-Symbolic Zelda Interface

## Scope

This layer lets Scryer Prolog boot and control the general Zelda Gymnasium
environment, inspect the complete semantic-state schema v3, import a finite
first-order interpretation, and display the current image. It is independent
of Tail Cave reward logic and does not modify DreamerV3 training.

The current phase grounds hand-declared predicates. It intentionally does not
yet learn predicate meanings, invent task languages, induce rules, or compile
logical plans into learned options. Those later stages can build on the stable
situation and provenance contracts described here.

## Architecture and side-effect boundary

```text
Object-level Scryer Prolog
  |
  | lifecycle calls through ScryNeuro (impure, deterministic)
  v
ScryNeuro FFI ---- embedded EnvironmentProcess client
                              |
                              | newline-delimited JSON request/reply
                              v
                 detached Python worker (new OS session)
                    |          |                 |
                    v          v                 v
              ZeldaEnv/PyBoy  SchemaV3Grounder  Dreamer/JAX policy
                    |          |
                    v          v
                RGB frame  finite M_s = <D_s, I_s>
                    |
                    v
              isolated Tk viewer process

Independent supervisory Scryer Prolog
  ^                              |
  | acknowledged situation JSON | intervention JSON + proof
  +------------------------------+
```

`zelda_reset/3`, `zelda_step/6`, viewer calls, and closure are side effects.
They have cuts and execute at most once per successful call. Backtracking only
searches facts already imported for an immutable situation; it never rewinds
PyBoy or repeats an action.

Scryer embeds only the serialized transport client. The worker owns
`ZeldaLogicInterface`, PyBoy, the grounder, viewer lifecycle, and optional JAX
policy state. It is launched with a new operating-system session and reports
its PID/session ID through `zelda_worker_status/2`. Requests are serialized by
the client; one response completes each deterministic Prolog side effect.
Normal closure asks the worker to close and then waits and reaps it. An
unexpected controller exit closes the pipe, causing the worker to close its
owned runtime.

The viewer is another operating-system process. Closing its window destroys
only that process. Scryer, the environment worker, imported facts, and the
interactive shell remain alive. A bounded latest-frame PNG is the only viewer
payload, so an unattended GUI cannot accumulate frames.

## Multi-process Prolog control plane

The first Scryer process is the object-level controller. It owns the current
policy symbol and imported Prolog facts. Its detached Python worker owns PyBoy,
retained schema snapshots, and neuro-policy calls. The second Scryer process is
an asynchronous supervisory meta-agent. It owns qualitative feature
definitions, event formulae, transition rules, and proof traces. The supervisor
cannot step or close the emulator.

```text
controller process                         supervisor process
------------------                         ------------------
Zelda environment
full M_s facts
active_policy(P)
      |
      | situation projection (at least once)
      +------------------------------------>
                                      import M'_s
                                      compare s_(t-1), s_t
                                      meta-interpret event formula
                                      select highest-priority rule
      <------------------------------------+
      intervention(target policy, proof)
      |
explicit policy boundary
deduplicate message ID
reject stale situation
apply active_policy(Target)
acknowledge receipt
```

An intervention is advisory until `zelda_policy_boundary/3` is called. This is
the synchronization point where an RL dispatcher should stop selecting from
one neuro-policy and begin selecting from another. If the controller has
already advanced beyond the intervention's situation, the request is marked
`stale` and acknowledged without changing policy.

### Reliable local mailbox

`neurosymbolic.messaging.AtomicJsonMailbox` provides two isolated atomic
filesystem queues under ignored `.runtime/neurosymbolic/` storage. Every
envelope has:

```json
{
  "protocol": "zelda.logic.control.v1",
  "message_id": "unique-id",
  "channel": "session-channel",
  "kind": "situation",
  "sender": "controller",
  "sent_at_ns": 1784797842099088279,
  "correlation_id": null,
  "payload": {}
}
```

Receivers atomically move messages to a role-specific processing directory.
Acknowledgement deletes the claimed file; release returns it to the inbox.
Claims left by a crashed consumer are recovered on role restart. Delivery is
therefore at least once, so both agents record processed IDs and apply policy
changes idempotently.

Exactly one live consumer of each role is supported per channel. Message names,
receipt names, and channels are validated against path traversal. The
controller watches the child process; the supervisor watches its controller
PID. Normal closure sends `shutdown`, waits, then escalates only the child
process if necessary.

### Compact live and asynchronous projections

Copying every generic and raw atom through ScryNeuro on every emulator step
would make logical conversion much slower than PyBoy. Reset, discrete step,
timed-button, and policy-step calls therefore import only live location,
player, sprite, and sprite-category facts automatically. Full schema trees and
retained interpretations remain in the detached worker. Use
`zelda_state/3`, `zelda_schema_json_value/4`, or explicit
`zelda_ground/2` when a rule needs more than that low-latency projection.

`supervisor_projection_predicate/1` is an exported dynamic declaration in
`zelda_runtime.pl`; it filters the live facts sent to the asynchronous
supervisor. The supervisor retains at most 32 imported situations. Rules that
need the larger retained interpretation should query it explicitly at a
deliberate policy boundary instead of restoring eager per-action imports.

### Qualitative meta-interpreter

`zelda_supervisor.pl` deliberately interprets a constrained event language
instead of executing arbitrary message-supplied goals:

| Formula | Meaning |
| --- | --- |
| `always` | Unconditional proof. |
| `feature_equals(F, V)` | Current feature equals `V`. |
| `changed(F)` | Previous and current feature values differ. |
| `increased(F)`, `decreased(F)` | Numeric monotonic change. |
| `became_zero(F)` | Nonzero previous value and zero current value. |
| `crossed_below(F, T)` | Crossed from at/above `T` to below. |
| `crossed_above(F, T)` | Crossed from at/below `T` to above. |
| `all(Events)` | Every child formula has a proof. |
| `any(Events)` | At least one child formula has a proof. |
| `no(Event)` | Explicit negation-as-no-proof. |

Initial feature declarations are `enemy_count`, `enabled_sprite_count`,
`current_health_eighths`, `maximum_hearts`, and `room_identity`.
`meta_interpret/4` returns a JSON-shaped proof containing the exact before and
after values.

Rules use:

```prolog
supervision_rule(
    RuleId,
    FromPolicy,       % or any
    EventFormula,
    ToPolicy,
    Priority,
    Confidence,
    Provenance
).
```

The built-in general example requests `open_chest` when `enemy_count` becomes
zero while `kill_enemies` is active. `add_supervision_rule/7` and
`remove_supervision_rule/1` change rules in the supervisor. The controller can
send `rule_add` and `rule_remove` JSON commands with
`zelda_supervisor_command/4`; event JSON uses the same operation names as the
table above.

The current implementation provides the formal event language, rule storage,
prioritized proof search, provenance, confidence, and transport needed for
induction. Learning new qualitative feature definitions or rules from
trajectories remains a later phase; learned evidence must not be mislabeled as
hand-declared schema truth.

## Native dependency bootstrap

ScryNeuro is pinned in `neurosymbolic/dependencies.toml` to revision
`33f0acf0bc8070e8a5458ed5e88d05663a82a3e5`. The bootstrap uses the existing
project `.venv`; it never creates another virtual environment.

```bash
.venv/bin/python -m neurosymbolic.bootstrap
```

The command:

1. validates Python 3.14 and its shared `libpython`;
2. validates Scryer's `library(ffi)`;
3. clones or updates ignored `.vendor/scryneuro`;
4. refuses to overwrite tracked local ScryNeuro edits;
5. checks out the exact recorded revision;
6. builds PyO3 with `.venv/bin/python`; and
7. imports the Zelda bridge from Scryer and finishes with zero handles.

For a previously built exact checkout:

```bash
.venv/bin/python -m neurosymbolic.bootstrap --skip-checkout --skip-build
```

The code preserves the literal `.venv/bin/python` path instead of resolving its
symlink to `/usr/bin/python`; resolving that link would silently lose
`pyvenv.cfg` discovery and the installed Gymnasium/PyBoy packages.

## Formal model

### Language before grounding

`neurosymbolic/prolog/zelda_language.pl` is the authoritative formal
vocabulary. `zelda_sort/1`, `constant_symbol/2`, and
`predicate_signature/3` declare symbols without consulting emulator RAM.
Examples include:

- the constant `link : agent`;
- `player_health(agent, scalar, scalar)`;
- `room_object(room, scalar, scalar)`;
- `sprite_position(sprite, scalar, scalar, scalar)`; and
- `primitive_action(primitive_action, scalar, scalar)`.

This follows the intended direction of interpretation: invent or select a
formal target language first, then ground its non-logical symbols in a Zelda
domain of discourse.

### Finite Tarski structure per situation

Every reset and step creates a globally unique immutable situation constant.
For situation `s`, Python constructs:

```text
M_s = <D_s, I_s>
```

`D_s` is a finite typed domain containing Link, the current location and room,
the 128 policy-grid cells, inventory slots and non-empty item kinds, sprite
instances, schema capabilities, raw-table names, and primitive actions.

`I_s` is represented by finite ground atoms. Each atom records:

| Field | Meaning |
| --- | --- |
| `predicate` | Declared predicate symbol. |
| `arguments` | Ground domain terms and JSON scalar values. |
| `truth` | `true`, `false`, or `unknown`. |
| `confidence` | Grounding confidence from `0.0` to `1.0`. |
| `source_path` | Exact schema-v3 evidence path. |
| `evidence` | `semantic` or `raw`. |

The runtime uses a finite, range-restricted, situation-local Herbrand base. It
does not enumerate every well-formed first-order formula and does not try to
construct an online maximal-consistent Henkin theory. That separation matters:
formula generation and theory search are future reasoning policies, while the
current interface supplies a finite model over observed game state.

### Unknown is not false

Schema `null` becomes the ground value `unknown`, truth `unknown`, and
confidence `0.0`. `holds/3` succeeds only for atoms tagged `true`; failure of
`holds/3` is absence of positive evidence, not classical negation. Use
`atom_truth/5` or six-argument `schema_value/6` when epistemic status matters.

## Python modules

### `neurosymbolic.grounding`

`SchemaV3Grounder.ground(state, situation)` first validates the full v3 schema,
then emits a deterministic `GroundedInterpretation`. It never mutates `state`.

There are two simultaneous views:

- `schema_value(Path, Value)` covers every scalar leaf under canonical
  `meta`, `map`, `sprites`, `progress`, `effects`, `flags`, and optionally
  `raw`;
- curated atoms give stable names and typed identities to frequently used
  concepts.

Compatibility aliases (`world`, `player`, `inventory`, `entities`, and
`room`) are excluded, preventing duplicate logical facts. All 239
`map.room.objects_runtime` entries are available as `room_object`; the first
`16 × 8` entries also receive row/column `room_cell` terms. All 16 sprite slots
remain explicit, including disabled slots.

`canonical_schema_state` returns a detached canonical tree.
`lookup_schema_value` implements strict dotted/indexed access such as:

```python
lookup_schema_value(state, "sprites.player.health.current")
lookup_schema_value(state, "map.room.objects_runtime[18]")
lookup_schema_value(state, "raw.entity_tables.wEntitiesPosXTable[2]")
```

### `neurosymbolic.wrapper`

`NeuroSymbolicEnvWrapper` is a normal `gymnasium.Wrapper`. It returns the
wrapped observation, reward, terminated flag, truncated flag, action space, and
observation space unchanged. It only adds `info["logic"]`.

```python
wrapped = NeuroSymbolicEnvWrapper(
    env,
    history_limit=256,
    include_interpretation_in_info=False,
)
observation, info = wrapped.reset(seed=0)
situation = info["logic"]["situation"]
interpretation = wrapped.interpretation(situation)
```

Situation counters never reset during the wrapper lifetime, including across
environment resets. The bounded history evicts old snapshots and raises
`KeyError` for an expired situation rather than returning newer mutable state
under an old name.

### `neurosymbolic.bridge`

`ZeldaBridgeConfig` is the only environment-construction input visible across
FFI:

| JSON field | Default and meaning |
| --- | --- |
| `rom_path` | Compiled `game/rom/ladx.gbc`. |
| `sym_path` | Compiled `game/symbols/ladx.sym`. |
| `state_path` | Canonical saved state; `null` means normal reset. |
| `seed` | Default reset seed. |
| `frame_skip` | Emulator frames per discrete action. |
| `max_episode_steps` | Optional base time limit. |
| `history_limit` | Retained immutable situations. |
| `include_raw` | Include `raw.entity_tables`; defaults to `true`. |

Unknown configuration keys fail immediately. `ZeldaLogicInterface` exposes
JSON-string methods because JSON is the stable, auditable interchange format
already parsed by Scryer:

| Method | Result |
| --- | --- |
| `reset_json(seed=-1)` | Reset and compact successor metadata. |
| `step_json(action)` | One action and compact successor metadata. |
| `press_buttons_json(buttons_json, duration_ms)` | Timed simultaneous buttons and compact successor metadata. |
| `set_framerate_json(frames_per_second)` | Set wall-clock pacing; zero is unlimited. |
| `framerate_json()` | Return the active FPS limit and unlimited flag. |
| `load_policy_json(config_json)` | Restore a Dreamer run/checkpoint for this live session. |
| `policy_status_json()` | Loaded checkpoint, input mode, action count, and accelerator. |
| `policy_step_json()` | Select, translate, and apply one recurrent policy action. |
| `state_json(situation="")` | Complete canonical schema tree. |
| `interpretation_json(situation="")` | Domain, atoms, provenance, counts. |
| `control_interpretation_json(situation="")` | Low-latency live location/player/sprite projection. |
| `schema_value_json(path, situation="")` | Direct generic path result. |
| `actions_json()` | Ordered discrete action table and buttons. |
| `save_frame(path)` | Atomic native-resolution PNG export. |
| `show_frame_json()` | Start/update the isolated desktop viewer. |
| `viewer_status_json()` | Nonblocking viewer process status. |
| `close_viewer_json()` | Stop only the viewer. |
| `close()` | Idempotently close viewer and emulator. |

`neurosymbolic.messaging.EnvironmentProcess` mirrors these JSON methods over a
dedicated serialized request/reply pipe pair. It launches
`python -m neurosymbolic.environment_worker` in a new OS session, redirects
worker stdout and stderr to ignored
`.runtime/neurosymbolic/environment-workers/`, and owns deterministic shutdown
and reaping.

## Prolog APIs

### Environment lifecycle

Import:

```prolog
:- use_module('neurosymbolic/prolog/zelda_runtime.pl').
:- use_module('neurosymbolic/prolog/zelda_schema_primitives.pl').
```

The runtime API is:

| Predicate | Contract |
| --- | --- |
| `zelda_open(+ConfigJson, -Session)` | Launch one detached Python-owned environment. |
| `zelda_reset(+Session, +Seed, -Situation)` | Reset and import its live projection. |
| `zelda_step(+Session, +Action, -Situation, -Reward, -Terminated, -Truncated)` | Step exactly once and import the live successor projection. |
| `zelda_press_buttons(+Session, +Buttons, +DurationMs, -Situation, -Reward, -Terminated, -Truncated)` | Press a validated simultaneous key set for 1–10,000 ms and import the live successor projection. |
| `zelda_set_framerate(+Session, +FramesPerSecond, -Status)` | Set wall-clock emulation pacing; zero is unlimited. |
| `zelda_framerate(+Session, -FramesPerSecond)` | Query the active FPS limit. |
| `zelda_load_policy(+Session, +RunDir, -Status)` | Load the checkpoint named by `ckpt/latest`. |
| `zelda_load_policy(+Session, +RunDir, +Checkpoint, -Status)` | Load an explicit checkpoint directory. |
| `zelda_load_policy_json(+Session, +ConfigJson, -Status)` | Advanced loader with accelerator/device/input-mode fields. |
| `zelda_policy_status(+Session, -Status)` | Inspect the loaded RL policy. |
| `zelda_policy_step(+Session, -Situation, -Action, -ActionName, -Reward, -Terminated, -Truncated)` | Apply one checkpoint-selected action and import the live successor projection. |
| `zelda_state(+Session, +Situation, -JsonTerm)` | Full canonical schema as Scryer JSON terms. |
| `zelda_state_json(+Session, +Situation, -Chars)` | Same state as raw JSON characters. |
| `zelda_ground(+Session, +Situation)` | Explicitly import a retained complete interpretation. |
| `zelda_schema_json_value(+Session, +Situation, +Path, -JsonTerm)` | Direct generic Python lookup. |
| `zelda_actions(+Session, -JsonTerm)` | Stable action table. |
| `zelda_save_image(+Session, +Path, -SavedPath)` | Save the latest RGB image. |
| `zelda_show_image(+Session, -Status)` | Start/update the desktop viewer. |
| `zelda_viewer_status(+Session, -Status)` | Inspect viewer without blocking. |
| `zelda_worker_status(+Session, -Status)` | Inspect the detached environment PID/session/log. |
| `zelda_close_image(+Session, -Status)` | Close only the viewer. |
| `zelda_close(+Session)` | Close one session and release its facts/handle. |
| `zelda_handle_count(-Count)` | Diagnose live ScryNeuro handles. |

Supervisory control adds:

| Predicate | Contract |
| --- | --- |
| `zelda_attach_supervisor(+Session, +Channel, -Status)` | Launch the independent Scryer supervisor. |
| `zelda_attach_supervisor(+Session, +Root, +Channel, -Status)` | Use an explicit mailbox root. |
| `zelda_supervisor_status(+Session, -Status)` | Inspect the child process. |
| `zelda_set_policy(+Session, +Policy)` | Set the current symbolic neuro-policy. |
| `zelda_active_policy(+Session, -Policy)` | Query the selected policy. |
| `zelda_policy_boundary(+Session, -Policy, -Interventions)` | Deduplicate and apply pending non-stale requests. |
| `zelda_apply_intervention(+Session, +Message, -Result)` | Apply one parsed envelope idempotently. |
| `zelda_supervisor_command(+Session, +Kind, +PayloadJson, -Envelope)` | Send a rule/meta command. |
| `zelda_detach_supervisor(+Session)` | Shut down and reap only the supervisor child. |

Example:

```prolog
?- zelda_open("{}", S),
   zelda_reset(S, 0, T),
   player_health(T, link, CurrentEighths, MaximumHearts),
   current_room(T, Room),
   zelda_show_image(S, Viewer).

?- zelda_step(S, 1, T1, Reward, Terminated, Truncated),
   player_position(T1, link, X, Y, Z).

?- zelda_press_buttons(S, [up, a], 100, T2, Reward, Terminated, Truncated),
   player_position(T2, link, X, Y, Z).

?- zelda_load_policy(S, 'runs/my-run', Policy),
   zelda_policy_step(S, T3, Action, ActionName, Reward, Terminated, Truncated).

?- zelda_close(S), zelda_handle_count(Count).
Count = 0.
```

Timed controls are serialized at the same safe emulator boundary as discrete
steps. Button atoms are case-insensitive; unknown buttons and opposing
directions fail before PyBoy advances. Durations are converted to the smallest
covering number of emulated 60 Hz frames, so the command does not sleep in
wall-clock time. Every button is released at a `finally` boundary, and each
successful command creates and publishes one immutable `manual_control`
successor.

The automatic successor projection is intentionally small. Predicates for
room grids, inventory, progress, effects, flags, action catalogues, generic
schema paths, raw tables, and the typed domain become available after
`zelda_ground(Session, Situation)`. Direct `zelda_state/3` and
`zelda_schema_json_value/4` calls query the worker without importing thousands
of facts.
Supervised example:

```prolog
?- zelda_open("{}", S),
   zelda_attach_supervisor(S, my_run, Supervisor),
   zelda_set_policy(S, kill_enemies),
   zelda_reset(S, 0, T0).

?- zelda_step(S, 1, T1, Reward, Terminated, Truncated),
   zelda_policy_boundary(S, ActivePolicy, Interventions).
```

### Generic and curated state predicates

After explicit `zelda_ground(Session, T)`, use generic lookup for immediate
access to new schema fields:

```prolog
schema_value(T, 'progress.currency.rupees', Rupees).
schema_value(
    T,
    'effects.magic_cost_modifier',
    Value,
    Truth,
    Confidence,
    Evidence
).
```

Use curated predicates in repeatedly executed rules:

| Area | Predicates |
| --- | --- |
| Location/map | `current_room/2`, `current_location/2`, `location_identity/5`, `room_object/4`, `room_cell/6` |
| Player | `player/2`, `player_position/5`, `player_health/4`, `player_direction/3` |
| Inventory | `inventory_slot/5`, `inventory_item/5`, `equipped_item/4` |
| Sprites | `sprite/5`, `sprite_category/3`, `sprite_position/5`, `sprite_status/4` |
| Whole-game state | `progress_value/3`, `effect_value/3`, `flag_value/3` |
| Raw debugging | `raw_entity_value/4` |
| Actions | `primitive_action/4`, `action_button/3` |

Location, player, sprite, and sprite-category predicates are present in every
automatic live projection. The other rows require explicit full grounding for
that situation, or a direct state/schema RPC when importing facts is
unnecessary.

Health units are intentionally not normalized: current player health is in
eighth-heart units, while maximum health is in full hearts, exactly as defined
by schema v3. A future derived predicate may compare
`CurrentEighths` with `8 * MaximumHearts`.

`raw_entity_value/4` and generic `raw.*` paths are transparent but explicitly
tagged `raw`. They are suitable for debugging and promoting newly understood
fields, not portable cross-game rules.

## Interactive example

For a task-oriented walkthrough and troubleshooting guide, see the dedicated
[Prolog Zelda Environment Manual](prolog_zelda_environment.md). This section
summarizes how that entrance maps onto the lower-level runtime. The
[Prolog Zelda Predicate Reference](prolog_predicate_reference.md) provides the
mode-and-determinism catalogue for the prompt, runtime, and logical state
predicates.

```bash
source scripts/activate_neurosymbolic.sh
TERM=dumb scryer-prolog --no-add-history -f \
  examples/neurosymbolic_environment.pl
```

This script must be sourced, not executed. It locates the repository from its
own path, activates `.venv`, and configures the native ScryNeuro paths. Calling
`deactivate` runs the venv's original cleanup and then restores the exact prior
`SCRYNEURO_HOME` and `LD_LIBRARY_PATH` state, distinguishing unset, empty, and
non-empty values. It refuses to nest inside a different active virtualenv.

Keep `TERM=dumb` scoped to the `scryer-prolog` command as shown. Scryer's
enhanced line editor sends terminal cursor-position queries; some interactive
Zsh/terminal combinations stop dispatching the next query while waiting for
that response. In that failure mode Ctrl-C reports
`error('$interrupt_thrown', repl/0)`, proving the Zelda predicate was not
running. Plain terminal mode removes that handshake while leaving the detached
Tk image viewer unchanged.

At the prompt, pass the saved state directly to the environment entrance:

```prolog
?- start('save_states/azle.gbc.state').
?- worker_status.
?- press_button([noop], 50).
?- press_button([up, a], 100).
?- show.
?- current_situation(Situation).
?- ground.
?- inventory_item(Situation, link, Slot, Item, ItemId).
?- load_policy('runs/my-run', rocm, 0).
?- policy_step.
?- reset.
?- close.
```

`start(StatePath, RunDir)` combines environment and policy startup. Relative
state paths are resolved from the repository root. The policy loader reads the
run's `config.yaml`, `run_metadata.json`, and `ckpt/latest`, validates the JAX
backend, and restores the same wrapper checkpoint format used by evaluation.
An explicit checkpoint is available as `load_policy(RunDir, Checkpoint)`.
Use `load_policy(RunDir, Accelerator, Device)` or
`start(StatePath, RunDir, Accelerator, Device)` to select `cpu`, `cuda`, or
`rocm` directly from the prompt; the shorter forms retain `auto` selection.

`worker_status/0` shows that the environment PID is distinct and that its OS
session ID equals its PID. `ground/0` fully imports the current retained
situation; ordinary prompt controls avoid that expensive conversion.
`start/1` and `start/2` are headless and never open a window. Call `show/0`
only when a desktop viewer is wanted.

Normal `close/0` performs a request/reply shutdown and reaps the worker.
Controller termination via `halt/0`, terminal EOF, or process exit closes the
inherited request pipe; the worker handles EOF in its cleanup boundary, closes
PyBoy and any viewer, and exits.

Dreamer inference uses the checkpoint's pixel, semantic, or hybrid encoder on
the current session snapshot. Its fixed Tail Cave action index is translated
by logical button set into the general environment action table, so indices
such as `UP_B` cannot silently become another input. The loader creates no
second PyBoy process. Arbitrary compatible save states are accepted, although
a task-specific checkpoint is only expected to behave well on states covered
by its training distribution. A manual button sequence or direct discrete
step resets recurrent policy carry before the next policy decision, preventing
the model from retaining an action history that no longer matches the session.

### Manual end-to-end diagnostic

`examples/neurosymbolic_manual_test.pl` is the verbose human-operated test
entrypoint:

```bash
source scripts/activate_neurosymbolic.sh
TERM=dumb scryer-prolog --no-add-history -f \
  examples/neurosymbolic_manual_test.pl
```

Start with:

```prolog
?- manual_help.
?- manual_start(Session, Situation).
```

The manual example registers that session as the active interactive target.
The exact prompt forms below remain available until `manual_close/1`:

```prolog
?- press_button([noop], 50).
?- press_button([up], 50).
?- press_button([up, a], 100).
?- manual_press_button(Session, [left, b], 75, NextSituation).
```

The first two forms intentionally omit the session and successor variables for
fast human control. The third exposes both for subsequent logical queries.

`manual_start/2` boots the compiled ROM, validates all canonical schema roots,
generic and curated state access, raw entity tables, finite domain/atom
counts, PNG export, the desktop viewer, and the independent supervisor. Close
the viewer window yourself and call:

```prolog
?- manual_after_viewer_close(Session, Situation).
```

The full round-trip check installs an unconditional temporary meta-rule,
advances the real emulator, waits for the second Scryer process, and verifies
that `manual_probe` changes to `manual_confirmed` only at the controller policy
boundary:

```prolog
?- manual_check_messaging(Session, NextSituation).
?- manual_close(Session).
```

For a single automated interactive sequence that leaves the session open for
inspection, use `manual_run(Session, FinalSituation)`. Always finish with
`manual_close(Session)`; it checks that the viewer, supervisor, emulator, and
embedded Python close with zero ScryNeuro handles.

## Extending the language safely

### Add a generic schema field

No code change is needed when a new JSON scalar is added under a canonical
schema root. Validate schema v3, then query its new path with
`schema_value/3`.

### Promote a curated predicate

1. Define stable field semantics in `docs/state_schema.md`.
2. Add its signature to `zelda_language.pl`.
3. Emit its ground atom in `SchemaV3Grounder`.
4. Add a thin accessor to `zelda_schema_primitives.pl`.
5. Preserve numeric identifiers and exact `source_path`.
6. Test semantic/raw provenance, explicit unknowns, all 54 save states, and
   the real ROM.

Do not hide a game-specific RAM interpretation behind a general predicate
name. Leave uncertain values under `raw` until their meaning and range are
validated.

### Add a learned neuro-predicate

A complete copyable Python/Prolog example is provided in the
[Neuro-Symbolic Predicate Development Template](neurosymbolic_predicate_template.md).
It includes score validation, explicit `unknown`, confidence and model
provenance, immutable-situation keys, a thresholded rule, cleanup, and tests.

A future ScryNeuro-backed predicate should preserve this record shape:

```text
predicate + typed arguments + situation
+ truth distribution/confidence
+ evidence source/model revision
```

Learned evidence should use a distinct evidence tag rather than pretending to
be a schema fact. A symbolic planner can then ask whether a proposed term such
as `health_recovery_item(X)` is grounded with adequate confidence, select a
grounded implementation of `use(X)`, or backtrack to a rule involving
`find(X)`. The plan remains formal-language-first; perception and control
models supply interpretations of the chosen symbols.

## Validation commands

```bash
source scripts/activate_neurosymbolic.sh
python -m pytest -q
python -m zelda_env.validate_states
scryer-prolog tests/prolog/test_zelda_language.pl
scryer-prolog tests/prolog/test_zelda_runtime.pl
scryer-prolog \
  examples/neurosymbolic_manual_test.pl \
  tests/prolog/test_manual_prompt_controls.pl
scryer-prolog \
  examples/neurosymbolic_environment.pl \
  tests/prolog/test_prolog_environment_reference.pl
scryer-prolog tests/prolog/test_neurosymbolic_predicate_template.pl
python -m neurosymbolic.bootstrap --skip-checkout --skip-build
deactivate
```

The tests cover all 54 saved states, raw-table availability, canonical versus
alias paths, finite grounding, unknown values, invalid actions, bounded
history, repeated sessions, PNG output, real-ROM reset/step, viewer isolation,
failed-open cleanup, retained predecessor facts, timed single/multi-button
prompt control, frame-counter wraparound, and zero-handle closure.
