# Prolog Zelda Environment Manual

This manual covers the prompt-oriented Zelda environment in
`examples/neurosymbolic_environment.pl`. It is the shortest supported path for
loading a saved state, controlling Link, inspecting logical state, and running
a Dreamer policy from Scryer Prolog.

For SWI-style mode, determinism, examples, and the lower-level predicate
catalogue, see the
[Prolog Zelda Predicate Reference](prolog_predicate_reference.md).
For a copyable learned-predicate example, see the
[Neuro-Symbolic Predicate Development Template](neurosymbolic_predicate_template.md).
For the complete low-level API and formal grounding model, see
[neurosymbolic_interface.md](neurosymbolic_interface.md).

## Process model

A session uses separate operating-system processes:

```text
Scryer Prolog controller
  |
  | dedicated JSON request/reply pipes
  v
detached Python worker
  |- PyBoy (headless)
  |- retained schema/logic snapshots
  `- optional JAX/Dreamer policy

optional viewer process, launched only by show/0
```

Scryer embeds only the small message client. The Python worker owns PyBoy and
the policy. Starting a session is headless and does not open a window.

## One-time setup

From the repository root, create and populate the project environment if it
does not already exist:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m neurosymbolic.bootstrap
```

For an AMD machine that will load JAX policies, install the ROCm profile:

```bash
.venv/bin/python \
  -m training.dreamerv3_tail_cave_r2.bootstrap \
  --accelerator rocm
```

ROCm also requires working `/dev/kfd` and `/dev/dri/renderD*` permissions. See
the [ROCm setup section](training.md#rocm-714-on-ryzen-ai-max-395) for the
system requirements.

## Launch Scryer

Always launch from the repository root:

```bash
source scripts/activate_neurosymbolic.sh
TERM=dumb scryer-prolog --no-add-history -f \
  examples/neurosymbolic_environment.pl
```

The activation helper configures the existing `.venv`, ScryNeuro, and native
library search path. Its wrapped `deactivate` restores the exact previous
environment.

Keep `TERM=dumb` on the Scryer command. Some terminals do not answer Scryer's
enhanced line editor cursor query; in that case a completed Zelda command can
appear stuck at `repl/0`. Plain terminal mode avoids that terminal handshake.

## First session

Load a saved state:

```prolog
?- start('game/states/tail_cave_room2.state').
```

Paths may be absolute or relative to the repository root. Any preserved state
under `save_states/` can also be used:

```prolog
?- start('save_states/azle.gbc.state').
```

`start/1` performs four operations:

1. launches a detached Python worker;
2. constructs the headless PyBoy environment;
3. loads and resets to the requested state;
4. imports a small live logical projection.

It prints the session and situation identifiers, room, Link position, health,
and worker status. A successful worker has `running=true`, and its
`session_id` equals its `pid`.

Only one high-level session may be active in this prompt. Call `close.` before
starting another.

## High-level command reference

| Command | Effect |
| --- | --- |
| `start(StatePath).` | Start a headless environment at a saved state. |
| `start(StatePath, RunDir).` | Start the environment and load the latest policy checkpoint. |
| `start(StatePath, RunDir, Accelerator, Device).` | Start and load a policy on an explicit CPU/CUDA/ROCm device. |
| `button(Button).` | Enumerate `noop` and canonical button atoms on backtracking. |
| `buttons.` | Print all control tokens and combination restrictions. |
| `buttons(Buttons).` | Return the ordered control-token list. |
| `press_button(Buttons, DurationMs).` | Apply one simultaneous button set and return its successor. |
| `set_framerate(FramesPerSecond).` | Set the wall-clock emulation limit; zero means unlimited. |
| `framerate(FramesPerSecond).` | Query the active limit; zero means unlimited. |
| `load_policy(RunDir).` | Load the checkpoint selected by `RunDir/ckpt/latest`. |
| `load_policy(RunDir, Checkpoint).` | Load a specific checkpoint directory. |
| `load_policy(RunDir, Accelerator, Device).` | Load the latest checkpoint on an explicit backend/device. |
| `policy_step.` | Ask the loaded policy for one action and apply it. |
| `reset.` | Reload the session's original saved state. |
| `current_situation(Situation).` | Bind the latest immutable situation identifier. |
| `ground.` | Import the complete interpretation for the current situation. |
| `worker_status.` | Print worker PID, OS session, running state, and log path. |
| `show.` | Open or refresh the optional detached viewer. |
| `close.` | Close viewer, policy, PyBoy, worker, and ScryNeuro handles. |
| `help.` | List documented high-level predicates. |
| `help(Predicate/Arity).` | Print the prompt manual for one predicate. |

## Manual controls

Control names are case-insensitive:

```prolog
?- press_button([noop], 50).
?- press_button([up], 50).
?- press_button([up, a], 100).
?- press_button([left, b], 1000).
?- press_button([start], 50).
```

Supported control tokens are:

```text
noop up down left right a b start select
```

`noop` is the explicit no-operation action. It advances the requested emulated
time while pressing no physical Game Boy button. It must appear alone;
`press_button([], DurationMs)` is the equivalent lower-level empty-set form.

They are also discoverable directly at the prompt:

```prolog
?- button(Button).
?- buttons.
?- buttons(Buttons).
?- help(press_button/2).
```

Every list is one simultaneous set. Thus `[up, a]` holds UP and A together; it
is not a sequence of two actions. `noop` combined with any physical button,
unknown buttons, and contradictory directions such as `[up, down]` or
`[left, right]` fail before PyBoy advances.

The duration must be from 1 through 10,000 milliseconds. It denotes emulated
button-hold time. PyBoy advances the smallest covering number of 60 Hz frames.
The default `set_framerate(0)` runs those frames as fast as possible; a positive
limit paces them against wall-clock time. All buttons are released in a cleanup
boundary.

Each successful call creates exactly one immutable successor and prints its
reward, termination flags, room, position, and health.

## Framerate control

The detached worker starts in unlimited mode, matching the previous headless
behavior:

```prolog
?- framerate(FPS).
   FPS = 0.0.
```

Set a positive emulated-frames-per-second limit when real-time or slow-motion
pacing is useful:

```prolog
?- set_framerate(60).  % approximately real time
?- set_framerate(30).  % approximately half speed
?- set_framerate(120). % approximately double speed
?- set_framerate(0).   % unlimited again
```

The limit applies to later `press_button/2`, `policy_step/0`, and low-level
steps, persists across `reset/0`, and changes only wall-clock pacing. The Game
Boy still advances at its fixed 60 emulated frames per second, so button
durations, frame counts, logical situations, rewards, and policy `frame_skip`
remain unchanged. This setting also does not change the detached viewer's poll
interval.

## Viewer

Startup is headless. Open the current frame only when needed:

```prolog
?- show.
```

The viewer is a separate process that polls an atomically replaced PNG. Closing
its window does not close PyBoy or Scryer. Calling `show.` again after closing
the window launches a new viewer.

The viewer is not the PyBoy emulator window: PyBoy itself uses
`window="null"`.

## Logical state and `ground/0`

Reset and control calls automatically import the low-latency facts needed by
the prompt and built-in supervisor:

- current room and location;
- Link identity, position, health, and direction;
- sprites and sprite categories.

These queries work immediately:

```prolog
?- current_situation(S),
   current_room(S, Room),
   player_position(S, link, X, Y, Z),
   player_health(S, link, Health, Maximum).
```

The automatic projection is intentionally small. Importing all generic and raw
facts after every button press previously made Prolog much slower than PyBoy.
For room grids, inventory, progress, effects, flags, action facts, generic
schema paths, or raw tables, explicitly ground the current situation:

```prolog
?- current_situation(S), ground.
?- inventory_item(S, link, Slot, Item, ItemId).
?- progress_value(S, Path, Value).
?- schema_value(S, 'progress.currency.rupees', Rupees).
?- raw_entity_value(S, Table, Index, RawValue).
```

`ground.` imports the complete retained interpretation and may take
significantly longer than a control call. Use it at a deliberate reasoning or
debugging boundary, not after every action.

For a single schema field, the low-level
`zelda_schema_json_value/4` predicate can query the worker without importing
the complete interpretation. See the interface guide for that API.

## Loading an RL policy

Load the checkpoint referenced by a run:

```prolog
?- load_policy('runs/my-run').
?- policy_step.
```

`load_policy/1` uses `auto` accelerator selection. Select the backend explicitly
from Prolog with:

```prolog
?- load_policy('runs/my-run', cpu, 0).
?- load_policy('runs/my-run', cuda, 0).
?- load_policy('runs/my-run', rocm, 0).
```

The backend atoms are `auto`, `cpu`, `cuda`, and `rocm`. The device may be an
integer such as `0` or a quoted selector such as `'0'`.

Choose the backend before the first policy load. JAX backend initialization is
process-global; to change from CPU to ROCm/CUDA, or between vendor backends,
close the current session and start a new worker with the new selection. The
requested profile must already be installed in `.venv`; on an AMD-only setup,
`rocm` and `cpu` are usable while `cuda` is expected to fail validation.

Or start the saved state and policy together:

```prolog
?- start(
     'game/states/tail_cave_room2.state',
     'runs/my-run'
   ).
```

The combined explicit-backend form is:

```prolog
?- start(
     'game/states/tail_cave_room2.state',
     'runs/my-run',
     rocm,
     0
   ).
```

To choose an explicit checkpoint:

```prolog
?- load_policy(
     'runs/my-run',
     'ckpt/20260723T190152F038009'
   ).
```

Policy loading reads the run configuration and metadata, validates the
recorded observation/action contract, restores the checkpoint, and selects the
accelerator. The Python worker inherits the activated ROCm/JAX environment.
`load_policy/1` may take time while JAX initializes or compiles; diagnostics go
to the worker log rather than the Prolog reply channel.

`policy_step.` prints the policy index and stable action name, then applies the
mapped button set to the existing PyBoy session. A manual button call or direct
discrete step resets recurrent policy carry so the next policy decision cannot
reuse an invalid action history.

For uncommon overrides, the low-level
`zelda_load_policy_json/3` accepts `run_dir`, `checkpoint`, `accelerator`,
`device`, `input_mode`, and `dreamer_root`:

```prolog
?- active_session(S),
   zelda_load_policy_json(
     S,
     '{"run_dir":"runs/my-run","accelerator":"rocm","device":"0"}',
     Status
   ).
```

## Shutdown and crash cleanup

The normal shutdown is:

```prolog
?- close.
```

It should report:

```text
Closed. Live ScryNeuro handles: 0
```

If the controller exits before `close.`—for example with `halt.`, terminal EOF,
or process termination—the inherited request pipe closes. The worker treats
EOF as shutdown, closes the viewer, policy, and PyBoy in its cleanup boundary,
then exits. This controller-exit path is covered by an automated abrupt-client
test and a real Scryer host test.

After leaving Scryer, restore the shell environment:

```bash
deactivate
```

## Diagnostics

### No window appears

That is expected. `start/1` is headless. Run:

```prolog
?- show.
```

### The next prompt appears stuck

If Ctrl-C reports `error('$interrupt_thrown', repl/0)`, the terminal line
editor—not PyBoy—is waiting for a cursor response. Restart Scryer with the
documented `TERM=dumb ... --no-add-history -f` command.

### Inspect the worker

```prolog
?- worker_status.
```

The returned `log_path` is under ignored
`.runtime/neurosymbolic/environment-workers/`. Inspect it from another shell:

```bash
tail -n 100 .runtime/neurosymbolic/environment-workers/worker-*.log
```

JAX device selection, checkpoint restoration, warnings, and Python tracebacks
are written there.

### CPU usage or temperature is high

The idle controller and worker block on message pipes; they do not run an
emulator loop. Measure current CPU rather than the process lifetime average:

```bash
pidstat -p <scryer-pid>,<worker-pid> 1 5
sensors
```

Short CPU bursts are expected during reset, emulated frame advancement, full
grounding, JAX initialization, and policy compilation. Sustained idle usage is
not expected. The optional viewer performs only a low-rate file poll.

### Worker exited

The Prolog error includes the worker log path. Common causes are:

- missing or unreadable ROM, symbol, or state paths;
- a checkpoint that is absent or incompatible with the run metadata;
- an unavailable requested JAX backend;
- missing ROCm device permissions;
- another real-ROM process racing PyBoy's cartridge-RAM sidecar.

Avoid running the real-ROM save-state suite and an interactive session
concurrently against the same ROM path.

### An active session already exists

Close it before starting another:

```prolog
?- close.
?- start('save_states/azle.gbc.state').
```

## Verbose end-to-end diagnostic

For schema/raw validation, viewer-isolation checks, timed combinations, and the
independent supervisory Scryer round trip, use:

```bash
source scripts/activate_neurosymbolic.sh
TERM=dumb scryer-prolog --no-add-history -f \
  examples/neurosymbolic_manual_test.pl
```

Then:

```prolog
?- manual_help.
?- manual_start(Session, Situation).
```

Always finish that diagnostic with:

```prolog
?- manual_close(Session).
```
