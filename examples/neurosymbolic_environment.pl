:- use_module('../neurosymbolic/prolog/zelda_runtime.pl').
:- use_module('../neurosymbolic/prolog/zelda_schema_primitives.pl').
:- use_module(library(serialization/json)).

/** <module> Prompt-friendly Prolog entrance for the Zelda environment.

Start from the repository root:

```
source scripts/activate_neurosymbolic.sh
TERM=dumb scryer-prolog --no-add-history -f \
  examples/neurosymbolic_environment.pl
```

See `docs/prolog_zelda_environment.md` for the complete user manual.

The high-level session is deliberately small:

```
?- start('save_states/azle.gbc.state').
?- buttons.
?- help(press_button/2).
?- set_framerate(60).
?- press_button([noop], 50).
?- press_button([up, a], 100).
?- load_policy('/path/to/run').
?- load_policy('/path/to/run', rocm, 0).
?- policy_step.
?- worker_status.
?- show.
?- ground.
?- reset.
?- close.
```

`start/2` combines the first and third calls. PyBoy and an optional JAX policy
live outside Scryer in a detached, headless Python worker. `show/0` explicitly
opens the separate viewer. Control calls import only the live facts used by the
prompt and supervisor; `ground/0` explicitly imports the complete retained
interpretation when deeper reasoning needs it.
*/

:- dynamic(zelda_environment_session/1).

%% start(+StatePath) is det.
%
% Start one headless environment at StatePath. No policy is loaded; a later
% load_policy/1 keeps automatic accelerator selection.
start(StatePath) :-
    ensure_no_environment,
    state_configuration_json(StatePath, Configuration),
    catch(
        (
            zelda_open(Configuration, Session),
            assertz(zelda_environment_session(Session)),
            zelda_reset(Session, 0, Situation),
            zelda_worker_status(Session, Worker),
            print_situation(Session, Situation),
            format("Worker=~q~n", [Worker])
        ),
        Error,
        (
            close_active_safely,
            throw(Error)
        )
    ),
    !.

%% start(+StatePath, +RunDir) is det.
%
% Start one headless environment and load RunDir with automatic accelerator
% selection.
start(StatePath, RunDir) :-
    start(StatePath),
    catch(
        load_policy(RunDir),
        Error,
        (
            close_active_safely,
            throw(Error)
        )
    ),
    !.

%% start(+StatePath, +RunDir, +Accelerator, +Device) is det.
%
% Start one headless environment and load RunDir on an explicit auto, cpu,
% cuda, or rocm device.
start(StatePath, RunDir, Accelerator, Device) :-
    start(StatePath),
    catch(
        load_policy(RunDir, Accelerator, Device),
        Error,
        (
            close_active_safely,
            throw(Error)
        )
    ),
    !.

%% load_policy(+RunDir) is det.
%
% Restore RunDir/ckpt/latest with automatic accelerator selection.
load_policy(RunDir) :-
    active_session(Session),
    zelda_load_policy(Session, RunDir, Status),
    format("Policy=~q~n", [Status]),
    !.

%% load_policy(+RunDir, +Accelerator, +Device) is det.
%
% Restore RunDir/ckpt/latest on an explicit accelerator and device.
load_policy(RunDir, Accelerator, Device) :-
    active_session(Session),
    policy_accelerator_configuration_json(
        RunDir,
        Accelerator,
        Device,
        Configuration
    ),
    zelda_load_policy_json(Session, Configuration, Status),
    format("Policy=~q~n", [Status]),
    !.

%% load_policy(+RunDir, +Checkpoint) is det.
%
% Restore an explicit checkpoint with automatic accelerator selection.
load_policy(RunDir, Checkpoint) :-
    active_session(Session),
    zelda_load_policy(Session, RunDir, Checkpoint, Status),
    format("Policy=~q~n", [Status]),
    !.

%% policy_step is det.
%
% Select and apply exactly one action from the loaded recurrent policy.
policy_step :-
    active_session(Session),
    zelda_policy_step(
        Session,
        Situation,
        Action,
        ActionName,
        Reward,
        Terminated,
        Truncated
    ),
    format(
        "Policy action=~w (~w) reward=~w done=(~w,~w)~n",
        [Action, ActionName, Reward, Terminated, Truncated]
    ),
    print_situation(Session, Situation),
    !.

%% button(?Button) is nondet.
%
% Enumerate the no-operation token and lower-case Game Boy buttons accepted by
% press_button/2.
button(noop).
button(up).
button(down).
button(left).
button(right).
button(a).
button(b).
button(start).
button(select).

%% buttons is det.
%
% Print every valid control token and its combination constraints.
buttons :-
    buttons(Buttons),
    format("Buttons=~q~n", [Buttons]),
    format(
        "noop must be alone; other subsets may be simultaneous except opposing directions.~n",
        []
    ),
    !.

%% buttons(-Buttons) is det.
%
% Return noop followed by the ordered lower-case Game Boy button atoms.
buttons(Buttons) :-
    findall(Button, button(Button), Buttons),
    !.

%% press_button(+Buttons, +DurationMs) is det.
%
% Apply noop or hold one simultaneous physical button set for 1..10000
% milliseconds of emulated time and import one live successor projection.
press_button(Buttons, DurationMs) :-
    active_session(Session),
    zelda_press_buttons(
        Session,
        Buttons,
        DurationMs,
        Situation,
        Reward,
        Terminated,
        Truncated
    ),
    format(
        "Buttons=~q duration=~wms reward=~w done=(~w,~w)~n",
        [Buttons, DurationMs, Reward, Terminated, Truncated]
    ),
    print_situation(Session, Situation),
    !.

%% set_framerate(+FramesPerSecond) is det.
%
% Limit wall-clock emulation speed. Zero restores the headless default of
% unlimited execution; positive values target that many emulated FPS.
set_framerate(FramesPerSecond) :-
    active_session(Session),
    zelda_set_framerate(Session, FramesPerSecond, Status),
    format("Framerate=~q~n", [Status]),
    !.

%% framerate(-FramesPerSecond) is det.
%
% Return zero for unlimited execution or the active positive FPS limit.
framerate(FramesPerSecond) :-
    active_session(Session),
    zelda_framerate(Session, FramesPerSecond),
    !.

%% reset is det.
%
% Reset the active worker to the saved state supplied to start/1.
reset :-
    active_session(Session),
    zelda_reset(Session, 0, Situation),
    print_situation(Session, Situation),
    !.

%% show is det.
%
% Start or update the optional process-isolated image viewer.
show :-
    active_session(Session),
    zelda_show_image(Session, Viewer),
    format("Viewer=~q~n", [Viewer]),
    !.

%% current_situation(-Situation) is semidet.
%
% Return the latest immutable situation identifier.
current_situation(Situation) :-
    active_session(Session),
    zelda_current_situation(Session, Situation).

%% worker_status is det.
%
% Print the detached worker PID, OS session ID, running state, and log path.
worker_status :-
    active_session(Session),
    zelda_worker_status(Session, Status),
    format("Worker=~q~n", [Status]),
    !.

%% ground is det.
%
% Import the complete retained interpretation for the current situation.
ground :-
    active_session(Session),
    zelda_current_situation(Session, Situation),
    zelda_ground(Session, Situation),
    format("Fully grounded situation=~w~n", [Situation]),
    !.

%% close is det.
%
% Close the active viewer, policy, PyBoy worker, and ScryNeuro handles.
close :-
    active_session(Session),
    zelda_close(Session),
    retractall(zelda_environment_session(_)),
    zelda_handle_count(Count),
    format("Closed. Live ScryNeuro handles: ~w~n", [Count]),
    !.

%% help is det.
%
% List predicates documented by help/1.
help :-
    format("Prolog Zelda environment predicates:~n", []),
    forall(
        predicate_manual(Predicate, _, _, _),
        format("  ~q~n", [Predicate])
    ),
    format(
        "Use help(Predicate/Arity), for example help(press_button/2).~n",
        []
    ),
    !.

%% help(+PredicateIndicator) is det.
%
% Print mode, determinism, description, and examples for one high-level
% predicate, following the style of SWI-Prolog's predicate reference.
help(Predicate) :-
    predicate_manual(Predicate, Mode, Description, Examples),
    !,
    format("~n~q~n  ~s~n~n~s~n", [Predicate, Mode, Description]),
    print_manual_examples(Examples).
help(Predicate) :-
    throw(error(existence_error(predicate_manual, Predicate), help/1)).

predicate_manual(
    start/1,
    "start(+StatePath) is det.",
    "Start a headless saved-state session. No policy is loaded; load_policy/1 later uses auto.",
    ["start('save_states/azle.gbc.state')."]
).
predicate_manual(
    start/2,
    "start(+StatePath, +RunDir) is det.",
    "Start a headless session and restore RunDir/ckpt/latest with automatic accelerator selection.",
    ["start('game/states/tail_cave_room2.state', 'runs/my-run')."]
).
predicate_manual(
    start/4,
    "start(+StatePath, +RunDir, +Accelerator, +Device) is det.",
    "Start a headless session and restore a policy on auto, cpu, cuda, or rocm.",
    ["start('game/states/tail_cave_room2.state', 'runs/my-run', rocm, 0)."]
).
predicate_manual(
    button/1,
    "button(?Button) is nondet.",
    "Enumerate noop, up, down, left, right, a, b, start, and select.",
    ["button(Button)."]
).
predicate_manual(
    buttons/0,
    "buttons is det.",
    "Print all valid control tokens and their combination restrictions.",
    ["buttons."]
).
predicate_manual(
    buttons/1,
    "buttons(-Buttons) is det.",
    "Return the ordered list [noop,up,down,left,right,a,b,start,select].",
    ["buttons(Buttons)."]
).
predicate_manual(
    press_button/2,
    "press_button(+Buttons, +DurationMs) is det.",
    "Apply noop or hold one simultaneous physical button set for 1..10000 ms and import its successor.",
    [
        "press_button([noop], 50).",
        "press_button([up], 50).",
        "press_button([up, a], 100)."
    ]
).
predicate_manual(
    set_framerate/1,
    "set_framerate(+FramesPerSecond) is det.",
    "Limit wall-clock emulation speed in FPS; zero restores unlimited execution.",
    [
        "set_framerate(60).",
        "set_framerate(0)."
    ]
).
predicate_manual(
    framerate/1,
    "framerate(-FramesPerSecond) is det.",
    "Return zero for unlimited execution or the active positive FPS limit.",
    ["framerate(FramesPerSecond)."]
).
predicate_manual(
    load_policy/1,
    "load_policy(+RunDir) is det.",
    "Restore RunDir/ckpt/latest with automatic accelerator selection.",
    ["load_policy('runs/my-run')."]
).
predicate_manual(
    load_policy/2,
    "load_policy(+RunDir, +Checkpoint) is det.",
    "Restore an explicit checkpoint with automatic accelerator selection.",
    ["load_policy('runs/my-run', 'ckpt/20260723T190152F038009')."]
).
predicate_manual(
    load_policy/3,
    "load_policy(+RunDir, +Accelerator, +Device) is det.",
    "Restore RunDir/ckpt/latest on auto, cpu, cuda, or rocm.",
    ["load_policy('runs/my-run', rocm, 0)."]
).
predicate_manual(
    policy_step/0,
    "policy_step is det.",
    "Select and apply exactly one action from the loaded recurrent policy.",
    ["policy_step."]
).
predicate_manual(
    reset/0,
    "reset is det.",
    "Reload the saved state supplied when the active session was started.",
    ["reset."]
).
predicate_manual(
    current_situation/1,
    "current_situation(-Situation) is semidet.",
    "Return the latest immutable situation identifier.",
    ["current_situation(Situation)."]
).
predicate_manual(
    ground/0,
    "ground is det.",
    "Import the complete retained interpretation for the current situation.",
    ["ground."]
).
predicate_manual(
    worker_status/0,
    "worker_status is det.",
    "Print the detached worker PID, OS session ID, running state, and log path.",
    ["worker_status."]
).
predicate_manual(
    show/0,
    "show is det.",
    "Start or update the optional process-isolated image viewer.",
    ["show."]
).
predicate_manual(
    close/0,
    "close is det.",
    "Close the viewer, policy, PyBoy worker, and ScryNeuro handles.",
    ["close."]
).
predicate_manual(
    help/0,
    "help is det.",
    "List every high-level predicate documented by help/1.",
    ["help."]
).
predicate_manual(
    help/1,
    "help(+PredicateIndicator) is det.",
    "Print mode, determinism, description, and examples for one predicate.",
    ["help(press_button/2)."]
).

print_manual_examples([]).
print_manual_examples([Example | Rest]) :-
    format("  ?- ~s~n", [Example]),
    print_manual_examples(Rest).

active_session(Session) :-
    zelda_environment_session(Session),
    !.
active_session(_) :-
    throw(error(existence_error(zelda_environment, active_session), _)).

ensure_no_environment :-
    ( zelda_environment_session(Session) ->
        throw(error(permission_error(open, zelda_environment, Session), _))
    ; true
    ).

close_active_safely :-
    ( retract(zelda_environment_session(Session)) ->
        catch(zelda_close(Session), _, true)
    ; true
    ).

state_configuration_json(StatePath, Json) :-
    text_chars(StatePath, StatePathChars),
    phrase(json:json_chars(pairs([
        string("state_path")-string(StatePathChars)
    ])), Json).

policy_accelerator_configuration_json(
    RunDir,
    Accelerator,
    Device,
    Json
) :-
    text_chars(RunDir, RunDirChars),
    text_chars(Accelerator, AcceleratorChars),
    device_chars(Device, DeviceChars),
    phrase(json:json_chars(pairs([
        string("run_dir")-string(RunDirChars),
        string("accelerator")-string(AcceleratorChars),
        string("device")-string(DeviceChars)
    ])), Json).

device_chars(Device, Chars) :-
    number(Device),
    !,
    number_chars(Device, Chars).
device_chars(Device, Chars) :-
    text_chars(Device, Chars).

text_chars(Value, Chars) :-
    atom(Value),
    !,
    atom_chars(Value, Chars).
text_chars(Chars, Chars).

print_situation(Session, Situation) :-
    current_room(Situation, Room),
    player_position(Situation, link, X, Y, Z),
    player_health(Situation, link, Health, Maximum),
    format(
        "Session=~w situation=~w room=~w position=(~w,~w,~w) health=~w/~w~n",
        [Session, Situation, Room, X, Y, Z, Health, Maximum]
    ).

% Backward-compatible explicit-session walkthrough predicates.
demo(Session, Situation) :-
    zelda_open("{}", Session),
    zelda_reset(Session, 0, Situation),
    zelda_show_image(Session, _).

demo_step(Session, Action, Situation) :-
    zelda_step(Session, Action, Situation, _, _, _).

demo_press_buttons(Session, Buttons, DurationMs, Situation) :-
    zelda_press_buttons(
        Session,
        Buttons,
        DurationMs,
        Situation,
        _,
        _,
        _
    ).

demo_supervised(Session, Situation) :-
    zelda_open("{}", Session),
    zelda_attach_supervisor(Session, demo, Supervisor),
    zelda_set_policy(Session, kill_enemies),
    zelda_reset(Session, 0, Situation),
    format(
        "Supervisor=~q~nActive policy=kill_enemies~n",
        [Supervisor]
    ).

demo_policy_boundary(Session, Policy) :-
    zelda_policy_boundary(Session, Policy, Interventions),
    format(
        "Active policy=~w Interventions=~q~n",
        [Policy, Interventions]
    ).

demo_close(Session) :-
    zelda_close(Session).
