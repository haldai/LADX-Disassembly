:- use_module('../neurosymbolic/prolog/zelda_runtime.pl').
:- use_module('../neurosymbolic/prolog/zelda_schema_primitives.pl').
:- use_module(library(serialization/json)).

/** <module> Prompt-friendly Prolog entrance for the Zelda environment.

Start from the repository root:

```
VIRTUAL_ENV="$PWD/.venv" \
PATH="$PWD/.venv/bin:$PATH" \
SCRYNEURO_HOME="$PWD/.vendor/scryneuro" \
LD_LIBRARY_PATH="$PWD/.vendor/scryneuro:/usr/lib" \
scryer-prolog examples/neurosymbolic_environment.pl
```

The high-level session is deliberately small:

```
?- start('save_states/azle.gbc.state').
?- press_button([up, a], 100).
?- load_policy('/path/to/run').
?- policy_step.
?- reset.
?- close.
```

`start/2` combines the first and third calls. The viewer runs independently,
so the Prolog prompt remains available while PyBoy is active.
*/

:- dynamic(zelda_environment_session/1).

start(StatePath) :-
    ensure_no_environment,
    state_configuration_json(StatePath, Configuration),
    catch(
        (
            zelda_open(Configuration, Session),
            assertz(zelda_environment_session(Session)),
            zelda_reset(Session, 0, Situation),
            zelda_show_image(Session, Viewer),
            print_situation(Session, Situation),
            format("Viewer=~q~n", [Viewer])
        ),
        Error,
        (
            close_active_safely,
            throw(Error)
        )
    ),
    !.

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

load_policy(RunDir) :-
    active_session(Session),
    zelda_load_policy(Session, RunDir, Status),
    format("Policy=~q~n", [Status]),
    !.

load_policy(RunDir, Checkpoint) :-
    active_session(Session),
    zelda_load_policy(Session, RunDir, Checkpoint, Status),
    format("Policy=~q~n", [Status]),
    !.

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

reset :-
    active_session(Session),
    zelda_reset(Session, 0, Situation),
    print_situation(Session, Situation),
    !.

show :-
    active_session(Session),
    zelda_show_image(Session, Viewer),
    format("Viewer=~q~n", [Viewer]),
    !.

current_situation(Situation) :-
    active_session(Session),
    zelda_current_situation(Session, Situation).

close :-
    active_session(Session),
    zelda_close(Session),
    retractall(zelda_environment_session(_)),
    zelda_handle_count(Count),
    format("Closed. Live ScryNeuro handles: ~w~n", [Count]),
    !.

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
