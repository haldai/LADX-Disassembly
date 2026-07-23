:- use_module('../neurosymbolic/prolog/zelda_runtime.pl').
:- use_module('../neurosymbolic/prolog/zelda_schema_primitives.pl').

/** <module> Interactive neuro-symbolic Zelda environment walkthrough.

Start from the repository root:

```
VIRTUAL_ENV="$PWD/.venv" \
PATH="$PWD/.venv/bin:$PATH" \
SCRYNEURO_HOME=.vendor/scryneuro \
LD_LIBRARY_PATH=.vendor/scryneuro:/usr/lib \
scryer-prolog examples/neurosymbolic_environment.pl
```

Then run `demo(Session, Situation)`. The desktop window is independent: close
it normally and continue querying Prolog. Finish with `demo_close(Session)`.
*/

demo(Session, Situation) :-
    zelda_open("{}", Session),
    zelda_reset(Session, 0, Situation),
    player_health(Situation, link, Health, Maximum),
    current_room(Situation, Room),
    zelda_show_image(Session, Viewer),
    format(
        "Session=~w Situation=~w Room=~w Health=~w/~w~nViewer=~q~n",
        [Session, Situation, Room, Health, Maximum, Viewer]
    ).

demo_step(Session, Action, Situation) :-
    zelda_step(
        Session,
        Action,
        Situation,
        Reward,
        Terminated,
        Truncated
    ),
    player_position(Situation, link, X, Y, Z),
    format(
        "Situation=~w Position=(~w,~w,~w) Reward=~w Done=(~w,~w)~n",
        [Situation, X, Y, Z, Reward, Terminated, Truncated]
    ).

demo_press_buttons(Session, Buttons, DurationMs, Situation) :-
    zelda_press_buttons(
        Session,
        Buttons,
        DurationMs,
        Situation,
        Reward,
        Terminated,
        Truncated
    ),
    player_position(Situation, link, X, Y, Z),
    format(
        "Buttons=~q Duration=~wms Situation=~w Position=(~w,~w,~w) Reward=~w Done=(~w,~w)~n",
        [
            Buttons,
            DurationMs,
            Situation,
            X,
            Y,
            Z,
            Reward,
            Terminated,
            Truncated
        ]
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
    zelda_close(Session),
    zelda_handle_count(Count),
    format("Closed. Live ScryNeuro handles: ~w~n", [Count]).
