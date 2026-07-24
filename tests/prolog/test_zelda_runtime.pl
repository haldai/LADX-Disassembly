:- use_module('../../neurosymbolic/prolog/zelda_runtime.pl').
:- use_module('../../neurosymbolic/prolog/zelda_schema_primitives.pl').
:- use_module(library(iso_ext)).
:- use_module(library(lists)).

run :-
    zelda_open("{}", Session),
    setup_call_cleanup(
        true,
        check_session(Session),
        zelda_close(Session)
    ),
    zelda_handle_count(0),
    must(
        catch(
            (
                zelda_open("{", UnexpectedSession),
                zelda_close(UnexpectedSession),
                fail
            ),
            _,
            true
        ),
        failed_open_cleanup
    ),
    zelda_handle_count(0),
    format("~s~n", ["Real-ROM Prolog Zelda runtime test passed."]).

check_session(Session) :-
    must(zelda_reset(Session, 0, First), reset),
    must(zelda_framerate(Session, 0.0), default_unlimited_framerate),
    must(
        zelda_set_framerate(
            Session,
            120,
            pairs([
                string("framerate")-number(120.0),
                string("unlimited")-boolean(false)
            ])
        ),
        set_framerate
    ),
    must(zelda_framerate(Session, 120.0), query_framerate),
    must(
        zelda_worker_status(Session, pairs([
            string("log_path")-string(_),
            string("pid")-number(WorkerPid),
            string("running")-boolean(true),
            string("session_id")-number(WorkerPid)
        ])),
        detached_worker
    ),
    must(zelda_policy_status(Session, pairs([
        string("loaded")-boolean(false)
    ])), unloaded_policy_status),
    must(zelda_set_policy(Session, kill_enemies), set_policy),
    intervention_message(First, Intervention),
    must(
        zelda_apply_intervention(
            Session,
            Intervention,
            intervention(message_test, applied, open_chest, enemies_cleared)
        ),
        apply_intervention
    ),
    must(zelda_active_policy(Session, open_chest), policy_switched),
    must(
        zelda_apply_intervention(
            Session,
            Intervention,
            intervention(message_test, duplicate, none, none)
        ),
        duplicate_intervention_idempotent
    ),
    must(player_health(First, link, Current, Maximum), player_health),
    must(Current >= 0, current_health_nonnegative),
    must(Maximum >= 0, maximum_hearts_nonnegative),
    must(current_room(First, _), current_room),
    must(zelda_state(Session, First, pairs(_)), full_state),
    must(zelda_schema_json_value(
        Session,
        First,
        'sprites.player.health.current',
        pairs(_)
    ), direct_schema),
    must(zelda_actions(Session, list(Actions)), actions),
    must(length(Actions, 17), action_count),
    must(
        zelda_save_image(Session, '/tmp/zelda-neurosymbolic-test.png', _),
        save_image
    ),
    must(zelda_show_image(Session, pairs(_)), show_image),
    must(zelda_close_image(Session, pairs(_)), close_image),
    must(player_health(First, link, Current, Maximum), viewer_close_isolated),
    must(zelda_step(Session, 0, Second, _, false, false), step),
    must(First \= Second, distinct_situations),
    must(player_health(First, link, Current, Maximum), old_situation_retained),
    must(player_health(Second, link, _, _), successor_situation),
    must(
        zelda_press_buttons(
            Session,
            [noop],
            50,
            NoopSituation,
            0.0,
            false,
            false
        ),
        timed_noop
    ),
    must(Second \= NoopSituation, timed_noop_successor),
    must(player_health(NoopSituation, link, _, _), timed_noop_grounded),
    must(
        zelda_press_buttons(
            Session,
            [up, a],
            100,
            Third,
            0.0,
            false,
            false
        ),
        timed_combination
    ),
    must(NoopSituation \= Third, timed_combination_successor),
    must(player_health(Third, link, _, _), timed_combination_grounded),
    must(
        catch(
            (
                zelda_press_buttons(
                    Session,
                    [up, down],
                    50,
                    _,
                    _,
                    _,
                    _
                ),
                fail
            ),
            _,
            true
        ),
        opposing_directions_rejected
    ),
    must(zelda_current_situation(Session, Third), rejected_control_is_atomic),
    must(
        zelda_attach_supervisor(
            Session,
            'runtime-prolog-smoke',
            pairs(_)
        ),
        attach_supervisor
    ),
    must(zelda_policy_boundary(Session, open_chest, []), empty_policy_boundary),
    must(zelda_detach_supervisor(Session), detach_supervisor).

must(Goal, Label) :-
    ( call(Goal) ->
        true
    ; throw(error(test_failed(Label), _))
    ).

intervention_message(Situation, pairs([
    string("message_id")-string("message_test"),
    string("kind")-string("intervention"),
    string("payload")-pairs([
        string("requested_policy")-string("open_chest"),
        string("rule")-string("enemies_cleared"),
        string("situation")-string(SituationChars)
    ])
])) :-
    atom_chars(Situation, SituationChars).

:- initialization(run).
