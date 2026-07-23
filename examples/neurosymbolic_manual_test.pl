:- use_module('../neurosymbolic/prolog/zelda_language.pl').
:- use_module('../neurosymbolic/prolog/zelda_runtime.pl').
:- use_module('../neurosymbolic/prolog/zelda_schema_primitives.pl').
:- use_module('../.vendor/scryneuro/prolog/scryer_py.pl').
:- use_module(library(lists)).
:- use_module(library(serialization/json)).

:- dynamic(manual_prompt_session/1).

/** <module> Interactive end-to-end test for the neuro-symbolic Zelda runtime.

Run from the repository root:

```
source scripts/activate_neurosymbolic.sh
TERM=dumb scryer-prolog --no-add-history -f \
  examples/neurosymbolic_manual_test.pl
```

At the prompt, start with:

```
?- manual_start(Session, Situation).
```

This boots the real ROM, starts the independent supervisor, validates state
extraction, saves and displays the current frame, and leaves the session open.
Close the image window by hand, then call `manual_after_viewer_close/2` to
verify that Prolog and PyBoy remain alive. Always finish with
`manual_close/1`.
*/

manual_help :-
    format("~s~n", ["Neuro-symbolic Zelda manual test commands:"]),
    format("  ~s~n", ["manual_start(Session, Situation)."]),
    format("      Boot ROM, attach supervisor, validate state, show image.~n", []),
    format("  ~s~n", ["manual_check_state(Session, Situation)."]),
    format("      Re-run schema, curated, raw, and logical fact checks.~n", []),
    format("  ~s~n", ["manual_step(Session, Action, NextSituation)."]),
    format("      Apply one of the 17 general discrete actions.~n", []),
    format("  ~s~n", ["press_button([up], 50)."]),
    format("  ~s~n", ["press_button([noop], 50)."]),
    format("      Press one button set for milliseconds in the active prompt session.~n", []),
    format("  ~s~n", ["press_button([up, a], 100)."]),
    format("      Press UP and A simultaneously for 100 ms; keys are case-insensitive.~n", []),
    format("  ~s~n", ["manual_press_button(Session, Buttons, DurationMs, NextSituation)."]),
    format("      Session-explicit timed button control with successor binding.~n", []),
    format("  ~s~n", ["manual_actions(Session)."]),
    format("      Print action indices, names, and controller buttons.~n", []),
    format("  ~s~n", ["manual_after_viewer_close(Session, Situation)."]),
    format("      Verify that manually closing the GUI did not stop Prolog.~n", []),
    format("  ~s~n", ["manual_check_messaging(Session, NextSituation)."]),
    format("      Prove a live supervisor message round-trip and policy switch.~n", []),
    format("  ~s~n", ["manual_run(Session, FinalSituation)."]),
    format("      Run state, ROM-step, and messaging checks; leave session open.~n", []),
    format("  ~s~n", ["manual_close(Session)."]),
    format("      Close viewer, supervisor, emulator, and embedded Python.~n", []).

manual_start(Session, Situation) :-
    zelda_open("{}", Session),
    catch(
        manual_initialize(Session, Situation),
        Error,
        (
            zelda_close(Session),
            throw(Error)
        )
    ),
    retractall(manual_prompt_session(_)),
    assertz(manual_prompt_session(Session)),
    !.

manual_initialize(Session, Situation) :-
    zelda_set_policy(Session, manual_observe),
    zelda_reset(Session, 0, Situation),
    manual_check_state(Session, Situation),
    zelda_attach_supervisor(
        Session,
        'manual-rom-check',
        SupervisorStatus
    ),
    zelda_save_image(
        Session,
        '/tmp/zelda-neurosymbolic-manual.png',
        SavedPath
    ),
    zelda_show_image(Session, ViewerStatus),
    format("~n[PASS] Compiled ROM booted and schema v3 was extracted.~n", []),
    format("Session: ~w~nSituation: ~w~n", [Session, Situation]),
    format("Supervisor: ~q~n", [SupervisorStatus]),
    format("Viewer: ~q~n", [ViewerStatus]),
    format("Frame PNG: ~w~n", [SavedPath]),
    format(
        "~nClose the image window manually, then run:~n  ~q~n",
        [manual_after_viewer_close(Session, Situation)]
    ),
    format("Finish with:~n  ~q~n", [manual_close(Session)]).

manual_run(Session, FinalSituation) :-
    manual_start(Session, _),
    catch(
        manual_check_messaging(Session, FinalSituation),
        Error,
        (
            zelda_close(Session),
            throw(Error)
        )
    ),
    format(
        "~n[PASS] Complete manual run passed. Session remains open: ~w~n",
        [Session]
    ).

manual_check_state(Session, Situation) :-
    must(zelda_state(Session, Situation, State), full_schema_json),
    must(canonical_roots_present(State), canonical_schema_roots),
    must(zelda_ground(Session, Situation), full_logical_grounding),
    must(
        schema_value(Situation, 'meta.schema_version', 3),
        schema_version
    ),
    must(
        schema_value(Situation, 'meta.backend', Backend),
        emulator_backend
    ),
    must(
        schema_value(Situation, 'meta.frame', Frame),
        emulator_frame_counter
    ),
    must(
        current_location(Situation, Location),
        current_location
    ),
    must(
        location_identity(
            Situation,
            Location,
            IsIndoor,
            MapId,
            RoomId
        ),
        location_identity
    ),
    must(current_room(Situation, Room), current_room),
    must(
        player_position(Situation, link, X, Y, Z),
        player_position
    ),
    must(
        player_health(Situation, link, HealthEighths, MaximumHearts),
        player_health
    ),
    must(room_object(Situation, Room, 0, FirstRoomObject), room_objects),
    must(first_raw_value(Situation, RawTable, RawSlot, RawValue), raw_tables),
    findall(
        Sprite,
        sprite(Situation, Sprite, _, _, true),
        EnabledSprites
    ),
    length(EnabledSprites, EnabledSpriteCount),
    findall(
        Enemy,
        (
            sprite(Situation, Enemy, _, _, true),
            sprite_category(Situation, Enemy, enemy)
        ),
        Enemies
    ),
    length(Enemies, EnemyCount),
    findall(
        Term,
        domain_term(Situation, _, Term, _),
        Domain
    ),
    length(Domain, DomainSize),
    findall(
        Predicate,
        ground_atom(Situation, Predicate, _, _, _, _, _),
        Atoms
    ),
    length(Atoms, AtomCount),
    format("~n--- Situation ~w ---~n", [Situation]),
    format("Backend/frame: ~w / ~w~n", [Backend, Frame]),
    format(
        "Location: indoor=~w map=~w room=~w term=~w~n",
        [IsIndoor, MapId, RoomId, Room]
    ),
    format("Link: x=~w y=~w z=~w~n", [X, Y, Z]),
    format(
        "Health: ~w eighth-hearts; maximum ~w full hearts~n",
        [HealthEighths, MaximumHearts]
    ),
    format(
        "Sprites: enabled=~w enemies=~w~n",
        [EnabledSpriteCount, EnemyCount]
    ),
    format("First room object: ~w~n", [FirstRoomObject]),
    format(
        "Raw sample: table=~w slot=~w value=~w~n",
        [RawTable, RawSlot, RawValue]
    ),
    format(
        "Finite logical structure: domain=~w atoms=~w~n",
        [DomainSize, AtomCount]
    ),
    format("[PASS] State extraction and logical grounding checks passed.~n", []).

manual_step(Session, Action, NextSituation) :-
    zelda_current_situation(Session, PreviousSituation),
    direct_schema_number(
        Session,
        PreviousSituation,
        'meta.frame',
        PreviousFrame
    ),
    zelda_step(
        Session,
        Action,
        NextSituation,
        Reward,
        Terminated,
        Truncated
    ),
    direct_schema_number(Session, NextSituation, 'meta.frame', NextFrame),
    must(PreviousSituation \= NextSituation, immutable_successor),
    must(PreviousFrame \= NextFrame, rom_frame_advanced),
    must(
        player_health(PreviousSituation, link, _, _),
        predecessor_retained
    ),
    manual_check_state(Session, NextSituation),
    zelda_show_image(Session, ViewerStatus),
    format(
        "[PASS] ROM step action=~w frame=~w->~w reward=~w done=(~w,~w).~n",
        [
            Action,
            PreviousFrame,
            NextFrame,
            Reward,
            Terminated,
            Truncated
        ]
    ),
    format("Viewer update: ~q~n", [ViewerStatus]).

%% press_button(+Buttons, +DurationMs)
%
% Prompt-friendly shorthand after manual_start/2. The call is synchronous only
% for its requested emulated duration; the Prolog shell remains interactive.
press_button(Buttons, DurationMs) :-
    manual_prompt_session(Session),
    manual_press_button(Session, Buttons, DurationMs, _),
    !.

manual_press_button(Session, Buttons, DurationMs, NextSituation) :-
    zelda_current_situation(Session, PreviousSituation),
    direct_schema_number(
        Session,
        PreviousSituation,
        'meta.frame',
        PreviousFrame
    ),
    zelda_press_buttons(
        Session,
        Buttons,
        DurationMs,
        NextSituation,
        Reward,
        Terminated,
        Truncated
    ),
    direct_schema_number(Session, NextSituation, 'meta.frame', NextFrame),
    must(PreviousSituation \= NextSituation, manual_control_successor),
    must(NextFrame \= PreviousFrame, manual_control_advanced_rom),
    must(
        player_position(NextSituation, link, X, Y, Z),
        manual_control_player_position
    ),
    format(
        "[PASS] buttons=~q duration_ms=~w frame=~w->~w position=(~w,~w,~w) reward=~w done=(~w,~w).~n",
        [
            Buttons,
            DurationMs,
            PreviousFrame,
            NextFrame,
            X,
            Y,
            Z,
            Reward,
            Terminated,
            Truncated
        ]
    ).

manual_actions(Session) :-
    zelda_actions(Session, list(Actions)),
    length(Actions, Count),
    format("~w available actions:~n", [Count]),
    print_actions(Actions).

manual_after_viewer_close(Session, Situation) :-
    must(
        player_health(Situation, link, Health, Maximum),
        facts_survive_viewer_close
    ),
    zelda_viewer_status(Session, ViewerStatus),
    zelda_active_policy(Session, Policy),
    format(
        "[PASS] Prolog is alive after viewer closure; health=~w/~w policy=~w.~n",
        [Health, Maximum, Policy]
    ),
    format("Viewer status: ~q~n", [ViewerStatus]).

manual_check_messaging(Session, NextSituation) :-
    manual_rule_payload(RulePayload),
    zelda_supervisor_command(
        Session,
        rule_add,
        RulePayload,
        RuleEnvelope
    ),
    zelda_set_policy(Session, manual_probe),
    zelda_current_situation(Session, PreviousSituation),
    direct_schema_number(
        Session,
        PreviousSituation,
        'meta.frame',
        PreviousFrame
    ),
    zelda_step(
        Session,
        0,
        NextSituation,
        _,
        _,
        _
    ),
    direct_schema_number(Session, NextSituation, 'meta.frame', NextFrame),
    must(PreviousSituation \= NextSituation, messaging_step_successor),
    must(PreviousFrame \= NextFrame, messaging_step_advanced_rom),
    wait_for_manual_intervention(
        Session,
        600,
        ActivePolicy,
        Interventions
    ),
    must(ActivePolicy = manual_confirmed, supervisor_policy_switch),
    must(Interventions \= [], intervention_received),
    format("Rule command envelope: ~q~n", [RuleEnvelope]),
    format("Interventions: ~q~n", [Interventions]),
    format("ROM frame advanced: ~w -> ~w~n", [PreviousFrame, NextFrame]),
    format(
        "[PASS] Second Scryer process delivered and applied policy ~w.~n",
        [ActivePolicy]
    ).

direct_schema_number(Session, Situation, Path, Value) :-
    zelda_schema_json_value(
        Session,
        Situation,
        Path,
        pairs(Pairs)
    ),
    member(string("value")-number(Value), Pairs).

wait_for_manual_intervention(
    Session,
    Attempts,
    ActivePolicy,
    Interventions
) :-
    Attempts > 0,
    zelda_policy_boundary(Session, Policy, Pending),
    ( Policy = manual_confirmed,
      Pending \= [] ->
        ActivePolicy = Policy,
        Interventions = Pending
    ; report_nonmatching_interventions(Pending),
      pause_for_supervisor,
      Remaining is Attempts - 1,
      wait_for_manual_intervention(
          Session,
          Remaining,
          ActivePolicy,
          Interventions
      )
    ).
wait_for_manual_intervention(_, 0, _, _) :-
    throw(error(manual_test_timeout(supervisor_intervention), _)).

manual_close(Session) :-
    zelda_close(Session),
    retractall(manual_prompt_session(Session)),
    zelda_handle_count(Count),
    must(Count = 0, zero_scryneuro_handles),
    format(
        "[PASS] Viewer, supervisor, emulator, and Python closed; handles=~w.~n",
        [Count]
    ).

manual_rule_payload(Json) :-
    phrase(json:json_chars(pairs([
        string("rule")-string("manual_roundtrip"),
        string("from_policy")-string("manual_probe"),
        string("event")-pairs([
            string("op")-string("always")
        ]),
        string("to_policy")-string("manual_confirmed"),
        string("priority")-number(10000),
        string("confidence")-number(1.0),
        string("provenance")-string("manual_test")
    ])), Json).

canonical_roots_present(pairs(Pairs)) :-
    json_pair(meta, Pairs, pairs(_)),
    json_pair(map, Pairs, pairs(_)),
    json_pair(sprites, Pairs, pairs(_)),
    json_pair(progress, Pairs, pairs(_)),
    json_pair(effects, Pairs, pairs(_)),
    json_pair(flags, Pairs, pairs(_)),
    json_pair(raw, Pairs, pairs(_)).

json_pair(Key, Pairs, Value) :-
    atom_chars(Key, Chars),
    member(string(Chars)-Value, Pairs).

first_raw_value(Situation, Table, Slot, Value) :-
    raw_entity_value(Situation, Table, Slot, Value),
    !.

print_actions([]).
print_actions([pairs(Pairs) | Rest]) :-
    json_pair(index, Pairs, number(Index)),
    json_pair(name, Pairs, string(Name)),
    json_pair(buttons, Pairs, list(Buttons)),
    format("  ~w: ~s ~q~n", [Index, Name, Buttons]),
    print_actions(Rest).

pause_for_supervisor :-
    py_eval("__import__('time').sleep(0.05)", Handle),
    py_free(Handle).

report_nonmatching_interventions([]).
report_nonmatching_interventions(Interventions) :-
    Interventions \= [],
    format(
        "Ignoring stale/duplicate supervisor messages while waiting: ~q~n",
        [Interventions]
    ).

must(Goal, Label) :-
    ( call(Goal) ->
        true
    ; throw(error(manual_test_failed(Label), _))
    ).
