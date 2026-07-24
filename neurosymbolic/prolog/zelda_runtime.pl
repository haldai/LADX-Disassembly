:- module(zelda_runtime, [
    zelda_open/2,
    zelda_reset/3,
    zelda_step/6,
    zelda_press_buttons/7,
    zelda_set_framerate/3,
    zelda_framerate/2,
    zelda_load_policy/3,
    zelda_load_policy/4,
    zelda_load_policy_json/3,
    zelda_policy_status/2,
    zelda_policy_step/7,
    zelda_state/3,
    zelda_state_json/3,
    zelda_ground/2,
    zelda_schema_json_value/4,
    zelda_actions/2,
    zelda_save_image/3,
    zelda_show_image/2,
    zelda_viewer_status/2,
    zelda_worker_status/2,
    zelda_close_image/2,
    zelda_current_situation/2,
    zelda_attach_supervisor/3,
    zelda_attach_supervisor/4,
    zelda_supervisor_status/2,
    zelda_supervisor_command/4,
    zelda_set_policy/2,
    zelda_active_policy/2,
    zelda_policy_boundary/3,
    zelda_apply_intervention/3,
    zelda_detach_supervisor/1,
    supervisor_projection_predicate/1,
    zelda_handle_count/1,
    zelda_close/1
]).

/** <module> Impure ScryNeuro lifecycle for the Zelda environment.

All emulator and viewer predicates in this module are deterministic side
effects.  A call steps the emulator at most once; Prolog backtracking never
rewinds or repeats that step.  Pure reasoning should happen afterward over the
immutable facts imported by `zelda_language`.
*/

:- use_module('../../.vendor/scryneuro/prolog/scryer_py.pl').
:- use_module('zelda_language.pl').
:- use_module('zelda_schema_primitives.pl').
:- use_module('zelda_messaging.pl').
:- use_module(library(iso_ext)).
:- use_module(library(lists)).
:- use_module(library(serialization/json)).

:- dynamic(zelda_session/2).
:- dynamic(zelda_session_situation/2).
:- dynamic(zelda_current_situation/2).
:- dynamic(zelda_active_policy/2).
:- dynamic(processed_intervention/2).
:- dynamic(supervisor_delivery_error/2).
:- dynamic(supervisor_projection_predicate/1).
:- dynamic(zelda_python_initialized/0).
:- dynamic(session_counter/1).

session_counter(0).

% Compact live projection for asynchronous qualitative reasoning. Complete
% retained interpretations remain in the detached environment worker and are
% imported only by zelda_ground/2.
supervisor_projection_predicate(current_room).
supervisor_projection_predicate(current_location).
supervisor_projection_predicate(location_identity).
supervisor_projection_predicate(player).
supervisor_projection_predicate(player_position).
supervisor_projection_predicate(player_health).
supervisor_projection_predicate(player_direction).
supervisor_projection_predicate(sprite).
supervisor_projection_predicate(sprite_category).

%% zelda_open(+ConfigurationJson, -Session)
%
% Boot a general schema-v3 Zelda environment. ConfigurationJson is a JSON
% object accepted by Python's ZeldaBridgeConfig. The empty string selects the
% checked-in ROM, symbols, and default saved state.
zelda_open(ConfigurationJson, Session) :-
    text_chars(ConfigurationJson, ConfigChars),
    py_init,
    ( zelda_python_initialized ->
        true
    ; assertz(zelda_python_initialized)
    ),
    catch(
        create_interface(ConfigChars, Object),
        Error,
        (
            finalize_if_unused,
            throw(Error)
        )
    ),
    fresh_session(Session),
    assertz(zelda_session(Session, Object)),
    assertz(zelda_active_policy(Session, idle)),
    !.

create_interface(ConfigChars, Object) :-
    py_import("neurosymbolic.messaging", Module),
    with_py(Module, (
        py_getattr(Module, "EnvironmentProcess", Class),
        with_py(Class, (
            py_from_str(ConfigChars, Config),
            with_py(Config, py_invoke(Class, Config, Object))
        ))
    )).

%% zelda_reset(+Session, +Seed, -Situation)
%
% Reset, snapshot, import the live projection, and select a new immutable
% situation. Use zelda_ground/2 for the complete retained interpretation.
zelda_reset(Session, Seed, Situation) :-
    session_object(Session, Object),
    py_from_int(Seed, SeedHandle),
    with_py(SeedHandle, python_json_call1(
        Object,
        "reset_json",
        SeedHandle,
        Metadata
    )),
    metadata_situation(Metadata, Situation),
    ground_control_interpretation(Session, Situation, Interpretation),
    retractall(zelda_current_situation(Session, _)),
    assertz(zelda_current_situation(Session, Situation)),
    publish_situation_safely(
        Session,
        Situation,
        none,
        reset,
        Interpretation
    ),
    !.

%% zelda_step(+Session, +Action, -Situation, -Reward, -Terminated, -Truncated)
%
% Apply one discrete action exactly once and import its live successor
% projection.
zelda_step(Session, Action, Situation, Reward, Terminated, Truncated) :-
    session_object(Session, Object),
    ( zelda_current_situation(Session, PreviousSituation) ->
        true
    ; PreviousSituation = none
    ),
    py_from_int(Action, ActionHandle),
    with_py(ActionHandle, python_json_call1(
        Object,
        "step_json",
        ActionHandle,
        Metadata
    )),
    metadata_situation(Metadata, Situation),
    json_field(reward, Metadata, number(Reward)),
    json_field(terminated, Metadata, boolean(Terminated)),
    json_field(truncated, Metadata, boolean(Truncated)),
    ground_control_interpretation(Session, Situation, Interpretation),
    retractall(zelda_current_situation(Session, _)),
    assertz(zelda_current_situation(Session, Situation)),
    publish_situation_safely(
        Session,
        Situation,
        PreviousSituation,
        step,
        Interpretation
    ),
    !.

%% zelda_press_buttons(+Session, +Buttons, +DurationMs, -Situation, -Reward, -Terminated, -Truncated)
%
% Press one simultaneous set of lower- or upper-case Game Boy button atoms
% for 1..10000 milliseconds. The Python bridge advances the corresponding
% emulated 60 Hz frame count, releases every button, and imports the live
% successor projection.
% Unlike zelda_step/6, this is an interactive control sequence rather than a
% learned discrete-policy action.
zelda_press_buttons(
    Session,
    Buttons,
    DurationMs,
    Situation,
    Reward,
    Terminated,
    Truncated
) :-
    session_object(Session, Object),
    buttons_json(Buttons, ButtonsJson),
    ( zelda_current_situation(Session, PreviousSituation) ->
        true
    ; PreviousSituation = none
    ),
    text_chars(ButtonsJson, ButtonChars),
    py_from_str(ButtonChars, ButtonHandle),
    with_py(ButtonHandle, (
        py_from_int(DurationMs, DurationHandle),
        with_py(DurationHandle, python_json_call2(
            Object,
            "press_buttons_json",
            ButtonHandle,
            DurationHandle,
            Metadata
        ))
    )),
    metadata_situation(Metadata, Situation),
    json_field(reward, Metadata, number(Reward)),
    json_field(terminated, Metadata, boolean(Terminated)),
    json_field(truncated, Metadata, boolean(Truncated)),
    ground_control_interpretation(Session, Situation, Interpretation),
    retractall(zelda_current_situation(Session, _)),
    assertz(zelda_current_situation(Session, Situation)),
    publish_situation_safely(
        Session,
        Situation,
        PreviousSituation,
        manual_control,
        Interpretation
    ),
    !.

%% zelda_set_framerate(+Session, +FramesPerSecond, -Status)
%
% Limit PyBoy's wall-clock emulation rate. Zero selects unlimited execution;
% a positive number targets that many emulated frames per wall-clock second.
zelda_set_framerate(Session, FramesPerSecond, Status) :-
    framerate_target(FramesPerSecond, Target),
    session_object(Session, Object),
    py_from_float(Target, TargetHandle),
    with_py(TargetHandle, python_json_call1(
        Object,
        "set_framerate_json",
        TargetHandle,
        Status
    )),
    !.

%% zelda_framerate(+Session, -FramesPerSecond)
%
% Return zero for unlimited execution or the active positive FPS limit.
zelda_framerate(Session, FramesPerSecond) :-
    session_object(Session, Object),
    python_json_call0(Object, "framerate_json", Status),
    json_field(framerate, Status, number(FramesPerSecond)),
    !.

framerate_target(FramesPerSecond, Target) :-
    ( number(FramesPerSecond) ->
        true
    ; throw(error(type_error(number, FramesPerSecond), zelda_set_framerate/3))
    ),
    ( FramesPerSecond >= 0 ->
        Target is FramesPerSecond * 1.0
    ; throw(error(
        domain_error(not_less_than_zero, FramesPerSecond),
        zelda_set_framerate/3
      ))
    ).

%% zelda_load_policy(+Session, +RunDir, -Status)
%
% Restore the checkpoint named by RunDir/ckpt/latest using automatic backend
% selection. The policy controls this session's existing emulator.
zelda_load_policy(Session, RunDir, Status) :-
    policy_config_json(RunDir, none, ConfigJson),
    zelda_load_policy_json(Session, ConfigJson, Status).

%% zelda_load_policy(+Session, +RunDir, +Checkpoint, -Status)
%
% Restore an explicit checkpoint directory. A relative checkpoint is resolved
% from RunDir.
zelda_load_policy(Session, RunDir, Checkpoint, Status) :-
    policy_config_json(RunDir, Checkpoint, ConfigJson),
    zelda_load_policy_json(Session, ConfigJson, Status).

%% zelda_load_policy_json(+Session, +ConfigurationJson, -Status)
%
% Advanced entrypoint accepting run_dir, checkpoint, accelerator, device,
% input_mode, and dreamer_root fields.
zelda_load_policy_json(Session, ConfigurationJson, Status) :-
    session_object(Session, Object),
    text_chars(ConfigurationJson, ConfigChars),
    py_from_str(ConfigChars, ConfigHandle),
    with_py(ConfigHandle, python_json_call1(
        Object,
        "load_policy_json",
        ConfigHandle,
        Status
    )),
    zelda_set_policy(Session, dreamer),
    !.

zelda_policy_status(Session, Status) :-
    session_object(Session, Object),
    python_json_call0(Object, "policy_status_json", Status),
    !.

%% zelda_policy_step(+Session, -Situation, -Action, -ActionName, -Reward, -Terminated, -Truncated)
%
% Ask the loaded recurrent policy for one action, apply it exactly once, and
% import the resulting immutable situation's live projection.
zelda_policy_step(
    Session,
    Situation,
    Action,
    ActionName,
    Reward,
    Terminated,
    Truncated
) :-
    session_object(Session, Object),
    ( zelda_current_situation(Session, PreviousSituation) ->
        true
    ; PreviousSituation = none
    ),
    python_json_call0(Object, "policy_step_json", Metadata),
    metadata_situation(Metadata, Situation),
    json_field(policy_action, Metadata, number(Action)),
    json_field(policy_action_name, Metadata, string(ActionNameChars)),
    atom_chars(ActionName, ActionNameChars),
    json_field(reward, Metadata, number(Reward)),
    json_field(terminated, Metadata, boolean(Terminated)),
    json_field(truncated, Metadata, boolean(Truncated)),
    ground_control_interpretation(Session, Situation, Interpretation),
    retractall(zelda_current_situation(Session, _)),
    assertz(zelda_current_situation(Session, Situation)),
    publish_situation_safely(
        Session,
        Situation,
        PreviousSituation,
        policy_step,
        Interpretation
    ),
    !.

%% zelda_ground(+Session, +Situation)
%
% Fetch and import the finite Tarski interpretation for a retained snapshot.
zelda_ground(Session, Situation) :-
    ground_interpretation(Session, Situation, _),
    !.

ground_interpretation(Session, Situation, Interpretation) :-
    session_object(Session, Object),
    atom_chars(Situation, SituationChars),
    py_from_str(SituationChars, SituationHandle),
    with_py(SituationHandle, python_json_call1(
        Object,
        "interpretation_json",
        SituationHandle,
        Interpretation
    )),
    import_interpretation(Interpretation, Situation),
    ( zelda_session_situation(Session, Situation) ->
        true
    ; assertz(zelda_session_situation(Session, Situation))
    ).

ground_control_interpretation(Session, Situation, Interpretation) :-
    session_object(Session, Object),
    atom_chars(Situation, SituationChars),
    py_from_str(SituationChars, SituationHandle),
    with_py(SituationHandle, python_json_call1(
        Object,
        "control_interpretation_json",
        SituationHandle,
        Interpretation
    )),
    import_interpretation(Interpretation, Situation),
    ( zelda_session_situation(Session, Situation) ->
        true
    ; assertz(zelda_session_situation(Session, Situation))
    ).

%% zelda_state(+Session, +Situation, -JsonValue)
%
% Return the complete canonical schema-v3 tree as Scryer's JSON value terms.
zelda_state(Session, Situation, State) :-
    zelda_state_json(Session, Situation, Json),
    json_to_value(Json, State),
    !.

zelda_state_json(Session, Situation, Json) :-
    session_object(Session, Object),
    atom_chars(Situation, SituationChars),
    py_from_str(SituationChars, SituationHandle),
    with_py(SituationHandle, python_string_call1(
        Object,
        "state_json",
        SituationHandle,
        Json
    )),
    !.

%% zelda_schema_json_value(+Session, +Situation, +Path, -JsonValue)
%
% Direct generic access through Python. For repeated logical queries prefer
% the already imported `zelda_schema_primitives:schema_value/3`.
zelda_schema_json_value(Session, Situation, Path, Value) :-
    session_object(Session, Object),
    atom_chars(Situation, SituationChars),
    text_chars(Path, PathChars),
    py_from_str(PathChars, PathHandle),
    with_py(PathHandle, (
        py_from_str(SituationChars, SituationHandle),
        with_py(SituationHandle, (
            py_call(
                Object,
                "schema_value_json",
                PathHandle,
                SituationHandle,
                Result
            ),
            with_py(Result, (
                py_to_str(Result, Json),
                json_to_value(Json, Value)
            ))
        ))
    )),
    !.

zelda_actions(Session, Actions) :-
    session_object(Session, Object),
    python_json_call0(Object, "actions_json", Actions),
    !.

zelda_save_image(Session, Path, SavedPath) :-
    session_object(Session, Object),
    text_chars(Path, PathChars),
    py_from_str(PathChars, PathHandle),
    with_py(PathHandle, (
        py_call(Object, "save_frame", PathHandle, Result),
        with_py(Result, py_to_str(Result, SavedChars))
    )),
    atom_chars(SavedPath, SavedChars),
    !.

%% zelda_show_image(+Session, -Status)
%
% Launch or update the isolated desktop viewer. Closing that window only ends
% its subprocess; this session and the Scryer interactive shell remain alive.
zelda_show_image(Session, Status) :-
    session_object(Session, Object),
    python_json_call0(Object, "show_frame_json", Status),
    !.

zelda_viewer_status(Session, Status) :-
    session_object(Session, Object),
    python_json_call0(Object, "viewer_status_json", Status),
    !.

zelda_worker_status(Session, Status) :-
    session_object(Session, Object),
    python_json_call0(Object, "worker_status_json", Status),
    !.

zelda_close_image(Session, Status) :-
    session_object(Session, Object),
    python_json_call0(Object, "close_viewer_json", Status),
    !.

%% zelda_attach_supervisor(+Session, +Channel, -Status)
%
% Start the independent supervisory Scryer process using the ignored default
% mailbox root.
zelda_attach_supervisor(Session, Channel, Status) :-
    zelda_attach_supervisor(
        Session,
        '.runtime/neurosymbolic',
        Channel,
        Status
    ).

zelda_attach_supervisor(Session, Root, Channel, Status) :-
    session_object(Session, _),
    controller_channel_open(Session, Root, Channel, StatusJson),
    json_to_value(StatusJson, Status),
    !.

zelda_supervisor_status(Session, Status) :-
    controller_channel_status(Session, StatusJson),
    json_to_value(StatusJson, Status),
    !.

zelda_supervisor_command(Session, Kind, PayloadJson, Envelope) :-
    session_object(Session, _),
    controller_channel_send(
        Session,
        Kind,
        PayloadJson,
        '',
        EnvelopeJson
    ),
    json_to_value(EnvelopeJson, Envelope),
    !.

zelda_set_policy(Session, Policy) :-
    session_object(Session, _),
    atom(Policy),
    retractall(zelda_active_policy(Session, _)),
    assertz(zelda_active_policy(Session, Policy)),
    !.

%% zelda_policy_boundary(+Session, -ActivePolicy, -Interventions)
%
% Poll and apply supervisor requests at one explicit safe policy boundary.
zelda_policy_boundary(Session, ActivePolicy, Interventions) :-
    session_object(Session, _),
    ( controller_channel_attached(Session) ->
        controller_channel_claim(Session, MessagesJson),
        json_to_value(MessagesJson, list(Messages)),
        catch(
            process_controller_messages(
                Session,
                Messages,
                Interventions,
                Receipts
            ),
            Error,
            (
                messages_receipts(Messages, FailedReceipts),
                receipts_json(FailedReceipts, FailedJson),
                controller_channel_release(Session, FailedJson),
                throw(Error)
            )
        ),
        receipts_json(Receipts, ReceiptsJson),
        controller_channel_ack(Session, ReceiptsJson)
    ; Interventions = []
    ),
    zelda_active_policy(Session, ActivePolicy),
    !.

zelda_apply_intervention(Session, Message, Result) :-
    session_object(Session, _),
    process_controller_message(Session, Message, Result),
    !.

zelda_detach_supervisor(Session) :-
    ( controller_channel_attached(Session) ->
        controller_channel_close(Session)
    ; true
    ),
    retractall(processed_intervention(Session, _)),
    retractall(supervisor_delivery_error(Session, _)),
    !.

zelda_handle_count(Count) :-
    ( zelda_python_initialized ->
        py_handle_count(Count)
    ; Count = 0
    ).

%% zelda_close(+Session)
%
% Close only this environment and its viewer. The last close finalizes embedded
% Python after every retained ScryNeuro handle has been released.
zelda_close(Session) :-
    retract(zelda_session(Session, Object)),
    zelda_detach_supervisor(Session),
    retractall(zelda_current_situation(Session, _)),
    retractall(zelda_active_policy(Session, _)),
    findall(
        Situation,
        retract(zelda_session_situation(Session, Situation)),
        Situations
    ),
    forget_situations(Situations),
    catch(
        setup_call_cleanup(
            true,
            (
                py_call(Object, "close", Result),
                with_py(Result, py_to_bool(Result, true))
            ),
            py_free(Object)
        ),
        Error,
        (
            finalize_if_unused,
            throw(Error)
        )
    ),
    finalize_if_unused,
    !.

session_object(Session, Object) :-
    zelda_session(Session, Object),
    !.
session_object(Session, _) :-
    throw(error(existence_error(zelda_session, Session), _)).

fresh_session(Session) :-
    retract(session_counter(Number)),
    Next is Number + 1,
    assertz(session_counter(Next)),
    number_chars(Next, NumberChars),
    append("zelda_session_", NumberChars, SessionChars),
    atom_chars(Session, SessionChars).

metadata_situation(Metadata, Situation) :-
    json_field(situation, Metadata, string(SituationChars)),
    atom_chars(Situation, SituationChars).

python_json_call0(Object, Method, Value) :-
    python_string_call0(Object, Method, Json),
    json_to_value(Json, Value).

python_json_call1(Object, Method, Argument, Value) :-
    python_string_call1(Object, Method, Argument, Json),
    json_to_value(Json, Value).

python_json_call2(Object, Method, First, Second, Value) :-
    py_call(Object, Method, First, Second, Result),
    with_py(Result, (
        py_to_str(Result, Json),
        json_to_value(Json, Value)
    )).

python_string_call0(Object, Method, String) :-
    py_call(Object, Method, Result),
    with_py(Result, py_to_str(Result, String)).

python_string_call1(Object, Method, Argument, String) :-
    py_call(Object, Method, Argument, Result),
    with_py(Result, py_to_str(Result, String)).

forget_situations([]).
forget_situations([Situation | Rest]) :-
    forget_situation(Situation),
    forget_situations(Rest).

finalize_if_unused :-
    ( zelda_session(_, _) ->
        true
    ; zelda_python_initialized ->
        py_handle_count(Count),
        ( Count =:= 0 ->
            py_finalize,
            retractall(zelda_python_initialized)
        ; true
        )
    ; true
    ).

text_chars(Value, Chars) :-
    atom(Value),
    !,
    atom_chars(Value, Chars).
text_chars(Chars, Chars).

buttons_json(Buttons, Json) :-
    button_values(Buttons, Values),
    phrase(json:json_chars(list(Values)), Json).

policy_config_json(RunDir, Checkpoint, Json) :-
    text_chars(RunDir, RunDirChars),
    policy_checkpoint_pair(Checkpoint, CheckpointPairs),
    append(
        [string("run_dir")-string(RunDirChars)],
        CheckpointPairs,
        Pairs
    ),
    phrase(json:json_chars(pairs(Pairs)), Json).

policy_checkpoint_pair(none, []) :-
    !.
policy_checkpoint_pair(Checkpoint, [
    string("checkpoint")-string(CheckpointChars)
]) :-
    text_chars(Checkpoint, CheckpointChars).

button_values([], []).
button_values([Button | Rest], [string(Chars) | Values]) :-
    atom(Button),
    atom_chars(Button, Chars),
    button_values(Rest, Values).

json_field(Key, pairs(Pairs), Value) :-
    atom_chars(Key, KeyChars),
    member(string(KeyChars)-Value, Pairs).

publish_situation_safely(
    Session,
    Situation,
    Previous,
    Transition,
    Interpretation
) :-
    ( controller_channel_attached(Session) ->
        catch(
            publish_situation(
                Session,
                Situation,
                Previous,
                Transition,
                Interpretation
            ),
            Error,
            (
                retractall(supervisor_delivery_error(Session, _)),
                assertz(supervisor_delivery_error(Session, Error)),
                format("Supervisor delivery error: ~q~n", [Error])
            )
        )
    ; true
    ).

publish_situation(
    Session,
    Situation,
    Previous,
    Transition,
    Interpretation
) :-
    zelda_active_policy(Session, Policy),
    project_interpretation(Interpretation, Projection),
    atom_chars(Situation, SituationChars),
    previous_chars(Previous, PreviousChars),
    atom_chars(Transition, TransitionChars),
    atom_chars(Policy, PolicyChars),
    phrase(json:json_chars(pairs([
        string("situation")-string(SituationChars),
        string("previous_situation")-string(PreviousChars),
        string("transition")-string(TransitionChars),
        string("active_policy")-string(PolicyChars),
        string("interpretation")-Projection
    ])), PayloadJson),
    controller_channel_send(
        Session,
        situation,
        PayloadJson,
        '',
        _
    ).

process_controller_messages(_, [], [], []).
process_controller_messages(
    Session,
    [Message | Rest],
    [Intervention | Interventions],
    [ReceiptChars | Receipts]
) :-
    json_field(receipt, Message, string(ReceiptChars)),
    process_controller_message(Session, Message, Intervention),
    process_controller_messages(
        Session,
        Rest,
        Interventions,
        Receipts
    ).

process_controller_message(Session, Message, Result) :-
    json_field(message_id, Message, string(MessageIdChars)),
    atom_chars(MessageId, MessageIdChars),
    ( processed_intervention(Session, MessageId) ->
        Result = intervention(MessageId, duplicate, none, none)
    ; json_field(kind, Message, string(KindChars)),
      atom_chars(Kind, KindChars),
      apply_controller_message(Session, Kind, Message, MessageId, Result),
      assertz(processed_intervention(Session, MessageId))
    ).

apply_controller_message(
    Session,
    intervention,
    Message,
    MessageId,
    intervention(MessageId, Status, RequestedPolicy, Rule)
) :-
    json_field(payload, Message, Payload),
    json_field(requested_policy, Payload, string(PolicyChars)),
    json_field(rule, Payload, string(RuleChars)),
    json_field(situation, Payload, string(SituationChars)),
    atom_chars(RequestedPolicy, PolicyChars),
    atom_chars(Rule, RuleChars),
    atom_chars(RequestSituation, SituationChars),
    ( zelda_current_situation(Session, RequestSituation) ->
        zelda_set_policy(Session, RequestedPolicy),
        Status = applied
    ; Status = stale
    ),
    !.
apply_controller_message(
    _,
    _,
    _,
    MessageId,
    intervention(MessageId, ignored, none, none)
).

messages_receipts([], []).
messages_receipts(
    [Message | Rest],
    [ReceiptChars | Receipts]
) :-
    json_field(receipt, Message, string(ReceiptChars)),
    messages_receipts(Rest, Receipts).

receipts_json(Receipts, Json) :-
    receipt_values(Receipts, Values),
    phrase(json:json_chars(list(Values)), Json).

receipt_values([], []).
receipt_values([Chars | Rest], [string(Chars) | Values]) :-
    receipt_values(Rest, Values).

previous_chars(none, []) :-
    !.
previous_chars(Previous, Chars) :-
    atom_chars(Previous, Chars).

project_interpretation(Interpretation, Projection) :-
    json_field(situation, Interpretation, Situation),
    json_field(schema_name, Interpretation, SchemaName),
    json_field(schema_version, Interpretation, SchemaVersion),
    json_field(atoms, Interpretation, list(Atoms)),
    projection_atoms(Atoms, ProjectedAtoms),
    Projection = pairs([
        string("situation")-Situation,
        string("schema_name")-SchemaName,
        string("schema_version")-SchemaVersion,
        string("domain")-list([]),
        string("atoms")-list(ProjectedAtoms)
    ]).

projection_atoms([], []).
projection_atoms([Atom | Rest], Projected) :-
    json_field(predicate, Atom, string(PredicateChars)),
    atom_chars(Predicate, PredicateChars),
    ( supervisor_projection_predicate(Predicate) ->
        Projected = [Atom | ProjectedRest]
    ; Projected = ProjectedRest
    ),
    projection_atoms(Rest, ProjectedRest).
