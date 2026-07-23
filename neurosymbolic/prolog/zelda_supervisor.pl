:- module(zelda_supervisor, [
    meta_feature/3,
    meta_interpret/4,
    supervision_rule/7,
    add_supervision_rule/7,
    remove_supervision_rule/1,
    supervisor_decision/5,
    supervisor_run/3
]).

/** <module> Qualitative meta-interpreter and asynchronous policy supervisor.

The interpreter accepts a constrained event language and returns JSON-shaped
proof terms. It never executes arbitrary message-supplied Prolog goals.
Transition rules are data with explicit priority, confidence, and provenance.
*/

:- use_module('zelda_language.pl').
:- use_module('zelda_schema_primitives.pl').
:- use_module('zelda_messaging.pl').
:- use_module('../../.vendor/scryneuro/prolog/scryer_py.pl').
:- use_module(library(iso_ext)).
:- use_module(library(lists)).
:- use_module(library(serialization/json)).

:- dynamic(supervision_rule/7).
:- dynamic(processed_message/1).
:- dynamic(supervisor_stop_requested/0).
:- dynamic(supervisor_situation/1).

supervisor_history_limit(32).

% General illustrative rule. Policy symbols remain independent of any RL
% implementation; a controller maps them to actual neuro-policies.
supervision_rule(
    enemies_cleared,
    kill_enemies,
    became_zero(enemy_count),
    open_chest,
    100,
    1.0,
    builtin_example
).

%% meta_feature(+Situation, +Feature, -Value)
%
% Declared qualitative observations available to the event meta-language.
meta_feature(Situation, enemy_count, Count) :-
    findall(
        Sprite,
        (
            zelda_schema_primitives:sprite(
                Situation,
                Sprite,
                _,
                _,
                true
            ),
            zelda_schema_primitives:sprite_category(
                Situation,
                Sprite,
                enemy
            )
        ),
        Sprites
    ),
    length(Sprites, Count).
meta_feature(Situation, enabled_sprite_count, Count) :-
    findall(
        Sprite,
        zelda_schema_primitives:sprite(Situation, Sprite, _, _, true),
        Sprites
    ),
    length(Sprites, Count).
meta_feature(Situation, current_health_eighths, Current) :-
    zelda_schema_primitives:player_health(
        Situation,
        link,
        Current,
        _
    ).
meta_feature(Situation, maximum_hearts, Maximum) :-
    zelda_schema_primitives:player_health(
        Situation,
        link,
        _,
        Maximum
    ).
meta_feature(Situation, room_identity, room(IsIndoor, MapId, RoomId)) :-
    zelda_schema_primitives:current_location(Situation, Location),
    zelda_schema_primitives:location_identity(
        Situation,
        Location,
        IsIndoor,
        MapId,
        RoomId
    ).

%% meta_interpret(+Previous, +Current, +Event, -Proof)
%
% Interpret one event expression over two immutable situations.
meta_interpret(_, _, always, pairs([
    string("event")-string("always")
])).
meta_interpret(_, Current, feature_equals(Feature, Expected), pairs([
    string("event")-string("feature_equals"),
    string("feature")-string(FeatureChars),
    string("value")-ValueJson
])) :-
    meta_feature(Current, Feature, Expected),
    atom_chars(Feature, FeatureChars),
    value_json(Expected, ValueJson).
meta_interpret(Previous, Current, changed(Feature), pairs([
    string("event")-string("changed"),
    string("feature")-string(FeatureChars),
    string("before")-BeforeJson,
    string("after")-AfterJson
])) :-
    feature_pair(Previous, Current, Feature, Before, After),
    Before \= After,
    atom_chars(Feature, FeatureChars),
    value_json(Before, BeforeJson),
    value_json(After, AfterJson).
meta_interpret(Previous, Current, increased(Feature), Proof) :-
    numeric_change(
        Previous,
        Current,
        Feature,
        increased,
        >,
        Proof
    ).
meta_interpret(Previous, Current, decreased(Feature), Proof) :-
    numeric_change(
        Previous,
        Current,
        Feature,
        decreased,
        <,
        Proof
    ).
meta_interpret(Previous, Current, became_zero(Feature), pairs([
    string("event")-string("became_zero"),
    string("feature")-string(FeatureChars),
    string("before")-number(Before),
    string("after")-number(0)
])) :-
    feature_pair(Previous, Current, Feature, Before, 0),
    number(Before),
    Before =\= 0,
    atom_chars(Feature, FeatureChars).
meta_interpret(
    Previous,
    Current,
    crossed_below(Feature, Threshold),
    pairs([
        string("event")-string("crossed_below"),
        string("feature")-string(FeatureChars),
        string("threshold")-number(Threshold),
        string("before")-number(Before),
        string("after")-number(After)
    ])
) :-
    feature_pair(Previous, Current, Feature, Before, After),
    Before >= Threshold,
    After < Threshold,
    atom_chars(Feature, FeatureChars).
meta_interpret(
    Previous,
    Current,
    crossed_above(Feature, Threshold),
    pairs([
        string("event")-string("crossed_above"),
        string("feature")-string(FeatureChars),
        string("threshold")-number(Threshold),
        string("before")-number(Before),
        string("after")-number(After)
    ])
) :-
    feature_pair(Previous, Current, Feature, Before, After),
    Before =< Threshold,
    After > Threshold,
    atom_chars(Feature, FeatureChars).
meta_interpret(Previous, Current, all(Events), pairs([
    string("event")-string("all"),
    string("proofs")-list(Proofs)
])) :-
    interpret_all(Events, Previous, Current, Proofs).
meta_interpret(Previous, Current, any(Events), pairs([
    string("event")-string("any"),
    string("proof")-Proof
])) :-
    member(Event, Events),
    meta_interpret(Previous, Current, Event, Proof),
    !.
meta_interpret(Previous, Current, no(Event), pairs([
    string("event")-string("no"),
    string("result")-string("no_proof")
])) :-
    \+ meta_interpret(Previous, Current, Event, _).

add_supervision_rule(
    Rule,
    FromPolicy,
    Event,
    ToPolicy,
    Priority,
    Confidence,
    Provenance
) :-
    atom(Rule),
    atom(FromPolicy),
    atom(ToPolicy),
    number(Priority),
    number(Confidence),
    Confidence >= 0.0,
    Confidence =< 1.0,
    atom(Provenance),
    retractall(supervision_rule(Rule, _, _, _, _, _, _)),
    assertz(supervision_rule(
        Rule,
        FromPolicy,
        Event,
        ToPolicy,
        Priority,
        Confidence,
        Provenance
    )).

remove_supervision_rule(Rule) :-
    retractall(supervision_rule(Rule, _, _, _, _, _, _)).

%% supervisor_decision(+Previous, +Current, +Policy, -Decision, -Proof)
%
% Select the highest-priority transition whose event receives a proof.
supervisor_decision(Previous, Current, Policy, Decision, Proof) :-
    findall(
        candidate(
            Priority,
            Rule,
            ToPolicy,
            Confidence,
            Provenance,
            RuleProof
        ),
        (
            supervision_rule(
                Rule,
                FromPolicy,
                Event,
                ToPolicy,
                Priority,
                Confidence,
                Provenance
            ),
            policy_matches(FromPolicy, Policy),
            meta_interpret(Previous, Current, Event, RuleProof)
        ),
        Candidates
    ),
    best_candidate(Candidates, candidate(
        Priority,
        Rule,
        ToPolicy,
        Confidence,
        Provenance,
        Proof
    )),
    Decision = decision(
        Policy,
        ToPolicy,
        Rule,
        Priority,
        Confidence,
        Provenance
    ).

%% supervisor_run(+Root, +Channel, +ControllerPid)
%
% Run the independent process event loop until shutdown or parent death.
supervisor_run(Root, Channel, ControllerPid) :-
    retractall(supervisor_stop_requested),
    py_init,
    supervisor_endpoint_open(Root, Channel, ControllerPid),
    setup_call_cleanup(
        true,
        supervisor_loop,
        (
            supervisor_endpoint_close,
            py_handle_count(0),
            py_finalize
        )
    ).

supervisor_loop :-
    ( supervisor_stop_requested ->
        true
    ; supervisor_controller_alive ->
        supervisor_endpoint_wait(Json),
        json_to_value(Json, list(Messages)),
        process_messages(Messages),
        supervisor_loop
    ; true
    ).

process_messages([]).
process_messages([Message | Rest]) :-
    process_message_safely(Message),
    process_messages(Rest).

process_message_safely(Message) :-
    json_field(receipt, Message, string(ReceiptChars)),
    receipt_json(ReceiptChars, ReceiptJson),
    catch(
        (
            process_message(Message),
            supervisor_endpoint_ack(ReceiptJson)
        ),
        Error,
        (
            supervisor_endpoint_release(ReceiptJson),
            format("Supervisor message error: ~q~n", [Error])
        )
    ).

process_message(Message) :-
    json_field(message_id, Message, string(MessageIdChars)),
    atom_chars(MessageId, MessageIdChars),
    ( processed_message(MessageId) ->
        true
    ; json_field(kind, Message, string(KindChars)),
      atom_chars(Kind, KindChars),
      handle_message(Kind, Message),
      assertz(processed_message(MessageId))
    ).

handle_message(shutdown, _) :-
    assertz(supervisor_stop_requested),
    !.
handle_message(situation, Message) :-
    json_field(payload, Message, Payload),
    json_field(interpretation, Payload, Interpretation),
    import_interpretation(Interpretation, Current),
    json_field(previous_situation, Payload, string(PreviousChars)),
    json_field(active_policy, Payload, string(PolicyChars)),
    atom_chars(Policy, PolicyChars),
    remember_situation(Current),
    ( PreviousChars = [] ->
        true
    ; atom_chars(Previous, PreviousChars),
      maybe_send_decision(Message, Previous, Current, Policy)
    ),
    !.
handle_message(rule_add, Message) :-
    json_field(payload, Message, Payload),
    json_field(rule, Payload, string(RuleChars)),
    json_field(from_policy, Payload, string(FromChars)),
    json_field(event, Payload, EventJson),
    json_field(to_policy, Payload, string(ToChars)),
    json_field(priority, Payload, number(Priority)),
    json_field(confidence, Payload, number(Confidence)),
    json_field(provenance, Payload, string(ProvenanceChars)),
    atom_chars(Rule, RuleChars),
    atom_chars(FromPolicy, FromChars),
    atom_chars(ToPolicy, ToChars),
    atom_chars(Provenance, ProvenanceChars),
    event_from_json(EventJson, Event),
    add_supervision_rule(
        Rule,
        FromPolicy,
        Event,
        ToPolicy,
        Priority,
        Confidence,
        Provenance
    ),
    !.
handle_message(rule_remove, Message) :-
    json_field(payload, Message, Payload),
    json_field(rule, Payload, string(RuleChars)),
    atom_chars(Rule, RuleChars),
    remove_supervision_rule(Rule),
    !.
handle_message(_, _).

maybe_send_decision(Message, Previous, Current, Policy) :-
    ( supervisor_decision(Previous, Current, Policy, Decision, Proof) ->
        decision_json(Current, Decision, Proof, PayloadJson),
        json_field(message_id, Message, string(Correlation)),
        supervisor_endpoint_send(
            intervention,
            PayloadJson,
            Correlation,
            _
        )
    ; true
    ).

decision_json(
    Situation,
    decision(
        FromPolicy,
        ToPolicy,
        Rule,
        Priority,
        Confidence,
        Provenance
    ),
    Proof,
    Json
) :-
    atom_chars(Situation, SituationChars),
    atom_chars(FromPolicy, FromChars),
    atom_chars(ToPolicy, ToChars),
    atom_chars(Rule, RuleChars),
    atom_chars(Provenance, ProvenanceChars),
    phrase(json:json_chars(pairs([
        string("situation")-string(SituationChars),
        string("from_policy")-string(FromChars),
        string("requested_policy")-string(ToChars),
        string("rule")-string(RuleChars),
        string("priority")-number(Priority),
        string("confidence")-number(Confidence),
        string("provenance")-string(ProvenanceChars),
        string("proof")-Proof
    ])), Json).

feature_pair(Previous, Current, Feature, Before, After) :-
    meta_feature(Previous, Feature, Before),
    meta_feature(Current, Feature, After).

numeric_change(
    Previous,
    Current,
    Feature,
    EventName,
    Comparison,
    pairs([
        string("event")-string(EventChars),
        string("feature")-string(FeatureChars),
        string("before")-number(Before),
        string("after")-number(After)
    ])
) :-
    feature_pair(Previous, Current, Feature, Before, After),
    number(Before),
    number(After),
    compare_numeric(Comparison, After, Before),
    atom_chars(EventName, EventChars),
    atom_chars(Feature, FeatureChars).

compare_numeric(>, Left, Right) :-
    Left > Right.
compare_numeric(<, Left, Right) :-
    Left < Right.

interpret_all([], _, _, []).
interpret_all([Event | Rest], Previous, Current, [Proof | Proofs]) :-
    meta_interpret(Previous, Current, Event, Proof),
    interpret_all(Rest, Previous, Current, Proofs).

policy_matches(any, _).
policy_matches(Policy, Policy).

best_candidate([Candidate | Rest], Best) :-
    best_candidate(Rest, Candidate, Best).

best_candidate([], Best, Best).
best_candidate(
    [Candidate | Rest],
    Current,
    Best
) :-
    candidate_priority(Candidate, CandidatePriority),
    candidate_priority(Current, CurrentPriority),
    ( CandidatePriority > CurrentPriority ->
        Next = Candidate
    ; Next = Current
    ),
    best_candidate(Rest, Next, Best).

candidate_priority(candidate(Priority, _, _, _, _, _), Priority).

remember_situation(Situation) :-
    ( supervisor_situation(Situation) ->
        true
    ; assertz(supervisor_situation(Situation))
    ),
    trim_situation_history.

trim_situation_history :-
    findall(Situation, supervisor_situation(Situation), Situations),
    length(Situations, Count),
    supervisor_history_limit(Limit),
    ( Count =< Limit ->
        true
    ; Situations = [Oldest | _],
      retract(supervisor_situation(Oldest)),
      forget_situation(Oldest),
      trim_situation_history
    ).

value_json(Value, number(Value)) :-
    number(Value),
    !.
value_json(Value, boolean(Value)) :-
    ( Value = true ; Value = false ),
    !.
value_json(Value, string(Chars)) :-
    atom(Value),
    !,
    atom_chars(Value, Chars).
value_json(room(IsIndoor, MapId, RoomId), list([
    number(IsIndoor),
    number(MapId),
    number(RoomId)
])).

event_from_json(Json, Event) :-
    json_field(op, Json, string(OpChars)),
    atom_chars(Op, OpChars),
    event_operation(Op, Json, Event).

event_operation(always, _, always).
event_operation(feature_equals, Json, feature_equals(Feature, Value)) :-
    json_feature(Json, Feature),
    json_field(value, Json, ValueJson),
    scalar_from_json(ValueJson, Value).
event_operation(changed, Json, changed(Feature)) :-
    json_feature(Json, Feature).
event_operation(increased, Json, increased(Feature)) :-
    json_feature(Json, Feature).
event_operation(decreased, Json, decreased(Feature)) :-
    json_feature(Json, Feature).
event_operation(became_zero, Json, became_zero(Feature)) :-
    json_feature(Json, Feature).
event_operation(crossed_below, Json, crossed_below(Feature, Threshold)) :-
    json_feature(Json, Feature),
    json_field(threshold, Json, number(Threshold)).
event_operation(crossed_above, Json, crossed_above(Feature, Threshold)) :-
    json_feature(Json, Feature),
    json_field(threshold, Json, number(Threshold)).
event_operation(all, Json, all(Events)) :-
    json_field(events, Json, list(EventJson)),
    events_from_json(EventJson, Events).
event_operation(any, Json, any(Events)) :-
    json_field(events, Json, list(EventJson)),
    events_from_json(EventJson, Events).
event_operation(no, Json, no(Event)) :-
    json_field(event, Json, EventJson),
    event_from_json(EventJson, Event).

json_feature(Json, Feature) :-
    json_field(feature, Json, string(FeatureChars)),
    atom_chars(Feature, FeatureChars).

events_from_json([], []).
events_from_json([Json | Rest], [Event | Events]) :-
    event_from_json(Json, Event),
    events_from_json(Rest, Events).

scalar_from_json(number(Value), Value).
scalar_from_json(boolean(Value), Value).
scalar_from_json(string(Chars), Value) :-
    atom_chars(Value, Chars).

receipt_json(ReceiptChars, Json) :-
    phrase(json:json_chars(list([string(ReceiptChars)])), Json).

json_field(Key, pairs(Pairs), Value) :-
    atom_chars(Key, KeyChars),
    member(string(KeyChars)-Value, Pairs).
