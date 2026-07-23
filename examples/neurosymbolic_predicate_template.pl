:- module(neurosymbolic_predicate_template, [
    import_example_enemy_nearby_json/1,
    import_example_enemy_nearby/1,
    example_enemy_nearby/6,
    trusted_enemy_nearby/3,
    forget_example_predictions/1
]).

/** <module> Copyable learned-predicate template.

This module consumes the JSON emitted by
`examples/neurosymbolic_predicate_template.py`. It is deliberately not loaded
by the Zelda runtime: `example_enemy_nearby` is a development example, not a
claim supplied by the current project.

Keep the epistemic form for reasoning and add a small trusted view only where
a rule has an explicit confidence threshold:

```
?- import_example_enemy_nearby_json(Json).
?- example_enemy_nearby(S, Sprite, Truth, Confidence, Source, Evidence).
?- trusted_enemy_nearby(S, Sprite, 0.8).
```
*/

:- use_module(library(lists)).
:- use_module(library(serialization/json)).

:- dynamic(example_enemy_nearby_evidence/6).

%% import_example_enemy_nearby_json(+JsonChars) is det.
%
% Parse and import one JSON prediction envelope. A new result for the same
% situation and sprite replaces the previous model result.
import_example_enemy_nearby_json(JsonChars) :-
    phrase(json:json_chars(Json), JsonChars),
    import_example_enemy_nearby(Json),
    !.

%% import_example_enemy_nearby(+Json) is det.
%
% Validate and import one parsed Scryer JSON term.
import_example_enemy_nearby(Json) :-
    json_atom_field(situation, Json, Situation),
    json_field(atom, Json, AtomJson),
    json_atom_field(predicate, AtomJson, example_enemy_nearby),
    json_field(arguments, AtomJson, list([string(SpriteChars)])),
    atom_chars(Sprite, SpriteChars),
    json_atom_field(truth, AtomJson, Truth),
    valid_truth(Truth),
    json_field(confidence, AtomJson, number(Confidence)),
    valid_confidence(Confidence),
    json_atom_field(source_path, AtomJson, Source),
    json_atom_field(evidence, AtomJson, Evidence),
    learned_evidence(Evidence),
    retractall(example_enemy_nearby_evidence(
        Situation,
        Sprite,
        _,
        _,
        _,
        _
    )),
    assertz(example_enemy_nearby_evidence(
        Situation,
        Sprite,
        Truth,
        Confidence,
        Source,
        Evidence
    )),
    !.

%% example_enemy_nearby(
%%     +Situation,
%%     ?Sprite,
%%     -Truth,
%%     -Confidence,
%%     -Source,
%%     -Evidence
%% ) is nondet.
%
% Expose the complete learned result. Truth is true, false, or unknown;
% Evidence includes the model revision as learned:Revision.
example_enemy_nearby(
    Situation,
    Sprite,
    Truth,
    Confidence,
    Source,
    Evidence
) :-
    example_enemy_nearby_evidence(
        Situation,
        Sprite,
        Truth,
        Confidence,
        Source,
        Evidence
    ).

%% trusted_enemy_nearby(+Situation, ?Sprite, +MinimumConfidence) is nondet.
%
% Succeed only for explicitly true learned results meeting the caller's
% threshold. Failure does not establish that the sprite is not nearby.
trusted_enemy_nearby(Situation, Sprite, MinimumConfidence) :-
    valid_confidence(MinimumConfidence),
    example_enemy_nearby(
        Situation,
        Sprite,
        true,
        Confidence,
        _,
        _
    ),
    Confidence >= MinimumConfidence.

%% forget_example_predictions(+Situation) is det.
%
% Remove all template predictions retained for one immutable situation.
forget_example_predictions(Situation) :-
    retractall(example_enemy_nearby_evidence(
        Situation,
        _,
        _,
        _,
        _,
        _
    )).

valid_truth(true).
valid_truth(false).
valid_truth(unknown).

valid_confidence(Confidence) :-
    number(Confidence),
    Confidence >= 0.0,
    Confidence =< 1.0.

learned_evidence(Evidence) :-
    atom_chars(Evidence, [l, e, a, r, n, e, d, ':' | Revision]),
    Revision \= [].

json_atom_field(Key, Json, Atom) :-
    json_field(Key, Json, string(Chars)),
    atom_chars(Atom, Chars).

json_field(Key, pairs(Pairs), Value) :-
    atom_chars(Key, KeyChars),
    member(string(KeyChars)-Value, Pairs).
