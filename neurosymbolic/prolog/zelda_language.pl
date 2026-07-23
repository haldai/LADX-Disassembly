:- module(zelda_language, [
    zelda_sort/1,
    predicate_signature/3,
    constant_symbol/2,
    truth_value/1,
    domain_term/4,
    ground_atom/7,
    import_interpretation/2,
    forget_situation/1,
    holds/3,
    atom_truth/5,
    atom_provenance/5
]).

/** <module> Formal Zelda language and finite situation structures.

This module declares the task-independent first-order vocabulary.  Python does
not invent predicates while reading RAM: it supplies an interpretation for
this language.  Each imported situation denotes a finite Tarski structure
whose domain terms and ground atoms retain their schema-v3 provenance.

Failure of `holds/3` means only that a true atom was not imported.  It does not
establish classical negation.  Query `atom_truth/5` when `unknown` and explicit
truth status must remain visible.
*/

:- dynamic(domain_term/4).
:- dynamic(ground_atom/7).
:- use_module(library(lists)).

zelda_sort(situation).
zelda_sort(agent).
zelda_sort(location).
zelda_sort(room).
zelda_sort(cell).
zelda_sort(sprite).
zelda_sort(inventory_slot).
zelda_sort(item_kind).
zelda_sort(capability).
zelda_sort(primitive_action).
zelda_sort(raw_table).
zelda_sort(path).
zelda_sort(scalar).

constant_symbol(link, agent).

truth_value(true).
truth_value(false).
truth_value(unknown).

predicate_signature(schema_value, [path, scalar],
                    "A canonical schema-v3 scalar at an indexed path").
predicate_signature(capability, [capability, scalar],
                    "A capability advertised by the semantic backend").
predicate_signature(current_room, [room], "The room occupied by Link").
predicate_signature(current_location, [location], "The current world location").
predicate_signature(location_identity, [location, scalar, scalar, scalar],
                    "Indoor flag, map identifier, and room identifier").
predicate_signature(player, [agent], "The player-controlled agent").
predicate_signature(player_position, [agent, scalar, scalar, scalar],
                    "Player x, y, and z coordinates").
predicate_signature(player_health, [agent, scalar, scalar],
                    "Current eighth-heart units and maximum full hearts").
predicate_signature(player_direction, [agent, scalar], "Player direction code").
predicate_signature(inventory_slot, [agent, inventory_slot, scalar, scalar],
                    "Inventory slot index and numeric item identifier").
predicate_signature(inventory_item, [agent, inventory_slot, item_kind, scalar],
                    "A non-empty inventory item").
predicate_signature(equipped_item, [agent, scalar, scalar],
                    "Item identifier equipped to a controller button").
predicate_signature(room_object, [room, scalar, scalar],
                    "Lossless runtime room-object index and value").
predicate_signature(room_cell, [room, cell, scalar, scalar, scalar],
                    "Policy-grid row, column, and runtime tile identifier").
predicate_signature(sprite, [sprite, scalar, scalar, scalar],
                    "Sprite slot, type identifier, and enabled flag").
predicate_signature(sprite_category, [sprite, scalar], "Semantic sprite category").
predicate_signature(sprite_position, [sprite, scalar, scalar, scalar],
                    "Sprite x, y, and z coordinates").
predicate_signature(sprite_status, [sprite, scalar, scalar],
                    "Sprite status identifier and name").
predicate_signature(progress_value, [path, scalar], "Persistent progress value").
predicate_signature(effect_value, [path, scalar], "Transient player effect value").
predicate_signature(flag_value, [path, scalar], "Gameplay flag value").
predicate_signature(raw_entity_value, [raw_table, scalar, scalar],
                    "Game-specific raw entity-table slot value").
predicate_signature(primitive_action, [primitive_action, scalar, scalar],
                    "Discrete action index and stable action name").
predicate_signature(action_button, [primitive_action, scalar],
                    "Controller button pressed by a primitive action").

%% import_interpretation(+JsonValue, -Situation)
%
% Import a parsed JSON interpretation returned by
% `ZeldaLogicInterface.interpretation_json`. Re-importing the same situation is
% idempotent. Existing facts for that identifier are replaced atomically from
% the caller's perspective.
import_interpretation(Json, Situation) :-
    json_field(situation, Json, SituationJson),
    json_atom(SituationJson, Situation),
    json_field(domain, Json, list(Domain)),
    json_field(atoms, Json, list(Atoms)),
    forget_situation(Situation),
    import_domain(Domain, Situation),
    import_atoms(Atoms, Situation).

forget_situation(Situation) :-
    retractall(domain_term(Situation, _, _, _)),
    retractall(ground_atom(Situation, _, _, _, _, _, _)).

holds(Situation, Predicate, Arguments) :-
    ground_atom(Situation, Predicate, Arguments, true, _, _, _).

atom_truth(Situation, Predicate, Arguments, Truth, Confidence) :-
    ground_atom(Situation, Predicate, Arguments, Truth, Confidence, _, _).

atom_provenance(Situation, Predicate, Arguments, SourcePath, Evidence) :-
    ground_atom(Situation, Predicate, Arguments, _, _, SourcePath, Evidence).

import_domain([], _).
import_domain([Json | Rest], Situation) :-
    json_field(name, Json, NameJson),
    json_field(sort, Json, SortJson),
    json_field(source_path, Json, SourceJson),
    json_atom(NameJson, Name),
    json_atom(SortJson, Sort),
    json_atom(SourceJson, Source),
    assertz(domain_term(Situation, Sort, Name, Source)),
    import_domain(Rest, Situation).

import_atoms([], _).
import_atoms([Json | Rest], Situation) :-
    json_field(predicate, Json, PredicateJson),
    json_field(arguments, Json, list(ArgumentJson)),
    json_field(truth, Json, TruthJson),
    json_field(confidence, Json, ConfidenceJson),
    json_field(source_path, Json, SourceJson),
    json_field(evidence, Json, EvidenceJson),
    json_atom(PredicateJson, Predicate),
    json_arguments(ArgumentJson, Arguments),
    json_atom(TruthJson, Truth),
    json_number(ConfidenceJson, Confidence),
    json_atom(SourceJson, Source),
    json_atom(EvidenceJson, Evidence),
    assertz(ground_atom(
        Situation,
        Predicate,
        Arguments,
        Truth,
        Confidence,
        Source,
        Evidence
    )),
    import_atoms(Rest, Situation).

json_arguments([], []).
json_arguments([Json | JsonRest], [Value | Rest]) :-
    json_scalar(Json, Value),
    json_arguments(JsonRest, Rest).

json_scalar(string(Chars), Atom) :-
    atom_chars(Atom, Chars).
json_scalar(number(Number), Number).
json_scalar(boolean(Boolean), Boolean).
json_scalar(null, unknown).

json_atom(string(Chars), Atom) :-
    atom_chars(Atom, Chars).

json_number(number(Number), Number).

json_field(Key, pairs(Pairs), Value) :-
    atom_chars(Key, KeyChars),
    member(string(KeyChars)-Value, Pairs).
