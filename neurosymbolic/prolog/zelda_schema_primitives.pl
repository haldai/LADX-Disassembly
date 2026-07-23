:- module(zelda_schema_primitives, [
    schema_value/3,
    schema_value/6,
    current_room/2,
    current_location/2,
    location_identity/5,
    player/2,
    player_position/5,
    player_health/4,
    player_direction/3,
    inventory_slot/5,
    inventory_item/5,
    equipped_item/4,
    room_object/4,
    room_cell/6,
    sprite/5,
    sprite_category/3,
    sprite_position/5,
    sprite_status/4,
    progress_value/3,
    effect_value/3,
    flag_value/3,
    raw_entity_value/4,
    primitive_action/4,
    action_button/3
]).

/** <module> Curated schema-v3 background primitives.

These predicates are the stable, frequently queried view of the Zelda
semantic-state schema.  Keep task rules in separate files: changing a dungeon
objective must not change this background vocabulary.

`schema_value/3` is the generic escape hatch.  Its path uses canonical dotted
and indexed schema-v3 syntax, for example
`sprites.player.health.current` or
`raw.entity_tables.wEntitiesPosXTable[2]`.  The six-argument form exposes truth,
confidence, source path, and semantic/raw evidence.
*/

:- use_module('zelda_language.pl').

schema_value(Situation, Path, Value) :-
    zelda_language:ground_atom(Situation, schema_value, [Path, Value], _, _, _, _).

schema_value(Situation, Path, Value, Truth, Confidence, Evidence) :-
    zelda_language:ground_atom(
        Situation,
        schema_value,
        [Path, Value],
        Truth,
        Confidence,
        Path,
        Evidence
    ).

current_room(Situation, Room) :-
    zelda_language:holds(Situation, current_room, [Room]).

current_location(Situation, Location) :-
    zelda_language:holds(Situation, current_location, [Location]).

location_identity(Situation, Location, IsIndoor, MapId, RoomId) :-
    zelda_language:holds(
        Situation,
        location_identity,
        [Location, IsIndoor, MapId, RoomId]
    ).

player(Situation, Link) :-
    zelda_language:holds(Situation, player, [Link]).

player_position(Situation, Link, X, Y, Z) :-
    zelda_language:holds(Situation, player_position, [Link, X, Y, Z]).

player_health(Situation, Link, Current, Maximum) :-
    zelda_language:holds(Situation, player_health, [Link, Current, Maximum]).

player_direction(Situation, Link, Direction) :-
    zelda_language:holds(Situation, player_direction, [Link, Direction]).

inventory_slot(Situation, Link, Slot, Index, ItemId) :-
    zelda_language:holds(Situation, inventory_slot, [Link, Slot, Index, ItemId]).

inventory_item(Situation, Link, Slot, Item, ItemId) :-
    zelda_language:holds(Situation, inventory_item, [Link, Slot, Item, ItemId]).

equipped_item(Situation, Link, Button, ItemId) :-
    zelda_language:holds(Situation, equipped_item, [Link, Button, ItemId]).

room_object(Situation, Room, Index, ObjectId) :-
    zelda_language:holds(Situation, room_object, [Room, Index, ObjectId]).

room_cell(Situation, Room, Cell, Row, Column, TileId) :-
    zelda_language:holds(Situation, room_cell, [Room, Cell, Row, Column, TileId]).

sprite(Situation, Sprite, Slot, TypeId, Enabled) :-
    zelda_language:holds(Situation, sprite, [Sprite, Slot, TypeId, Enabled]).

sprite_category(Situation, Sprite, Category) :-
    zelda_language:holds(Situation, sprite_category, [Sprite, Category]).

sprite_position(Situation, Sprite, X, Y, Z) :-
    zelda_language:holds(Situation, sprite_position, [Sprite, X, Y, Z]).

sprite_status(Situation, Sprite, StatusId, StatusName) :-
    zelda_language:holds(Situation, sprite_status, [Sprite, StatusId, StatusName]).

progress_value(Situation, Path, Value) :-
    zelda_language:ground_atom(Situation, progress_value, [Path, Value], _, _, _, _).

effect_value(Situation, Path, Value) :-
    zelda_language:ground_atom(Situation, effect_value, [Path, Value], _, _, _, _).

flag_value(Situation, Path, Value) :-
    zelda_language:ground_atom(Situation, flag_value, [Path, Value], _, _, _, _).

raw_entity_value(Situation, Table, Slot, Value) :-
    zelda_language:ground_atom(
        Situation,
        raw_entity_value,
        [Table, Slot, Value],
        _,
        _,
        _,
        raw
    ).

primitive_action(Situation, Action, Index, Name) :-
    zelda_language:holds(Situation, primitive_action, [Action, Index, Name]).

action_button(Situation, Action, Button) :-
    zelda_language:holds(Situation, action_button, [Action, Button]).
