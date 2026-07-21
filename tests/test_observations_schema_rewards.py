from __future__ import annotations

import numpy as np
import pytest

from zelda_env.actions import ActionSpec, define_action_space
from zelda_env.observations import (
    INVENTORY_FEATURES,
    MAP_FEATURES,
    PLAYER_FEATURES,
    PROGRESS_FEATURES,
    EFFECT_FEATURES,
    FLAG_FEATURES,
    SPRITE_FEATURE_NAMES,
    ObservationConfig,
    define_input_space,
    encode_input,
)
from zelda_env.rewards import (
    CustomRewardTerm,
    SchemaRewardConfig,
    define_reward_function,
)


def test_pixel_only_input_space_preserves_existing_contract():
    config = ObservationConfig.pixel_only()
    space = define_input_space(config)
    encoded = encode_input(np.zeros((144, 160, 3), np.uint8), {"state": {}}, config)

    assert list(space.spaces) == ["image"]
    assert encoded["image"].shape == (64, 64, 3)
    assert encoded["image"].dtype == np.uint8
    assert space.contains(encoded)


def test_action_space_validates_the_index_to_button_contract():
    actions = (
        ActionSpec("NOOP", frozenset()),
        ActionSpec("UP_B", frozenset({"UP", "B"})),
    )

    assert define_action_space(actions).n == 2
    with pytest.raises(ValueError, match="unknown buttons"):
        define_action_space((ActionSpec("TYPO", frozenset({"JUMP"})),))
    with pytest.raises(ValueError, match="UP and DOWN"):
        define_action_space((ActionSpec("OPPOSITES", frozenset({"UP", "DOWN"})),))


def test_semantic_input_has_named_fixed_shapes_and_stable_slot_order():
    config = ObservationConfig.semantic_only()
    state = _state()
    encoded = encode_input(None, state, config)
    space = define_input_space(config)

    assert encoded["map"].shape == (len(MAP_FEATURES),)
    assert encoded["map_tiles"].shape == (8, 16)
    assert encoded["map_objects"].shape == (256,)
    assert encoded["player"].shape == (len(PLAYER_FEATURES),)
    assert encoded["inventory"].shape == (len(INVENTORY_FEATURES),)
    assert encoded["inventory_slots"].shape == (12,)
    assert encoded["sprites"].shape == (16, len(SPRITE_FEATURE_NAMES))
    assert encoded["progress"].shape == (len(PROGRESS_FEATURES),)
    assert encoded["instruments"].shape == (8,)
    assert encoded["dungeon_items"].shape == (9, 5)
    assert encoded["photos"].shape == (12,)
    assert encoded["effects"].shape == (len(EFFECT_FEATURES),)
    assert encoded["flags"].shape == (len(FLAG_FEATURES),)
    assert encoded["room_status"].shape == (4, 256)
    assert encoded["room_status_mask"].shape == (4, 256)
    assert encoded["sprite_mask"].tolist()[:3] == [1.0, 0.0, 1.0]
    assert encoded["sprites"][0, SPRITE_FEATURE_NAMES.index("type")] == pytest.approx(0x20 / 255)
    assert encoded["sprites"][2, SPRITE_FEATURE_NAMES.index("x")] == pytest.approx(118 / 255)
    assert encoded["map_objects"][0x0D] == pytest.approx(1.0)
    assert space.contains(encoded)


def test_missing_semantic_fields_zero_fill_or_raise_in_strict_mode():
    loose = ObservationConfig(pixels=False, player=True)
    strict = ObservationConfig(pixels=False, player=True, strict=True)

    assert np.count_nonzero(encode_input(None, {}, loose)["player"]) == 0
    with pytest.raises(KeyError, match="sprites.player.x"):
        encode_input(None, {}, strict)


def test_schema_reward_combines_map_sprite_inventory_and_player_terms():
    previous = _state()
    current = _state()
    previous["sprites"]["slots"]["slot_01"]["enabled"] = True
    current["map"]["room"]["objects_runtime"] = [0x0D] * 127 + [0x03]
    current["sprites"]["slots"]["slot_00"]["status"] = 2
    current["sprites"]["slots"]["slot_01"]["enabled"] = False
    current["sprites"]["player"]["inventory"]["items"][2] = 4
    current["sprites"]["player"]["inventory"]["bombs"] = 7
    current["sprites"]["player"]["x"] = 80
    current["sprites"]["player"]["health"]["current"] = 16
    config = SchemaRewardConfig(
        step_penalty=-0.1,
        changed_map_tile_reward=0.5,
        map_object_deltas={0x03: 2.0},
        removed_sprite_reward=1.0,
        removed_sprite_categories={"enemy": 3.0},
        sprite_status_entries={2: 4.0},
        new_inventory_item_reward=5.0,
        inventory_deltas={"bombs": 0.1},
        player_deltas={"x": 0.01},
        health_lost_per_heart=-0.25,
    )
    reward_fn = define_reward_function(
        config,
        (CustomRewardTerm("custom", lambda before, after, action: 7.0 if action == 3 else 0),),
    )

    reward, terms = reward_fn({"state": previous}, {"state": current}, 3)

    assert reward == pytest.approx(22.45)
    assert terms == {
        "step": -0.1,
        "changed_map_tiles": 0.5,
        "map_object_03": 2.0,
        "removed_sprites": 1.0,
        "removed_sprite_enemy": 3.0,
        "sprite_status_02": 4.0,
        "new_inventory_items": 5.0,
        "inventory_bombs": pytest.approx(0.2),
        "player_x": pytest.approx(0.1),
        "health_lost": -0.25,
        "custom": 7.0,
    }


def test_room_change_does_not_reward_unloaded_tiles_or_sprites():
    previous = _state()
    current = _state()
    current["map"]["location"]["room"] = 0x17
    current["map"]["room"]["objects_runtime"] = [0] * 128
    for entity in current["sprites"]["slots"].values():
        entity["enabled"] = False
    reward_fn = define_reward_function(
        SchemaRewardConfig(
            step_penalty=-0.1,
            new_room_reward=2.0,
            changed_map_tile_reward=9.0,
            removed_sprite_reward=9.0,
        )
    )

    reward, terms = reward_fn({"state": previous}, {"state": current}, 0)

    assert reward == pytest.approx(1.9)
    assert terms == {"step": -0.1, "new_room": 2.0}


def _state():
    inventory = {
        "items": [1, 2] + [0] * 10,
        "b_button_item": 1,
        "a_button_item": 2,
        "has_flippers": 0,
        "has_medicine": 0,
        "trade_sequence_item": 0,
        "seashells": 1,
        "power_bracelet_level": 1,
        "shield_level": 1,
        "sword_level": 1,
        "arrows": 0,
        "bombs": 5,
        "magic_powder": 10,
        "ocarina_song_flags": 0,
        "selected_song_index": 0,
    }
    player = {
        "x": 70,
        "y": 68,
        "z": 0,
        "final_x": 70,
        "final_y": 68,
        "speed_x": 0,
        "speed_y": -4,
        "velocity_z": 0,
        "direction": 1,
        "motion_state": 0,
        "animation_state": 0,
        "ground_status": 0,
        "health": {"current": 24, "max": 3},
        "resources": {"magic_powder": 10},
        "inventory": inventory,
    }
    entities = {
        "slot_00": _entity(0, 0x20, 5, 69, 50, True),
        "slot_01": _entity(1, 0x20, 5, 90, 55, True),
        "slot_02": _entity(2, 0x20, 5, 118, 55, True),
    }
    # Slot 1 is deliberately disabled only in the observation test.
    entities["slot_01"]["enabled"] = False
    return {
        "map": {
            "location": {
                "is_indoor": 1,
                "map_id": 0,
                "room": 0x16,
                "is_side_scrolling": 0,
                "scroll_x": 96,
                "scroll_y": 0,
            },
            "room": {"objects_runtime": [0x0D] * 128},
        },
        "sprites": {"player": player, "slots": entities},
    }


def _entity(slot, entity_type, status, x, y, enabled):
    return {
        "slot": slot,
        "enabled": enabled,
        "type": entity_type,
        "status": status,
        "category": "enemy",
        "x": x,
        "y": y,
        "z": 0,
        "speed_x": 0,
        "speed_y": 0,
        "speed_z": 0,
        "health": 1,
        "direction": 0,
        "collision_flags": 0,
        "falling_target_x": 0,
        "falling_target_y": 0,
    }
