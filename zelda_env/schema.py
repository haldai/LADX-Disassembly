"""Versioned stable semantic-state contract for Zelda environments."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


SCHEMA_NAME = "zelda.semantic_state"
SCHEMA_VERSION = 3
ENTITY_SLOT_COUNT = 16
INVENTORY_SLOT_COUNT = 12
ROOM_OBJECT_COUNT = 0xEF
ROOM_OBJECT_AREA_COUNT = 0x100
DUNGEON_COUNT = 9
DUNGEON_ITEM_FIELD_COUNT = 5


def _empty_entity(slot: int) -> dict[str, Any]:
    entity = {
        "slot": slot,
        "enabled": False,
        "type": 0,
        "type_name": None,
        "category": "disabled",
        "status": 0,
        "status_name": "ENTITY_STATUS_DISABLED",
        "x": 0,
        "y": 0,
        "z": 0,
        "x_sign": 0,
        "y_sign": 0,
        "speed_x": 0,
        "speed_y": 0,
        "speed_z": 0,
        "acceleration_x": 0,
        "acceleration_y": 0,
        "acceleration_z": 0,
        "state": 0,
        "collision_flags": 0,
        "health": 0,
        "direction": 0,
        "room": 0,
        "physics_flags": 0,
        "hitbox_flags": 0,
        "sprite_variant": 0,
        "ground_status": 0,
        "inertia": 0,
        "ignore_hits_countdown": 0,
        "flash_countdown": 0,
        "options1": 0,
        "load_order": 0,
        "lifted_state": 0,
        "power_recoil": 0,
        "falling_target_x": 0,
        "falling_target_y": 0,
        "dropped_item": 0,
        "thrown_direction": 0,
        "private": {
            "state1": 0,
            "state2": 0,
            "state3": 0,
            "state4": 0,
            "state5": 0,
            "countdown1": 0,
            "countdown2": 0,
            "countdown3": 0,
            "transition_countdown": 0,
            "slow_transition_countdown": 0,
        },
    }
    return entity


def empty_ladx_state(*, backend: str = "unknown") -> dict[str, Any]:
    """Return a complete schema-v3 state with stable types and lengths."""

    world = {
        "is_indoor": 0,
        "map_id": 0,
        "room": 0,
        "indoor_room": 0,
        "room_status": 0,
        "is_side_scrolling": 0,
        "scroll_x": 0,
        "scroll_y": 0,
    }
    inventory = {
        "items": [0] * INVENTORY_SLOT_COUNT,
        "b_button_item": 0,
        "a_button_item": 0,
        "has_flippers": 0,
        "has_medicine": 0,
        "trade_sequence_item": 0,
        "exchanging_trade_sequence_item": 0,
        "seashells": 0,
        "golden_leaves": 0,
        "has_tail_key": 0,
        "has_angler_key": 0,
        "has_face_key": 0,
        "has_bird_key": 0,
        "power_bracelet_level": 0,
        "shield_level": 0,
        "sword_level": 0,
        "arrows": 0,
        "bombs": 0,
        "magic_powder": 0,
        "max_arrows": 0,
        "max_bombs": 0,
        "max_magic_powder": 0,
        "ocarina_song_flags": 0,
        "selected_song_index": 0,
        "has_toadstool": 0,
        "boomerang_traded_item": 0,
        "selection_index": 0,
    }
    player = {
        "kind": "player",
        "slot": "player",
        "enabled": True,
        "type": "LINK",
        "type_name": "LINK",
        "category": "player",
        "x": 0,
        "y": 0,
        "z": 0,
        "final_x": 0,
        "final_y": 0,
        "speed_x": 0,
        "speed_y": 0,
        "velocity_z": 0,
        "direction": 0,
        "motion_state": 0,
        "animation_state": 0,
        "ground_status": 0,
        "physics_modifier": 0,
        "interactive_motion_blocked": 0,
        "room_position": 0,
        "final_room_position": 0,
        "health": {"current": 0, "max": 0},
        "magic": {"current": None},
        "resources": {"magic_powder": 0},
        "inventory": inventory,
    }
    room = {
        "objects_runtime": [0] * ROOM_OBJECT_COUNT,
        "objects_area_raw": [0] * ROOM_OBJECT_AREA_COUNT,
        "object_summary": [],
        "dungeon_minimap": [0] * 0x40,
        "status_tables": {
            "overworld": [0] * 0x100,
            "indoor_a": [0] * 0x100,
            "indoor_b": [0] * 0x100,
            "color_dungeon": [0] * 0x20,
        },
    }
    progress = {
        "profile": {"name_codes": [0] * 5, "death_count_bytes": [0] * 3, "death_count": 0},
        "health": {"current": 0, "max_hearts": 0, "heart_pieces": 0},
        "currency": {"rupees": 0, "rupees_high": 0, "rupees_low": 0},
        "collections": {
            "seashells": 0,
            "golden_leaves": 0,
            "instruments": [0] * 8,
            "photos_flags": [0, 0],
            "photos": [False] * 12,
        },
        "keys": {"tail": 0, "angler": 0, "face": 0, "bird": 0},
        "dungeons": {
            "item_flags": [0] * (DUNGEON_COUNT * DUNGEON_ITEM_FIELD_COUNT),
            "items": [[0] * DUNGEON_ITEM_FIELD_COUNT for _ in range(DUNGEON_COUNT)],
            "current_items": [0] * DUNGEON_ITEM_FIELD_COUNT,
            "color_items": [0] * DUNGEON_ITEM_FIELD_COUNT,
            "small_keys": 0,
            "eagle_tower_pillars": 0,
        },
        "quest": {
            "trade_sequence_item": 0,
            "exchanging_trade_sequence_item": 0,
            "has_toadstool": 0,
            "has_stolen_from_shop": 0,
            "is_thief": 0,
            "richard_spoken": 0,
            "tarin_state": 0,
            "bow_wow_state": 0,
            "marin_following": 0,
            "marin_in_animal_village": 0,
            "ghost_following": 0,
            "ghost_seeks_grave": 0,
            "rooster_following": 0,
        },
        "spawn": {
            "is_indoor": 0,
            "map_id": 0,
            "room": 0,
            "x": 0,
            "y": 0,
            "indoor_room": 0,
        },
        "equipment": {"tunic_type": 0},
    }
    effects = {
        "magic_cost_modifier": None,
        "invincibility_counter": 0,
        "is_gel_clinging": 0,
        "slow_walking_speed": 0,
        "is_using_spin_attack": 0,
        "sword_charge": 0,
        "is_using_shield": 0,
        "screen_shake_countdown": 0,
        "is_shooting_arrow": 0,
        "has_placed_bomb": 0,
        "active_projectile_count": 0,
        "bomb_arrow_cooldown": 0,
        "latest_dropped_bomb_entity_slot": 0,
        "latest_shot_arrow_entity_slot": 0,
        "active_power_up": 0,
        "add_rupee_buffer_high": 0,
        "add_rupee_buffer_low": 0,
        "subtract_rupee_buffer_high": 0,
        "subtract_rupee_buffer_low": 0,
        "add_health_buffer": 0,
        "subtract_health_buffer": 0,
    }
    flags = {
        "gameplay_type": 0,
        "gameplay_subtype": 0,
        "inventory_selection": 0,
        "kill_count": 0,
        "torches_count": 0,
        "color_dungeon_tombstones": 0,
        "wind_fish_maze_offset": 0,
    }
    state = {
        "meta": {
            "schema_name": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "game": "ladx",
            "platform": "gbc",
            "rom_version": "LADX-US-1.0",
            "backend": backend,
            "frame": 0,
            "capabilities": [
                "map.location",
                "map.room_objects",
                "map.room_status",
                "sprites.player",
                "sprites.slots",
                "inventory",
                "progress.collections",
                "progress.dungeons",
                "progress.quest",
                "effects",
                "raw.entity_tables",
            ],
        },
        "map": {"location": world, "room": room, "object_summary": room["object_summary"]},
        "sprites": {
            "player": player,
            "slots": {f"slot_{slot:02X}": _empty_entity(slot) for slot in range(ENTITY_SLOT_COUNT)},
            "active": [],
            "by_category": {},
        },
        "progress": progress,
        "effects": effects,
        "flags": flags,
        "raw": {"entity_tables": {}},
        # Compatibility aliases. These reference the same dictionaries after extraction.
        "world": world,
        "player": player,
        "inventory": inventory,
        "entities": [],
        "room": room,
    }
    return state


def complete_ladx_state(state: dict[str, Any]) -> dict[str, Any]:
    """Zero-fill any missing v3 fields without overwriting extracted values."""

    defaults = empty_ladx_state(backend=str(state.get("meta", {}).get("backend", "unknown")))
    _merge_missing(state, defaults)
    state["meta"]["schema_name"] = SCHEMA_NAME
    state["meta"]["schema_version"] = SCHEMA_VERSION
    return state


def validate_state_schema(state: Mapping[str, Any]) -> list[str]:
    """Return structural schema violations; an empty list means valid v3 state."""

    errors: list[str] = []
    if state.get("meta", {}).get("schema_name") != SCHEMA_NAME:
        errors.append("meta.schema_name")
    if state.get("meta", {}).get("schema_version") != SCHEMA_VERSION:
        errors.append("meta.schema_version")
    expected_lengths = {
        "map.room.objects_runtime": ROOM_OBJECT_COUNT,
        "map.room.objects_area_raw": ROOM_OBJECT_AREA_COUNT,
        "map.room.dungeon_minimap": 0x40,
        "map.room.status_tables.overworld": 0x100,
        "map.room.status_tables.indoor_a": 0x100,
        "map.room.status_tables.indoor_b": 0x100,
        "map.room.status_tables.color_dungeon": 0x20,
        "sprites.player.inventory.items": INVENTORY_SLOT_COUNT,
        "progress.collections.instruments": 8,
        "progress.collections.photos": 12,
        "progress.dungeons.item_flags": DUNGEON_COUNT * DUNGEON_ITEM_FIELD_COUNT,
        "progress.dungeons.items": DUNGEON_COUNT,
        "progress.dungeons.current_items": DUNGEON_ITEM_FIELD_COUNT,
        "progress.dungeons.color_items": DUNGEON_ITEM_FIELD_COUNT,
    }
    for path, length in expected_lengths.items():
        value = _path(state, path)
        if not isinstance(value, (list, tuple)) or len(value) != length:
            errors.append(f"{path}[{length}]")
    slots = _path(state, "sprites.slots")
    expected_slots = {f"slot_{slot:02X}" for slot in range(ENTITY_SLOT_COUNT)}
    if not isinstance(slots, Mapping) or set(slots) != expected_slots:
        errors.append("sprites.slots[slot_00..slot_0F]")
    return errors


def assert_state_schema(state: Mapping[str, Any]) -> None:
    errors = validate_state_schema(state)
    if errors:
        raise ValueError("Invalid semantic state schema: " + ", ".join(errors))


def _merge_missing(target: dict[str, Any], defaults: Mapping[str, Any]) -> None:
    for key, default in defaults.items():
        if key not in target:
            target[key] = deepcopy(default)
        elif isinstance(default, Mapping) and isinstance(target[key], dict):
            _merge_missing(target[key], default)


def _path(root: Mapping[str, Any], dotted: str) -> Any:
    current: Any = root
    for part in dotted.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current
