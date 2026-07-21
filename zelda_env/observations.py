"""Configurable policy inputs built from pixels and the public state schema.

The semantic encoder deliberately consumes only the stable ``map`` and
``sprites`` sections documented in ``docs/state_schema.md``. Raw emulator
memory and compatibility aliases never enter policy observations here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image


@dataclass(frozen=True)
class FeatureSpec:
    """One documented scalar in a semantic feature vector."""

    name: str
    path: str
    divisor: float
    low: float = 0.0
    high: float = 1.0


MAP_FEATURES = (
    FeatureSpec("is_indoor", "map.location.is_indoor", 1),
    FeatureSpec("map_id", "map.location.map_id", 255),
    FeatureSpec("room", "map.location.room", 255),
    FeatureSpec("is_side_scrolling", "map.location.is_side_scrolling", 1),
    FeatureSpec("scroll_x", "map.location.scroll_x", 255),
    FeatureSpec("scroll_y", "map.location.scroll_y", 255),
)

PLAYER_FEATURES = (
    FeatureSpec("x", "sprites.player.x", 255),
    FeatureSpec("y", "sprites.player.y", 255),
    FeatureSpec("z", "sprites.player.z", 255),
    FeatureSpec("final_x", "sprites.player.final_x", 255),
    FeatureSpec("final_y", "sprites.player.final_y", 255),
    FeatureSpec("speed_x", "sprites.player.speed_x", 128, -1, 1),
    FeatureSpec("speed_y", "sprites.player.speed_y", 128, -1, 1),
    FeatureSpec("velocity_z", "sprites.player.velocity_z", 128, -1, 1),
    FeatureSpec("direction", "sprites.player.direction", 3),
    FeatureSpec("motion_state", "sprites.player.motion_state", 255),
    FeatureSpec("animation_state", "sprites.player.animation_state", 255),
    FeatureSpec("ground_status", "sprites.player.ground_status", 255),
    FeatureSpec("physics_modifier", "sprites.player.physics_modifier", 255),
    FeatureSpec("interactive_motion_blocked", "sprites.player.interactive_motion_blocked", 1),
    FeatureSpec("room_position", "sprites.player.room_position", 255),
    FeatureSpec("final_room_position", "sprites.player.final_room_position", 255),
    FeatureSpec("health_current", "sprites.player.health.current", 255),
    FeatureSpec("max_hearts", "sprites.player.health.max", 20),
    FeatureSpec("magic_powder", "sprites.player.resources.magic_powder", 99),
)

INVENTORY_FEATURES = (
    FeatureSpec("b_button_item", "sprites.player.inventory.b_button_item", 255),
    FeatureSpec("a_button_item", "sprites.player.inventory.a_button_item", 255),
    FeatureSpec("has_flippers", "sprites.player.inventory.has_flippers", 1),
    FeatureSpec("has_medicine", "sprites.player.inventory.has_medicine", 1),
    FeatureSpec("trade_sequence_item", "sprites.player.inventory.trade_sequence_item", 255),
    FeatureSpec(
        "exchanging_trade_sequence_item",
        "sprites.player.inventory.exchanging_trade_sequence_item",
        2,
    ),
    FeatureSpec("seashells", "sprites.player.inventory.seashells", 99),
    FeatureSpec("golden_leaves", "sprites.player.inventory.golden_leaves", 6),
    FeatureSpec("has_tail_key", "sprites.player.inventory.has_tail_key", 1),
    FeatureSpec("has_angler_key", "sprites.player.inventory.has_angler_key", 1),
    FeatureSpec("has_face_key", "sprites.player.inventory.has_face_key", 1),
    FeatureSpec("has_bird_key", "sprites.player.inventory.has_bird_key", 1),
    FeatureSpec("power_bracelet_level", "sprites.player.inventory.power_bracelet_level", 3),
    FeatureSpec("shield_level", "sprites.player.inventory.shield_level", 3),
    FeatureSpec("sword_level", "sprites.player.inventory.sword_level", 3),
    FeatureSpec("arrows", "sprites.player.inventory.arrows", 99),
    FeatureSpec("bombs", "sprites.player.inventory.bombs", 99),
    FeatureSpec("magic_powder", "sprites.player.inventory.magic_powder", 99),
    FeatureSpec("ocarina_song_flags", "sprites.player.inventory.ocarina_song_flags", 255),
    FeatureSpec("selected_song_index", "sprites.player.inventory.selected_song_index", 7),
    FeatureSpec("has_toadstool", "sprites.player.inventory.has_toadstool", 1),
    FeatureSpec("max_arrows", "sprites.player.inventory.max_arrows", 99),
    FeatureSpec("max_bombs", "sprites.player.inventory.max_bombs", 99),
    FeatureSpec("max_magic_powder", "sprites.player.inventory.max_magic_powder", 99),
    FeatureSpec("boomerang_traded_item", "sprites.player.inventory.boomerang_traded_item", 255),
    FeatureSpec("selection_index", "sprites.player.inventory.selection_index", 11),
)

PROGRESS_FEATURES = (
    FeatureSpec("death_count", "progress.profile.death_count", 999),
    FeatureSpec("health_current", "progress.health.current", 255),
    FeatureSpec("max_hearts", "progress.health.max_hearts", 20),
    FeatureSpec("heart_pieces", "progress.health.heart_pieces", 4),
    FeatureSpec("rupees", "progress.currency.rupees", 999),
    FeatureSpec("seashells", "progress.collections.seashells", 99),
    FeatureSpec("golden_leaves", "progress.collections.golden_leaves", 6),
    FeatureSpec("tail_key", "progress.keys.tail", 1),
    FeatureSpec("angler_key", "progress.keys.angler", 1),
    FeatureSpec("face_key", "progress.keys.face", 1),
    FeatureSpec("bird_key", "progress.keys.bird", 1),
    FeatureSpec("small_keys", "progress.dungeons.small_keys", 9),
    FeatureSpec("eagle_tower_pillars", "progress.dungeons.eagle_tower_pillars", 4),
    FeatureSpec("trade_sequence_item", "progress.quest.trade_sequence_item", 255),
    FeatureSpec(
        "exchanging_trade_sequence_item",
        "progress.quest.exchanging_trade_sequence_item",
        2,
    ),
    FeatureSpec("has_toadstool", "progress.quest.has_toadstool", 1),
    FeatureSpec("has_stolen_from_shop", "progress.quest.has_stolen_from_shop", 1),
    FeatureSpec("is_thief", "progress.quest.is_thief", 1),
    FeatureSpec("richard_spoken", "progress.quest.richard_spoken", 2),
    FeatureSpec("tarin_state", "progress.quest.tarin_state", 2),
    FeatureSpec("bow_wow_state", "progress.quest.bow_wow_state", 128),
    FeatureSpec("marin_following", "progress.quest.marin_following", 1),
    FeatureSpec("marin_in_animal_village", "progress.quest.marin_in_animal_village", 1),
    FeatureSpec("ghost_following", "progress.quest.ghost_following", 1),
    FeatureSpec("ghost_seeks_grave", "progress.quest.ghost_seeks_grave", 1),
    FeatureSpec("rooster_following", "progress.quest.rooster_following", 1),
    FeatureSpec("spawn_is_indoor", "progress.spawn.is_indoor", 1),
    FeatureSpec("spawn_map_id", "progress.spawn.map_id", 255),
    FeatureSpec("spawn_room", "progress.spawn.room", 255),
    FeatureSpec("spawn_x", "progress.spawn.x", 255),
    FeatureSpec("spawn_y", "progress.spawn.y", 255),
    FeatureSpec("spawn_indoor_room", "progress.spawn.indoor_room", 255),
    FeatureSpec("tunic_type", "progress.equipment.tunic_type", 4),
)

EFFECT_FEATURES = (
    FeatureSpec("invincibility_counter", "effects.invincibility_counter", 255),
    FeatureSpec("is_gel_clinging", "effects.is_gel_clinging", 1),
    FeatureSpec("slow_walking_speed", "effects.slow_walking_speed", 255),
    FeatureSpec("is_using_spin_attack", "effects.is_using_spin_attack", 1),
    FeatureSpec("sword_charge", "effects.sword_charge", 255),
    FeatureSpec("is_using_shield", "effects.is_using_shield", 1),
    FeatureSpec("screen_shake_countdown", "effects.screen_shake_countdown", 255),
    FeatureSpec("is_shooting_arrow", "effects.is_shooting_arrow", 1),
    FeatureSpec("has_placed_bomb", "effects.has_placed_bomb", 1),
    FeatureSpec("active_projectile_count", "effects.active_projectile_count", 16),
    FeatureSpec("bomb_arrow_cooldown", "effects.bomb_arrow_cooldown", 255),
    FeatureSpec(
        "latest_dropped_bomb_entity_slot", "effects.latest_dropped_bomb_entity_slot", 15
    ),
    FeatureSpec("latest_shot_arrow_entity_slot", "effects.latest_shot_arrow_entity_slot", 15),
    FeatureSpec("active_power_up", "effects.active_power_up", 2),
    FeatureSpec("add_rupee_buffer_high", "effects.add_rupee_buffer_high", 255),
    FeatureSpec("add_rupee_buffer_low", "effects.add_rupee_buffer_low", 255),
    FeatureSpec("subtract_rupee_buffer_high", "effects.subtract_rupee_buffer_high", 255),
    FeatureSpec("subtract_rupee_buffer_low", "effects.subtract_rupee_buffer_low", 255),
    FeatureSpec("add_health_buffer", "effects.add_health_buffer", 255),
    FeatureSpec("subtract_health_buffer", "effects.subtract_health_buffer", 255),
)

FLAG_FEATURES = (
    FeatureSpec("gameplay_type", "flags.gameplay_type", 255),
    FeatureSpec("gameplay_subtype", "flags.gameplay_subtype", 255),
    FeatureSpec("inventory_selection", "flags.inventory_selection", 11),
    FeatureSpec("kill_count", "flags.kill_count", 255),
    FeatureSpec("torches_count", "flags.torches_count", 255),
    FeatureSpec("color_dungeon_tombstones", "flags.color_dungeon_tombstones", 128),
    FeatureSpec("wind_fish_maze_offset", "flags.wind_fish_maze_offset", 24),
)

SPRITE_FEATURE_NAMES = (
    "enabled",
    "type",
    "status",
    "category",
    "x",
    "y",
    "z",
    "speed_x",
    "speed_y",
    "speed_z",
    "health",
    "direction",
    "collision_flags",
    "falling_target_x",
    "falling_target_y",
    "x_sign",
    "y_sign",
    "acceleration_x",
    "acceleration_y",
    "acceleration_z",
    "state",
    "room",
    "physics_flags",
    "hitbox_flags",
    "sprite_variant",
    "ground_status",
    "inertia",
    "ignore_hits_countdown",
    "flash_countdown",
    "options1",
    "load_order",
    "lifted_state",
    "power_recoil",
    "dropped_item",
    "thrown_direction",
    "private_state1",
    "private_state2",
    "private_state3",
    "private_state4",
    "private_state5",
    "private_countdown1",
    "private_countdown2",
    "private_countdown3",
    "private_transition_countdown",
    "private_slow_transition_countdown",
)

_CATEGORY_IDS = {
    "disabled": 0,
    "enemy": 1,
    "projectile": 2,
    "item": 3,
    "npc": 4,
    "object": 5,
    "unknown": 6,
}


@dataclass(frozen=True)
class ObservationConfig:
    """Select fixed-shape policy inputs from the public state schema.

    Missing fields are zero-filled by default for cross-game portability. Set
    ``strict=True`` while developing a new extractor to turn missing scalar
    fields into immediate errors.
    """

    pixels: bool = True
    map_location: bool = False
    map_tiles: bool = False
    map_objects: bool = False
    player: bool = False
    inventory: bool = False
    sprites: bool = False
    progress: bool = False
    effects: bool = False
    flags: bool = False
    room_status: bool = False
    image_size: tuple[int, int] = (64, 64)
    map_shape: tuple[int, int] = (8, 16)
    max_sprites: int = 16
    inventory_slots: int = 12
    normalize: bool = True
    strict: bool = False

    @classmethod
    def pixel_only(cls) -> "ObservationConfig":
        return cls()

    @classmethod
    def semantic_only(cls) -> "ObservationConfig":
        return cls(
            pixels=False,
            map_location=True,
            map_tiles=True,
            map_objects=True,
            player=True,
            inventory=True,
            sprites=True,
            progress=True,
            effects=True,
            flags=True,
            room_status=True,
        )

    @classmethod
    def hybrid(cls) -> "ObservationConfig":
        return cls(
            pixels=True,
            map_location=True,
            map_tiles=True,
            map_objects=True,
            player=True,
            inventory=True,
            sprites=True,
            progress=True,
            effects=True,
            flags=True,
            room_status=True,
        )


def observation_config_for_mode(mode: str) -> ObservationConfig:
    """Return the documented preset for ``pixels``, ``semantic``, or ``hybrid``."""

    presets = {
        "pixels": ObservationConfig.pixel_only,
        "semantic": ObservationConfig.semantic_only,
        "hybrid": ObservationConfig.hybrid,
    }
    try:
        return presets[mode]()
    except KeyError as exc:
        raise ValueError(f"Unknown input mode {mode!r}; expected one of {tuple(presets)}") from exc


def define_input_space(config: ObservationConfig) -> spaces.Dict:
    """Build the exact Gymnasium observation space selected by ``config``."""

    _validate_config(config)
    selected: dict[str, gym.Space] = {}
    if config.pixels:
        width, height = config.image_size
        selected["image"] = spaces.Box(0, 255, (height, width, 3), np.uint8)
    if config.map_location:
        selected["map"] = _feature_space(MAP_FEATURES, config.normalize)
    if config.map_tiles:
        selected["map_tiles"] = _numeric_space(config.map_shape, config.normalize, 255)
        selected["map_tile_mask"] = spaces.Box(0.0, 1.0, config.map_shape, np.float32)
    if config.map_objects:
        selected["map_objects"] = _numeric_space((256,), config.normalize, 128)
    if config.player:
        selected["player"] = _feature_space(PLAYER_FEATURES, config.normalize)
    if config.inventory:
        selected["inventory"] = _feature_space(INVENTORY_FEATURES, config.normalize)
        selected["inventory_slots"] = _numeric_space(
            (config.inventory_slots,), config.normalize, 255
        )
    if config.sprites:
        selected["sprites"] = spaces.Box(
            -1.0 if config.normalize else -128.0,
            1.0 if config.normalize else 255.0,
            (config.max_sprites, len(SPRITE_FEATURE_NAMES)),
            np.float32,
        )
        selected["sprite_mask"] = spaces.Box(
            0.0, 1.0, (config.max_sprites,), np.float32
        )
    if config.progress:
        selected["progress"] = _feature_space(PROGRESS_FEATURES, config.normalize)
        selected["instruments"] = _numeric_space((8,), config.normalize, 255)
        selected["dungeon_items"] = _numeric_space((9, 5), config.normalize, 255)
        selected["photos"] = spaces.Box(0.0, 1.0, (12,), np.float32)
    if config.effects:
        selected["effects"] = _feature_space(EFFECT_FEATURES, config.normalize)
    if config.flags:
        selected["flags"] = _feature_space(FLAG_FEATURES, config.normalize)
    if config.room_status:
        selected["room_status"] = _numeric_space((4, 256), config.normalize, 255)
        selected["room_status_mask"] = spaces.Box(0.0, 1.0, (4, 256), np.float32)
    return spaces.Dict(selected)


def encode_input(
    pixels: Any,
    state_or_info: Mapping[str, Any],
    config: ObservationConfig,
) -> dict[str, np.ndarray]:
    """Encode pixels and semantic state into the fixed space from ``define_input_space``.

    ``state_or_info`` may be the state dictionary itself or an environment info
    dictionary containing ``info["state"]``.
    """

    _validate_config(config)
    state = state_or_info.get("state", state_or_info)
    if not isinstance(state, Mapping):
        raise TypeError("state_or_info must be a state mapping or contain info['state']")
    result: dict[str, np.ndarray] = {}
    if config.pixels:
        result["image"] = _resize_rgb(pixels, config.image_size)
    if config.map_location:
        result["map"] = _encode_features(state, MAP_FEATURES, config)
    if config.map_tiles or config.map_objects:
        tiles = _map_tiles(state, config)
        valid = min(len(tiles), config.map_shape[0] * config.map_shape[1])
        padded = np.zeros(config.map_shape[0] * config.map_shape[1], np.float32)
        padded[:valid] = np.asarray(tiles[:valid], np.float32)
        if config.map_tiles:
            values = padded / 255.0 if config.normalize else padded
            result["map_tiles"] = values.reshape(config.map_shape)
            mask = np.zeros_like(padded)
            mask[:valid] = 1.0
            result["map_tile_mask"] = mask.reshape(config.map_shape)
        if config.map_objects:
            counts = np.zeros(256, np.float32)
            for tile in tiles[:valid]:
                if isinstance(tile, int) and 0 <= tile <= 255:
                    counts[tile] += 1
            if config.normalize:
                counts /= max(1, config.map_shape[0] * config.map_shape[1])
            result["map_objects"] = counts
    if config.player:
        result["player"] = _encode_features(state, PLAYER_FEATURES, config)
    if config.inventory:
        result["inventory"] = _encode_features(state, INVENTORY_FEATURES, config)
        items = _get_path(state, "sprites.player.inventory.items", config.strict, [])
        slots = np.zeros(config.inventory_slots, np.float32)
        if isinstance(items, (list, tuple)):
            count = min(len(items), config.inventory_slots)
            slots[:count] = np.asarray(items[:count], np.float32)
        if config.normalize:
            slots /= 255.0
        result["inventory_slots"] = slots
    if config.sprites:
        sprites, mask = _encode_sprites(state, config)
        result["sprites"] = sprites
        result["sprite_mask"] = mask
    if config.progress:
        result["progress"] = _encode_features(state, PROGRESS_FEATURES, config)
        result["instruments"] = _fixed_values(
            state, "progress.collections.instruments", 8, config
        )
        dungeon_items = _fixed_values(
            state, "progress.dungeons.item_flags", 45, config
        )
        result["dungeon_items"] = dungeon_items.reshape(9, 5)
        photos = _get_path(state, "progress.collections.photos", config.strict, [])
        photo_values = np.zeros(12, np.float32)
        if isinstance(photos, (list, tuple)):
            photo_values[: min(12, len(photos))] = np.asarray(photos[:12], np.float32)
        result["photos"] = photo_values
    if config.effects:
        result["effects"] = _encode_features(state, EFFECT_FEATURES, config)
    if config.flags:
        result["flags"] = _encode_features(state, FLAG_FEATURES, config)
    if config.room_status:
        status = np.zeros((4, 256), np.float32)
        status_mask = np.zeros((4, 256), np.float32)
        for row, name in enumerate(("overworld", "indoor_a", "indoor_b", "color_dungeon")):
            values = _get_path(state, f"map.room.status_tables.{name}", config.strict, [])
            limit = 32 if name == "color_dungeon" else 256
            if isinstance(values, (list, tuple)):
                count = min(limit, len(values))
                status[row, :count] = np.asarray(values[:count], np.float32)
                status_mask[row, :count] = 1.0
        if config.normalize:
            status /= 255.0
        result["room_status"] = status
        result["room_status_mask"] = status_mask
    return result


class SchemaObservationWrapper(gym.ObservationWrapper):
    """Expose a configured pixel/semantic dictionary to any Gymnasium agent."""

    def __init__(self, env: gym.Env, config: ObservationConfig) -> None:
        super().__init__(env)
        self.config = config
        self.observation_space = define_input_space(config)
        self._latest_info: Mapping[str, Any] | None = None

    def reset(self, **kwargs):
        pixels, info = self.env.reset(**kwargs)
        self._latest_info = info
        return encode_input(pixels, info, self.config), info

    def step(self, action):
        pixels, reward, terminated, truncated, info = self.env.step(action)
        self._latest_info = info
        return (
            encode_input(pixels, info, self.config),
            reward,
            terminated,
            truncated,
            info,
        )


def _validate_config(config: ObservationConfig) -> None:
    if not any((
        config.pixels,
        config.map_location,
        config.map_tiles,
        config.map_objects,
        config.player,
        config.inventory,
        config.sprites,
        config.progress,
        config.effects,
        config.flags,
        config.room_status,
    )):
        raise ValueError("ObservationConfig must enable at least one input group")
    if min(*config.image_size, *config.map_shape, config.max_sprites, config.inventory_slots) <= 0:
        raise ValueError("Observation dimensions must be positive")


def _feature_space(specs: tuple[FeatureSpec, ...], normalized: bool) -> spaces.Box:
    if normalized:
        low = np.asarray([spec.low for spec in specs], np.float32)
        high = np.asarray([spec.high for spec in specs], np.float32)
    else:
        low = np.asarray([spec.low * spec.divisor for spec in specs], np.float32)
        high = np.asarray([spec.high * spec.divisor for spec in specs], np.float32)
    return spaces.Box(low, high, dtype=np.float32)


def _numeric_space(shape: tuple[int, ...], normalized: bool, high: float) -> spaces.Box:
    return spaces.Box(0.0, 1.0 if normalized else high, shape, np.float32)


def _encode_features(
    state: Mapping[str, Any],
    specs: tuple[FeatureSpec, ...],
    config: ObservationConfig,
) -> np.ndarray:
    values = []
    for spec in specs:
        value = _number(_get_path(state, spec.path, config.strict, 0))
        value = value / spec.divisor if config.normalize else value
        values.append(np.clip(value, spec.low if config.normalize else spec.low * spec.divisor,
                              spec.high if config.normalize else spec.high * spec.divisor))
    return np.asarray(values, np.float32)


def _map_tiles(state: Mapping[str, Any], config: ObservationConfig) -> list[Any]:
    tiles = _get_path(state, "map.room.objects_runtime", config.strict, [])
    if not isinstance(tiles, (list, tuple)):
        if config.strict:
            raise TypeError("map.room.objects_runtime must be a list or tuple")
        return []
    return list(tiles)


def _encode_sprites(
    state: Mapping[str, Any], config: ObservationConfig
) -> tuple[np.ndarray, np.ndarray]:
    table = np.zeros((config.max_sprites, len(SPRITE_FEATURE_NAMES)), np.float32)
    mask = np.zeros(config.max_sprites, np.float32)
    slots = _get_path(state, "sprites.slots", config.strict, {})
    if not isinstance(slots, Mapping):
        if config.strict:
            raise TypeError("sprites.slots must be a mapping")
        return table, mask
    for index in range(config.max_sprites):
        entity = slots.get(f"slot_{index:02X}", {})
        if not isinstance(entity, Mapping) or not entity.get("enabled", False):
            continue
        mask[index] = 1.0
        category = _CATEGORY_IDS.get(str(entity.get("category", "unknown")), 6)
        values = (
            1.0,
            _number(entity.get("type")),
            _number(entity.get("status")),
            float(category),
            _number(entity.get("x")),
            _number(entity.get("y")),
            _number(entity.get("z")),
            _signed(entity.get("speed_x")),
            _signed(entity.get("speed_y")),
            _signed(entity.get("speed_z")),
            _number(entity.get("health")),
            _number(entity.get("direction")),
            _number(entity.get("collision_flags")),
            _number(entity.get("falling_target_x")),
            _number(entity.get("falling_target_y")),
            _number(entity.get("x_sign")),
            _number(entity.get("y_sign")),
            _signed(entity.get("acceleration_x")),
            _signed(entity.get("acceleration_y")),
            _signed(entity.get("acceleration_z")),
            _number(entity.get("state")),
            _number(entity.get("room")),
            _number(entity.get("physics_flags")),
            _number(entity.get("hitbox_flags")),
            _number(entity.get("sprite_variant")),
            _number(entity.get("ground_status")),
            _number(entity.get("inertia")),
            _number(entity.get("ignore_hits_countdown")),
            _number(entity.get("flash_countdown")),
            _number(entity.get("options1")),
            _number(entity.get("load_order")),
            _number(entity.get("lifted_state")),
            _number(entity.get("power_recoil")),
            _number(entity.get("dropped_item")),
            _number(entity.get("thrown_direction")),
            *(_number(entity.get("private", {}).get(f"state{number}")) for number in range(1, 6)),
            *(_number(entity.get("private", {}).get(f"countdown{number}")) for number in range(1, 4)),
            _number(entity.get("private", {}).get("transition_countdown")),
            _number(entity.get("private", {}).get("slow_transition_countdown")),
        )
        row = np.asarray(values, np.float32)
        if config.normalize:
            divisors = np.asarray(
                (1, 255, 8, 6, 255, 255, 255, 128, 128, 128, 255, 3, 255, 255, 255)
                + (255, 255, 128, 128, 128)
                + (255,) * (len(SPRITE_FEATURE_NAMES) - 20),
                np.float32,
            )
            row = np.clip(row / divisors, -1.0, 1.0)
        table[index] = row
    return table, mask


def _get_path(
    root: Mapping[str, Any], path: str, strict: bool, default: Any
) -> Any:
    current: Any = root
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            if strict:
                raise KeyError(f"Missing semantic state path: {path}")
            return default
        current = current[part]
    return current


def _fixed_values(
    state: Mapping[str, Any], path: str, size: int, config: ObservationConfig
) -> np.ndarray:
    values = _get_path(state, path, config.strict, [])
    result = np.zeros(size, np.float32)
    if isinstance(values, (list, tuple)):
        count = min(size, len(values))
        result[:count] = np.asarray(values[:count], np.float32)
    if config.normalize:
        result /= 255.0
    return result


def _number(value: Any) -> float:
    return float(value) if isinstance(value, (bool, int, float)) else 0.0


def _signed(value: Any) -> float:
    number = _number(value)
    return number - 256 if number > 127 else number


def _resize_rgb(observation: Any, image_size: tuple[int, int]) -> np.ndarray:
    array = np.asarray(observation, dtype=np.uint8)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected an RGB observation, got shape {array.shape}")
    image = Image.fromarray(array, mode="RGB")
    return np.asarray(image.resize(image_size, Image.Resampling.NEAREST), np.uint8)
