"""Reward helpers built on the generic semantic state schema."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping


State = Mapping[str, Any]
RewardEvaluator = Callable[[State, State, int], float]


@dataclass(frozen=True)
class CustomRewardTerm:
    """A named reward component evaluated on one semantic transition."""

    name: str
    evaluate: RewardEvaluator


@dataclass(frozen=True)
class SchemaRewardConfig:
    """Common reward choices backed by stable ``docs/state_schema.md`` paths.

    Every coefficient defaults to zero except the step and health/death terms.
    This makes enabling a semantic signal an explicit experiment decision.
    Mapping keys are documented in ``docs/training.md``.
    """

    step_penalty: float = -0.001
    new_room_reward: float = 0.0
    changed_map_tile_reward: float = 0.0
    map_object_deltas: Mapping[int, float] = field(default_factory=dict)
    removed_sprite_reward: float = 0.0
    removed_sprite_categories: Mapping[str, float] = field(default_factory=dict)
    sprite_status_entries: Mapping[int, float] = field(default_factory=dict)
    new_inventory_item_reward: float = 0.0
    inventory_deltas: Mapping[str, float] = field(default_factory=dict)
    player_deltas: Mapping[str, float] = field(default_factory=dict)
    health_lost_per_heart: float = -0.25
    health_gained_per_heart: float = 0.0
    death_penalty: float = -1.0
    health_units_per_heart: float = 8.0
    room_tile_count: int = 128


def define_reward_function(
    config: SchemaRewardConfig,
    custom_terms: tuple[CustomRewardTerm, ...] = (),
):
    """Return a ``ZeldaEnv`` reward callback using public semantic state only.

    Room-local tile and sprite terms are suppressed during room transitions so
    unloading a room cannot masquerade as destroying objects or enemies.
    """

    names = [term.name for term in custom_terms]
    if len(names) != len(set(names)):
        raise ValueError("Custom reward term names must be unique")
    if config.health_units_per_heart <= 0:
        raise ValueError("health_units_per_heart must be positive")
    if config.room_tile_count <= 0:
        raise ValueError("room_tile_count must be positive")

    def reward_function(
        prev_info: dict[str, Any] | None,
        info: dict[str, Any],
        action: int,
    ) -> tuple[float, dict[str, float]]:
        current = _stable_state(info)
        terms: dict[str, float] = {"step": float(config.step_penalty)}
        if prev_info is None:
            return float(sum(terms.values())), terms
        previous = _stable_state(prev_info)
        previous_location = _stable_location(previous)
        current_location = _stable_location(current)
        same_room = previous_location == current_location

        if not same_room:
            _add_term(terms, "new_room", config.new_room_reward)

        if same_room:
            previous_tiles = _room_tiles(previous, config.room_tile_count)
            current_tiles = _room_tiles(current, config.room_tile_count)
            changed = sum(left != right for left, right in zip(previous_tiles, current_tiles))
            changed += abs(len(previous_tiles) - len(current_tiles))
            _add_term(
                terms,
                "changed_map_tiles",
                changed * config.changed_map_tile_reward,
            )

            previous_counts, current_counts = Counter(previous_tiles), Counter(current_tiles)
            for object_id, coefficient in config.map_object_deltas.items():
                delta = current_counts[int(object_id)] - previous_counts[int(object_id)]
                _add_term(terms, f"map_object_{int(object_id):02X}", delta * coefficient)

            removed = _removed_sprites(previous, current)
            _add_term(terms, "removed_sprites", len(removed) * config.removed_sprite_reward)
            for category, coefficient in config.removed_sprite_categories.items():
                count = sum(entity.get("category") == category for entity in removed)
                _add_term(terms, f"removed_sprite_{category}", count * coefficient)

            for status, coefficient in config.sprite_status_entries.items():
                count = _status_entries(previous, current, int(status))
                _add_term(terms, f"sprite_status_{int(status):02X}", count * coefficient)

        previous_inventory = _inventory(previous)
        current_inventory = _inventory(current)
        previous_items = previous_inventory.get("items", ())
        current_items = current_inventory.get("items", ())
        if isinstance(previous_items, (list, tuple)) and isinstance(current_items, (list, tuple)):
            gained = sum(
                _number(before) == 0 and _number(after) != 0
                for before, after in zip(previous_items, current_items)
            )
            _add_term(
                terms,
                "new_inventory_items",
                gained * config.new_inventory_item_reward,
            )
        for field_name, coefficient in config.inventory_deltas.items():
            delta = _number(_path(current_inventory, field_name)) - _number(
                _path(previous_inventory, field_name)
            )
            _add_term(terms, f"inventory_{field_name.replace('.', '_')}", delta * coefficient)

        previous_player = _player(previous)
        current_player = _player(current)
        for field_name, coefficient in config.player_deltas.items():
            delta = _number(_path(current_player, field_name)) - _number(
                _path(previous_player, field_name)
            )
            _add_term(terms, f"player_{field_name.replace('.', '_')}", delta * coefficient)

        previous_health = _number(_path(previous_player, "health.current"))
        current_health = _number(_path(current_player, "health.current"))
        lost_hearts = max(0.0, previous_health - current_health) / config.health_units_per_heart
        gained_hearts = max(0.0, current_health - previous_health) / config.health_units_per_heart
        _add_term(terms, "health_lost", lost_hearts * config.health_lost_per_heart)
        _add_term(terms, "health_gained", gained_hearts * config.health_gained_per_heart)
        if previous_health > 0 and current_health <= 0:
            _add_term(terms, "death", config.death_penalty)

        for custom in custom_terms:
            _add_term(terms, custom.name, custom.evaluate(previous, current, int(action)))
        return float(sum(terms.values())), terms

    return reward_function


def default_progress_reward(
    prev_info: dict[str, Any] | None,
    info: dict[str, Any],
    action: int,
    *,
    step_penalty: float = -0.001,
    new_room_reward: float = 0.05,
    damage_penalty_per_health_unit: float = -0.02,
    death_penalty: float = -1.0,
) -> tuple[float, dict[str, Any]]:
    """Small baseline reward using only generic `info["state"]` fields."""

    reward = step_penalty
    terms: dict[str, float] = {"step": step_penalty}
    state = info.get("state", {})
    player = state.get("player", {})
    world = state.get("world", {})
    health = player.get("health", {}).get("current")

    if prev_info is not None:
        prev_state = prev_info.get("state", {})
        prev_world = prev_state.get("world", {})
        prev_player = prev_state.get("player", {})
        if _location_key(world) != _location_key(prev_world):
            reward += new_room_reward
            terms["new_room"] = new_room_reward
        prev_health = prev_player.get("health", {}).get("current")
        if isinstance(prev_health, int) and isinstance(health, int) and health < prev_health:
            delta = prev_health - health
            penalty = delta * damage_penalty_per_health_unit
            reward += penalty
            terms["damage"] = penalty

    if health == 0:
        reward += death_penalty
        terms["death"] = death_penalty

    return reward, terms


def _location_key(world: dict[str, Any]) -> tuple[Any, Any, Any]:
    return world.get("is_indoor"), world.get("map_id"), world.get("room")


def _stable_state(info: Mapping[str, Any]) -> State:
    state = info.get("state", {})
    return state if isinstance(state, Mapping) else {}


def _stable_location(state: State) -> tuple[Any, Any, Any]:
    location = _path(state, "map.location")
    if not isinstance(location, Mapping):
        location = state.get("world", {})
    return location.get("is_indoor"), location.get("map_id"), location.get("room")


def _room_tiles(state: State, limit: int) -> list[int]:
    values = _path(state, "map.room.objects_runtime")
    if not isinstance(values, (list, tuple)):
        values = _path(state, "room.objects_runtime")
    if not isinstance(values, (list, tuple)):
        return []
    return [int(value) for value in values[:limit] if isinstance(value, int)]


def _player(state: State) -> Mapping[str, Any]:
    player = _path(state, "sprites.player")
    if not isinstance(player, Mapping):
        player = state.get("player", {})
    return player if isinstance(player, Mapping) else {}


def _inventory(state: State) -> Mapping[str, Any]:
    inventory = _path(state, "sprites.player.inventory")
    if not isinstance(inventory, Mapping):
        inventory = state.get("inventory", {})
    return inventory if isinstance(inventory, Mapping) else {}


def _slots(state: State) -> Mapping[str, Any]:
    slots = _path(state, "sprites.slots")
    return slots if isinstance(slots, Mapping) else {}


def _removed_sprites(previous: State, current: State) -> list[Mapping[str, Any]]:
    before, after = _slots(previous), _slots(current)
    removed = []
    for slot, entity in before.items():
        if not isinstance(entity, Mapping) or not entity.get("enabled", False):
            continue
        next_entity = after.get(slot, {})
        if not isinstance(next_entity, Mapping):
            next_entity = {}
        if not next_entity.get("enabled", False) or next_entity.get("type") != entity.get("type"):
            removed.append(entity)
    return removed


def _status_entries(previous: State, current: State, status: int) -> int:
    before, after = _slots(previous), _slots(current)
    count = 0
    for slot, entity in after.items():
        if not isinstance(entity, Mapping) or entity.get("status") != status:
            continue
        previous_entity = before.get(slot, {})
        if not isinstance(previous_entity, Mapping):
            previous_entity = {}
        same_entity = previous_entity.get("type") == entity.get("type")
        if same_entity and previous_entity.get("status") != status:
            count += 1
    return count


def _path(root: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = root
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def _number(value: Any) -> float:
    return float(value) if isinstance(value, (bool, int, float)) else 0.0


def _add_term(terms: dict[str, float], name: str, value: float) -> None:
    value = float(value)
    if value:
        terms[name] = terms.get(name, 0.0) + value
