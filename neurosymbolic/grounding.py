"""Ground Zelda semantic-state schema v3 into a finite logical structure.

The formal signature lives in Prolog. This module supplies its interpretation:
typed domain terms and ground atoms for one immutable emulator situation.
Every atom retains the schema path that supplied its evidence so logical
conclusions remain auditable.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Any, TypeAlias

from zelda_env.actions import DEFAULT_ACTIONS, ActionSpec
from zelda_env.schema import SCHEMA_NAME, SCHEMA_VERSION, assert_state_schema


JsonScalar: TypeAlias = str | int | float | bool | None
GroundValue: TypeAlias = str | int | float | bool
CANONICAL_ROOTS = ("meta", "map", "sprites", "progress", "effects", "flags", "raw")
STABLE_ROOTS = ("meta", "map", "sprites", "progress", "effects", "flags")
_PATH_PART = re.compile(r"([^.\[\]]+)|\[(\d+)\]")
_SAFE_TERM = re.compile(r"[^a-zA-Z0-9_]+")


@dataclass(frozen=True)
class DomainTerm:
    """One typed object in a situation-specific domain of discourse."""

    name: str
    sort: str
    source_path: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "sort": self.sort,
            "source_path": self.source_path,
        }


@dataclass(frozen=True)
class GroundAtom:
    """One grounded predicate with provenance and epistemic status."""

    predicate: str
    arguments: tuple[GroundValue, ...]
    truth: str = "true"
    confidence: float = 1.0
    source_path: str = ""
    evidence: str = "semantic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate": self.predicate,
            "arguments": list(self.arguments),
            "truth": self.truth,
            "confidence": self.confidence,
            "source_path": self.source_path,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class GroundedInterpretation:
    """A finite interpretation of the Zelda language for one situation."""

    situation: str
    schema_name: str
    schema_version: int
    domain: tuple[DomainTerm, ...]
    atoms: tuple[GroundAtom, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "situation": self.situation,
            "schema_name": self.schema_name,
            "schema_version": self.schema_version,
            "domain": [term.to_dict() for term in self.domain],
            "atoms": [atom.to_dict() for atom in self.atoms],
            "domain_size": len(self.domain),
            "atom_count": len(self.atoms),
        }


class SchemaV3Grounder:
    """Construct deterministic finite domains and atoms from schema v3."""

    def __init__(
        self,
        *,
        actions: tuple[ActionSpec, ...] = DEFAULT_ACTIONS,
        include_raw: bool = True,
    ) -> None:
        self.actions = actions
        self.include_raw = bool(include_raw)

    def ground(
        self,
        state: Mapping[str, Any],
        situation: str,
    ) -> GroundedInterpretation:
        """Ground one complete state without mutating the input mapping."""

        assert_state_schema(state)
        situation = safe_term(situation, prefix="situation")
        domain: dict[tuple[str, str], DomainTerm] = {}
        atoms: list[GroundAtom] = []

        def add_term(name: str, sort: str, source: str) -> str:
            name = safe_term(name, prefix=sort)
            domain.setdefault((sort, name), DomainTerm(name, sort, source))
            return name

        def add_atom(
            predicate: str,
            *arguments: GroundValue,
            truth: str = "true",
            confidence: float = 1.0,
            source: str = "",
            evidence: str = "semantic",
        ) -> None:
            atoms.append(
                GroundAtom(
                    safe_term(predicate, prefix="predicate"),
                    tuple(arguments),
                    truth,
                    float(confidence),
                    source,
                    evidence,
                )
            )

        add_term(situation, "situation", "meta.frame")
        link = add_term("link", "agent", "sprites.player")

        roots = CANONICAL_ROOTS if self.include_raw else STABLE_ROOTS
        for root_name in roots:
            root_value = state.get(root_name)
            for path, value in flatten_schema(root_value, root_name):
                evidence = "raw" if path.startswith("raw.") else "semantic"
                grounded, truth, confidence = ground_scalar(value)
                add_atom(
                    "schema_value",
                    path,
                    grounded,
                    truth=truth,
                    confidence=confidence,
                    source=path,
                    evidence=evidence,
                )

        meta = _mapping(state.get("meta"))
        for index, capability in enumerate(_sequence(meta.get("capabilities"))):
            if not isinstance(capability, str):
                continue
            term = add_term(f"capability_{capability}", "capability", f"meta.capabilities[{index}]")
            add_atom(
                "capability",
                term,
                capability,
                source=f"meta.capabilities[{index}]",
            )

        location = _mapping(_mapping(state.get("map")).get("location"))
        room = add_term(
            term_id(
                "room",
                location.get("is_indoor", "unknown"),
                location.get("map_id", "unknown"),
                location.get("room", "unknown"),
            ),
            "room",
            "map.location",
        )
        current_location = add_term(
            term_id(
                "location",
                location.get("is_indoor", "unknown"),
                location.get("map_id", "unknown"),
                location.get("room", "unknown"),
            ),
            "location",
            "map.location",
        )
        add_atom("current_room", room, source="map.location.room")
        add_atom("current_location", current_location, source="map.location")
        add_atom(
            "location_identity",
            current_location,
            _integer_or_unknown(location.get("is_indoor")),
            _integer_or_unknown(location.get("map_id")),
            _integer_or_unknown(location.get("room")),
            source="map.location",
        )

        player = _mapping(_mapping(state.get("sprites")).get("player"))
        add_atom("player", link, source="sprites.player")
        add_atom(
            "player_position",
            link,
            _integer_or_unknown(player.get("x")),
            _integer_or_unknown(player.get("y")),
            _integer_or_unknown(player.get("z")),
            source="sprites.player",
        )
        health = _mapping(player.get("health"))
        add_atom(
            "player_health",
            link,
            _integer_or_unknown(health.get("current")),
            _integer_or_unknown(health.get("max")),
            source="sprites.player.health",
        )
        add_atom(
            "player_direction",
            link,
            _integer_or_unknown(player.get("direction")),
            source="sprites.player.direction",
        )

        inventory = _mapping(player.get("inventory"))
        for index, item_id in enumerate(_sequence(inventory.get("items"))):
            slot = add_term(
                f"inventory_slot_{index:02d}",
                "inventory_slot",
                f"sprites.player.inventory.items[{index}]",
            )
            numeric_item = _integer_or_unknown(item_id)
            add_atom(
                "inventory_slot",
                link,
                slot,
                index,
                numeric_item,
                source=f"sprites.player.inventory.items[{index}]",
            )
            if isinstance(item_id, int) and item_id:
                item = add_term(
                    f"item_kind_{item_id:02x}",
                    "item_kind",
                    f"sprites.player.inventory.items[{index}]",
                )
                add_atom(
                    "inventory_item",
                    link,
                    slot,
                    item,
                    item_id,
                    source=f"sprites.player.inventory.items[{index}]",
                )
        for button, field in (("a", "a_button_item"), ("b", "b_button_item")):
            add_atom(
                "equipped_item",
                link,
                button,
                _integer_or_unknown(inventory.get(field)),
                source=f"sprites.player.inventory.{field}",
            )

        map_room = _mapping(_mapping(state.get("map")).get("room"))
        tiles = _sequence(map_room.get("objects_runtime"))
        for index, tile_id in enumerate(tiles):
            add_atom(
                "room_object",
                room,
                index,
                _integer_or_unknown(tile_id),
                source=f"map.room.objects_runtime[{index}]",
            )
            if index < 16 * 8:
                row, column = divmod(index, 16)
                cell = add_term(
                    term_id("cell", room, f"r{row:02d}", f"c{column:02d}"),
                    "cell",
                    f"map.room.objects_runtime[{index}]",
                )
                add_atom(
                    "room_cell",
                    room,
                    cell,
                    row,
                    column,
                    _integer_or_unknown(tile_id),
                    source=f"map.room.objects_runtime[{index}]",
                )

        slots = _mapping(_mapping(state.get("sprites")).get("slots"))
        for slot_name in sorted(slots):
            entity = _mapping(slots[slot_name])
            slot = _integer_or_unknown(entity.get("slot"))
            entity_type = _integer_or_unknown(entity.get("type"))
            entity_term = add_term(
                term_id("sprite", situation, slot_name, entity_type),
                "sprite",
                f"sprites.slots.{slot_name}",
            )
            add_atom(
                "sprite",
                entity_term,
                slot,
                entity_type,
                bool(entity.get("enabled", False)),
                source=f"sprites.slots.{slot_name}",
            )
            add_atom(
                "sprite_category",
                entity_term,
                _string_or_unknown(entity.get("category")),
                source=f"sprites.slots.{slot_name}.category",
            )
            add_atom(
                "sprite_position",
                entity_term,
                _integer_or_unknown(entity.get("x")),
                _integer_or_unknown(entity.get("y")),
                _integer_or_unknown(entity.get("z")),
                source=f"sprites.slots.{slot_name}",
            )
            add_atom(
                "sprite_status",
                entity_term,
                _integer_or_unknown(entity.get("status")),
                _string_or_unknown(entity.get("status_name")),
                source=f"sprites.slots.{slot_name}.status",
            )

        for root_name, predicate in (
            ("progress", "progress_value"),
            ("effects", "effect_value"),
            ("flags", "flag_value"),
        ):
            for path, value in flatten_schema(state.get(root_name), root_name):
                grounded, truth, confidence = ground_scalar(value)
                add_atom(
                    predicate,
                    path,
                    grounded,
                    truth=truth,
                    confidence=confidence,
                    source=path,
                )

        if self.include_raw:
            entity_tables = _mapping(_mapping(state.get("raw")).get("entity_tables"))
            for table_name in sorted(entity_tables):
                table = _sequence(entity_tables[table_name])
                table_term = add_term(
                    f"raw_table_{table_name}",
                    "raw_table",
                    f"raw.entity_tables.{table_name}",
                )
                for slot, value in enumerate(table):
                    add_atom(
                        "raw_entity_value",
                        table_term,
                        slot,
                        _integer_or_unknown(value),
                        source=f"raw.entity_tables.{table_name}[{slot}]",
                        evidence="raw",
                    )

        for index, action in enumerate(self.actions):
            action_term = add_term(
                term_id("action", index, action.name),
                "primitive_action",
                f"actions[{index}]",
            )
            add_atom(
                "primitive_action",
                action_term,
                index,
                action.name.lower(),
                source=f"actions[{index}]",
            )
            for button in sorted(action.buttons):
                add_atom(
                    "action_button",
                    action_term,
                    button.lower(),
                    source=f"actions[{index}].buttons",
                )

        return GroundedInterpretation(
            situation=situation,
            schema_name=str(meta.get("schema_name", SCHEMA_NAME)),
            schema_version=int(meta.get("schema_version", SCHEMA_VERSION)),
            domain=tuple(domain.values()),
            atoms=tuple(atoms),
        )


def canonical_schema_state(
    state: Mapping[str, Any],
    *,
    include_raw: bool = True,
) -> dict[str, Any]:
    """Return a detached canonical schema tree without compatibility aliases."""

    roots = CANONICAL_ROOTS if include_raw else STABLE_ROOTS
    return {name: deepcopy(state.get(name)) for name in roots}


def flatten_schema(value: Any, path: str) -> Iterator[tuple[str, JsonScalar]]:
    """Yield deterministic indexed paths for every JSON scalar leaf."""

    if isinstance(value, Mapping):
        for key in sorted(value, key=str):
            child = f"{path}.{key}" if path else str(key)
            yield from flatten_schema(value[key], child)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child_value in enumerate(value):
            yield from flatten_schema(child_value, f"{path}[{index}]")
    elif value is None or isinstance(value, (str, int, float, bool)):
        yield path, value
    else:
        yield path, str(value)


def lookup_schema_value(state: Mapping[str, Any], path: str) -> Any:
    """Resolve one canonical dotted/indexed schema path."""

    current: Any = state
    position = 0
    for match in _PATH_PART.finditer(path):
        if match.start() != position and path[position : match.start()] != ".":
            raise KeyError(path)
        key, index = match.groups()
        if key is not None:
            if not isinstance(current, Mapping) or key not in current:
                raise KeyError(path)
            current = current[key]
        else:
            if (
                not isinstance(current, Sequence)
                or isinstance(current, (str, bytes, bytearray))
            ):
                raise KeyError(path)
            numeric = int(index)
            if numeric >= len(current):
                raise KeyError(path)
            current = current[numeric]
        position = match.end()
    if position != len(path):
        raise KeyError(path)
    return current


def ground_scalar(value: JsonScalar) -> tuple[GroundValue, str, float]:
    """Map a JSON scalar into the explicit three-valued grounding contract."""

    if value is None:
        return "unknown", "unknown", 0.0
    if isinstance(value, (str, int, float, bool)):
        return value, "true", 1.0
    return str(value), "true", 1.0


def safe_term(value: Any, *, prefix: str = "term") -> str:
    """Return a deterministic lowercase Prolog-safe identifier."""

    text = _SAFE_TERM.sub("_", str(value).strip()).strip("_").lower()
    if not text:
        text = prefix
    if text[0].isdigit():
        text = f"{prefix}_{text}"
    return text


def term_id(prefix: str, *parts: Any) -> str:
    return safe_term("_".join([prefix, *(str(part) for part in parts)]), prefix=prefix)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> Sequence[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    return ()


def _integer_or_unknown(value: Any) -> int | str:
    return int(value) if isinstance(value, (int, bool)) else "unknown"


def _string_or_unknown(value: Any) -> str:
    return str(value).lower() if value is not None else "unknown"
