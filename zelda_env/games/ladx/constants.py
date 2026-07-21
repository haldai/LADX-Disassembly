"""Small frozen metadata tables required by the LADX RL runtime.

These names were extracted from the disassembly once. Keeping the minimal
runtime table here removes any training-time dependency on assembly sources.
Unknown IDs remain valid and receive an ``UNKNOWN`` display label.
"""

from __future__ import annotations

from zelda_env.games.ladx.static_names import ENTITY_TYPE_NAMES, OBJECT_TYPE_NAMES


MAX_ENTITIES = 0x10
INVENTORY_SLOT_COUNT = 0x0C

ENTITY_STATUS_NAMES = {
    0: "ENTITY_STATUS_DISABLED",
    1: "ENTITY_STATUS_DYING",
    2: "ENTITY_STATUS_FALLING",
    3: "ENTITY_STATUS_BURNING",
    4: "ENTITY_STATUS_INIT",
    5: "ENTITY_STATUS_ACTIVE",
    6: "ENTITY_STATUS_STUNNED",
    7: "ENTITY_STATUS_LIFTED",
    8: "ENTITY_STATUS_THROWN",
}


def load_entity_type_names(_repo_root=None) -> dict[int, str]:
    """Return the frozen entity names needed by tests and the current task."""

    return dict(ENTITY_TYPE_NAMES)


def load_object_type_names(_repo_root=None) -> dict[int, str]:
    """Return best-effort labels for objects visible in the current task."""

    return dict(OBJECT_TYPE_NAMES)
