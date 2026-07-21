# Zelda Semantic State Schema v3

Schema v3 is the stable, JSON-safe runtime contract returned in
`info["state"]`. Its topology, types, fixed-length tables, and compatibility
rules are defined in `zelda_env/schema.py`. LADX RAM addresses are translated in
`zelda_env/games/ladx/memory_map.py`; policies and reward code should never read
addresses directly.

The contract is designed for whole-game curricula. A field is present even when
the current room, game phase, backend, or future Zelda implementation cannot
populate it: missing numeric data is zero-filled, missing lists retain their
documented length, and unknown names remain `null`/`UNKNOWN` without removing
the numeric ID.

## Versioning Rules

- `meta.schema_name` is `zelda.semantic_state`.
- `meta.schema_version` is `3`.
- Adding optional meaning to an existing raw/game-specific field is compatible.
- Changing a stable path, type, list length, unit, or interpretation requires a
  schema-version increase.
- Observation tensor changes are separately checkpoint-incompatible even when
  the underlying state schema remains compatible.
- `validate_state_schema()` checks required fixed shapes. Use
  `python -m zelda_env.validate_states` to validate every saved state and the
  full semantic observation wrapper.

## Top-Level Contract

| Section | Purpose |
| --- | --- |
| `meta` | schema/game/backend/version/capability metadata |
| `map` | current location, room objects, minimap, exploration/status tables |
| `sprites` | complete player and 16-slot entity state |
| `progress` | profile, health, currency, collections, keys, dungeons, quests, spawn |
| `effects` | transient combat/resource/timer state |
| `flags` | stable numeric game-flow fields not yet cross-game abstractions |
| `raw` | lossless near-RAM tables retained for debugging/schema evolution |

Schema-v2 aliases `world`, `player`, `inventory`, `entities`, and `room` remain
available. New code should use `map`, `sprites`, and `progress`. The dictionary
aliases reference the same values as their v3 locations during extraction.

## `meta`

Stable fields:

- `schema_name`, `schema_version`
- `game`, `platform`, `rom_version`, `backend`
- `frame`: emulator frame counter
- `capabilities`: populated semantic capabilities for feature negotiation

Current LADX values are `game="ladx"`, `platform="gbc"`, and
`rom_version="LADX-US-1.0"`.

## `map`

### `map.location`

| Field | Meaning |
| --- | --- |
| `is_indoor` | overworld/interior category |
| `map_id` | current layout/dungeon identifier |
| `room` | current room identifier |
| `indoor_room` | interior room coordinate/index |
| `room_status` | current room status byte |
| `is_side_scrolling` | side-view room flag |
| `scroll_x`, `scroll_y` | current camera/base scroll |

### `map.room`

- `objects_runtime`: 239 bytes from `wRoomObjects`. The first `16 × 8` values
  form the policy-facing room grid; the remainder is retained for losslessness.
- `objects_area_raw`: 256-byte surrounding object area.
- `object_summary`: counts and frozen best-effort labels per object ID.
- `dungeon_minimap`: fixed 64-byte dungeon minimap buffer.
- `status_tables.overworld`: 256 room-status bytes.
- `status_tables.indoor_a`: 256 room-status bytes.
- `status_tables.indoor_b`: 256 room-status bytes.
- `status_tables.color_dungeon`: 32 room-status bytes.

These status tables preserve opened chests, doors, cleared rooms, visited state,
and other room-local progression needed by whole-game tasks. Meanings remain
game-specific bitfields until promoted to cross-game abstractions.

## `sprites.player`

Identity fields are `kind="player"`, `slot="player"`, `enabled=true`,
`type/type_name="LINK"`, and `category="player"`.

State fields:

- Position: `x`, `y`, `z`, `final_x`, `final_y`, `room_position`,
  `final_room_position`.
- Motion: `speed_x`, `speed_y`, `velocity_z`, `direction`, `motion_state`,
  `animation_state`, `ground_status`, `physics_modifier`,
  `interactive_motion_blocked`.
- `health.current`: eighth-heart units; 8 equals one heart.
- `health.max`: maximum full hearts.
- `magic.current`: reserved cross-game field; `null` in LADX.
- `resources.magic_powder`.
- `inventory`: complete inventory contract below.

### `sprites.player.inventory`

- `items`: exactly 12 item IDs in memory slot order.
- Equipped: `b_button_item`, `a_button_item`, `selection_index`.
- Abilities/quest inventory: `has_flippers`, `has_medicine`, `has_toadstool`,
  `trade_sequence_item`, `exchanging_trade_sequence_item`,
  `boomerang_traded_item`.
- Collections: `seashells`, `golden_leaves`.
- Keys: `has_tail_key`, `has_angler_key`, `has_face_key`, `has_bird_key`.
- Equipment: `power_bracelet_level`, `shield_level`, `sword_level`.
- Consumables: `arrows`, `bombs`, `magic_powder`.
- Capacities: `max_arrows`, `max_bombs`, `max_magic_powder`.
- Ocarina: `ocarina_song_flags`, `selected_song_index`.

## `sprites.slots`

`slot_00` through `slot_0F` are always present. Disabled slots keep numeric
defaults so tensor shape does not depend on active entity count.

Every slot includes:

- Identity: `slot`, `enabled`, `type`, `type_name`, `category`, `status`,
  `status_name`.
- Position/motion: `x`, `y`, `z`, `x_sign`, `y_sign`, `speed_x`, `speed_y`,
  `speed_z`, `acceleration_x`, `acceleration_y`, `acceleration_z`, `direction`,
  `inertia`.
- Behavior/collision: `state`, `collision_flags`, `physics_flags`,
  `hitbox_flags`, `ground_status`, `options1`, `room`, `health`.
- Rendering/lifecycle: `sprite_variant`, `load_order`, `lifted_state`,
  `power_recoil`, `ignore_hits_countdown`, `flash_countdown`.
- Falling/drop/throw: `falling_target_x`, `falling_target_y`, `dropped_item`,
  `thrown_direction`.
- `private`: `state1`…`state5`, `countdown1`…`countdown3`,
  `transition_countdown`, `slow_transition_countdown`.

`sprites.active` contains references to enabled slot dictionaries.
`sprites.by_category` groups enabled slot IDs into `enemy`, `projectile`,
`item`, `npc`, `object`, or other future categories. Frozen metadata contains
250 entity names and 109 first-choice object names; unknown numeric IDs are
still valid.

A slot is not a persistent identity. Code comparing transitions must match both
slot and type, and must suppress room-local disappearance rewards across room
changes.

## `progress`

### Profile and health

- `profile.name_codes`: fixed five-byte LADX name encoding.
- `profile.death_count_bytes`: fixed three-byte source value.
- `profile.death_count`: derived little-endian integer.
- `health.current`, `health.max_hearts`, `health.heart_pieces`.

### Currency, collections, and keys

- `currency.rupees`, plus source `rupees_high` and `rupees_low`.
- `collections.seashells`, `collections.golden_leaves`.
- `collections.instruments`: fixed eight-byte dungeon/instrument flags.
- `collections.photos_flags`: two source bytes.
- `collections.photos`: fixed 12-element boolean expansion.
- `keys.tail`, `keys.angler`, `keys.face`, `keys.bird`.

### Dungeons

- `dungeons.item_flags`: fixed 45-byte, nine-dungeon table.
- `dungeons.items`: fixed `9 × 5` view; columns are map, compass, stone
  slab/beak, boss/nightmare key, and small-key byte.
- `dungeons.current_items`: fixed five-byte current-dungeon view.
- `dungeons.color_items`: fixed five-byte Color Dungeon view.
- `dungeons.small_keys`: current dungeon key count.
- `dungeons.eagle_tower_pillars`.

### Quest and world state

- Trading: `trade_sequence_item`, `exchanging_trade_sequence_item`,
  `has_toadstool`.
- Shop/identity: `has_stolen_from_shop`, `is_thief`.
- NPC/quest: `richard_spoken`, `tarin_state`, `bow_wow_state`,
  `marin_following`, `marin_in_animal_village`, `ghost_following`,
  `ghost_seeks_grave`, `rooster_following`.
- `spawn`: `is_indoor`, `map_id`, `room`, `x`, `y`, `indoor_room`.
- `equipment.tunic_type`.

## `effects`

Transient fields are:

`invincibility_counter`, `is_gel_clinging`, `slow_walking_speed`,
`is_using_spin_attack`, `sword_charge`, `is_using_shield`,
`screen_shake_countdown`, `is_shooting_arrow`, `has_placed_bomb`,
`active_projectile_count`, `bomb_arrow_cooldown`,
`latest_dropped_bomb_entity_slot`, `latest_shot_arrow_entity_slot`,
`active_power_up`, `add_rupee_buffer_high/low`,
`subtract_rupee_buffer_high/low`, `add_health_buffer`, and
`subtract_health_buffer`. `magic_cost_modifier` is reserved and `null` in LADX.

## `flags`

Stable game-specific scalar fields are `gameplay_type`, `gameplay_subtype`,
`inventory_selection`, `kill_count`, `torches_count`,
`color_dungeon_tombstones`, and `wind_fish_maze_offset`.

Newly understood values should first be added here or to `raw`, documented, and
validated across the save-state corpus before promotion to a cross-game section.

## `raw`

`raw.entity_tables` stores fixed 16-byte snapshots for every mapped
`wEntities*Table`, including all slot fields listed above. Raw data is for
debugging, extractor regression, and schema evolution; default policy encoders
deliberately exclude it.

The schema is complete as a stable contract, not a claim that every one of the
Game Boy's 65,536 memory bytes has semantic meaning. Unmapped state may be
promoted incrementally without changing existing paths or shapes.

## Full Semantic Observation Wrapper

`ObservationConfig.semantic_only()` and `.hybrid()` cover every stable numeric
schema section while excluding `raw`, names, and compatibility aliases:

| Tensor | Shape |
| --- | ---: |
| `map` | `(6,)` |
| `map_tiles`, `map_tile_mask` | `(8, 16)` each |
| `map_objects` | `(256,)` |
| `player` | `(19,)` |
| `inventory` | `(26,)` |
| `inventory_slots` | `(12,)` |
| `sprites` | `(16, 45)` |
| `sprite_mask` | `(16,)` |
| `progress` | `(33,)` |
| `instruments` | `(8,)` |
| `dungeon_items` | `(9, 5)` |
| `photos` | `(12,)` |
| `effects` | `(20,)` |
| `flags` | `(7,)` |
| `room_status`, `room_status_mask` | `(4, 256)` each |

With normalization enabled, unsigned numeric values are scaled to `[0, 1]` and
signed velocity/acceleration values to `[-1, 1]`. Masks distinguish disabled,
missing, or padded rows. Feature order is defined by exported constants in
`zelda_env/observations.py`, never dictionary iteration.

All 53 repository save states must pass both `validate_state_schema()` and
`define_input_space(ObservationConfig.semantic_only()).contains(encoded)`.
