# Neuro-Symbolic Zelda Interface Plan

## Objective

Define the formal Zelda language independently of any particular dungeon, then
ground every immutable emulator situation into a finite Tarski structure
derived from semantic-state schema v3. Prolog receives both transparent generic
schema access, including raw entity tables, and stable curated predicates.
Image display runs in a separate process that cannot terminate or block the
interactive Prolog runtime.

This phase establishes communication and interpretation only. It deliberately
does not modify DreamerV3 training, learn predicate weights, search for invented
languages, or add Tail Cave-specific rules.

## Semantic Model

For every reset or environment step, the interface creates an immutable
situation constant `situation_N` and a finite structure:

```text
M_N = <D_N, I_N>
```

`D_N` contains the typed entities available in that situation: Link, the
current location and room, room cells and objects, inventory slots and items,
sprite instances, primitive actions, and schema capabilities. `I_N` grounds
the declared constants, functions, and predicates in values extracted through
schema v3.

The implementation uses range-restricted rules and a finite episode-local
Herbrand base. It does not enumerate all first-order formulae or attempt to
construct an online maximal-consistent Henkin theory. Null, unavailable, and
unobserved values remain explicitly `unknown`; Prolog failure is not silently
identified with classical falsity.

Python grounding records retain:

- predicate name and typed arguments;
- truth value and confidence;
- exact schema source path;
- situation identity;
- whether the evidence is stable semantic state or raw game-specific state.

Prolog backtracking is pure over an imported immutable situation. Emulator
steps, viewer creation, and environment closure are impure operations and are
never undone by backtracking.

## Planned Modules

### Prolog

- `neurosymbolic/prolog/zelda_language.pl` — formal sorts, signatures, truth
  values, primitive actions, situations, and generic background rules.
- `neurosymbolic/prolog/zelda_schema_primitives.pl` — independently editable
  curated accessors for player state, health, inventory, map cells, sprites,
  progress, effects, and raw entity tables.
- `neurosymbolic/prolog/zelda_runtime.pl` — ScryNeuro handles, environment
  lifecycle, situation import, JSON/path access, actions, and viewer lifecycle.

### Python

- `neurosymbolic/bootstrap.py` — pinned ScryNeuro checkout, Python 3.14 build,
  and compatibility probe.
- `neurosymbolic/grounding.py` — schema-v3 domain and interpretation builder.
- `neurosymbolic/bridge.py` — ScryNeuro-facing Zelda environment API.
- `neurosymbolic/wrapper.py` — training-independent Gymnasium wrapper.
- `neurosymbolic/viewer.py` — isolated nonblocking desktop image process.

### Examples and tests

- `examples/neurosymbolic_environment.pl` — real-ROM interactive walkthrough.
- `tests/test_neurosymbolic_grounding.py` — finite-domain and schema mapping.
- `tests/test_neurosymbolic_bridge.py` — Python lifecycle and visualization.
- Prolog/ScryNeuro integration tests for boot, reset, queries, steps, viewer
  closure, environment closure, and handle cleanup.

## Implementation Checklist

- [ ] Add a tracked dependency manifest and reproducible bootstrap that pins
  ScryNeuro revision `33f0acf0bc8070e8a5458ed5e88d05663a82a3e5`,
  builds it against the existing Python 3.14 `.venv`, verifies Scryer FFI, and
  creates no second environment.
- [ ] Define the authoritative formal signature in
  `neurosymbolic/prolog/zelda_language.pl`, independently of LADX addresses and
  any individual task.
- [ ] Define repeatedly used schema-v3 background primitives in the standalone
  `neurosymbolic/prolog/zelda_schema_primitives.pl` module.
- [ ] Define the ScryNeuro lifecycle and generic JSON/path interface in
  `neurosymbolic/prolog/zelda_runtime.pl`.
- [ ] Construct an immutable finite interpretation for each `situation_N`,
  including typed terms for Link, rooms, cells, inventory, sprites, actions,
  and capabilities.
- [ ] Ground only canonical schema-v3 sections for stable predicates so
  compatibility aliases cannot duplicate facts.
- [ ] Provide both generic `schema_value/3`-style path access and curated
  predicates for frequent reasoning operations.
- [ ] Expose `raw.entity_tables` by default through generic paths and the
  dedicated `raw_entity_value/4` predicate, while marking it as raw evidence.
- [ ] Preserve situation-local sprite identity using situation, slot, and type;
  sanitize generated Prolog names and preserve numeric IDs for unknown names.
- [ ] Implement `ZeldaLogicInterface` to boot configurable environments, reset,
  step, fetch state and atoms, enumerate actions, display/save images, and
  close deterministically.
- [ ] Implement `NeuroSymbolicEnvWrapper` without changing the wrapped
  observation, reward, termination, or action contracts.
- [ ] Launch the desktop viewer through the project `.venv` as a standalone
  subprocess with bounded IPC. Window closure must affect only the viewer;
  Scryer, its interactive shell, PyBoy, and Prolog facts remain alive.
- [ ] Mark environment and viewer lifecycle predicates as impure and protect
  them from duplicate execution during Prolog backtracking.
- [ ] Add a real-ROM Prolog example that displays the image, queries generic,
  curated, and raw state, performs actions, imports successor situations, and
  closes with zero ScryNeuro handles.
- [ ] Validate fake states, all saved states, and real ROM behavior, including
  finite atom counts, generic/curated agreement, unknown values, raw coverage,
  JSON conversion, viewer closure, invalid actions, repeated sessions,
  exception cleanup, and unchanged RL regression tests.
- [ ] Document the language, interpretation, grounding records, APIs, raw-data
  status, process model, side-effect boundary, example commands, and future
  learned neuro-predicate extension.
- [ ] Append every implementation and experiment milestone to
  `docs/progress.md`.

## Completion Criteria

The interface phase is complete when Scryer Prolog can:

1. boot the general Zelda environment through ScryNeuro;
2. reset and step it without task-specific training code;
3. fetch the complete schema-v3 JSON state;
4. query generic, curated, and raw-table predicates;
5. display a live image in a safely isolated desktop window;
6. continue interacting after the user closes that window;
7. import successor situations without mutating prior logical structures; and
8. close every environment, viewer, and Python handle without orphan
   processes.
