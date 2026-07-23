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

- [x] Add a tracked dependency manifest and reproducible bootstrap that pins
  ScryNeuro revision `33f0acf0bc8070e8a5458ed5e88d05663a82a3e5`,
  builds it against the existing Python 3.14 `.venv`, verifies Scryer FFI, and
  creates no second environment.
- [x] Define the authoritative formal signature in
  `neurosymbolic/prolog/zelda_language.pl`, independently of LADX addresses and
  any individual task.
- [x] Define repeatedly used schema-v3 background primitives in the standalone
  `neurosymbolic/prolog/zelda_schema_primitives.pl` module.
- [x] Define the ScryNeuro lifecycle and generic JSON/path interface in
  `neurosymbolic/prolog/zelda_runtime.pl`.
- [x] Construct an immutable finite interpretation for each `situation_N`,
  including typed terms for Link, rooms, cells, inventory, sprites, actions,
  and capabilities.
- [x] Ground only canonical schema-v3 sections for stable predicates so
  compatibility aliases cannot duplicate facts.
- [x] Provide both generic `schema_value/3`-style path access and curated
  predicates for frequent reasoning operations.
- [x] Expose `raw.entity_tables` by default through generic paths and the
  dedicated `raw_entity_value/4` predicate, while marking it as raw evidence.
- [x] Preserve situation-local sprite identity using situation, slot, and type;
  sanitize generated Prolog names and preserve numeric IDs for unknown names.
- [x] Implement `ZeldaLogicInterface` to boot configurable environments, reset,
  step, fetch state and atoms, enumerate actions, display/save images, and
  close deterministically.
- [x] Implement `NeuroSymbolicEnvWrapper` without changing the wrapped
  observation, reward, termination, or action contracts.
- [x] Launch the desktop viewer through the project `.venv` as a standalone
  subprocess with bounded IPC. Window closure must affect only the viewer;
  Scryer, its interactive shell, PyBoy, and Prolog facts remain alive.
- [x] Mark environment and viewer lifecycle predicates as impure and protect
  them from duplicate execution during Prolog backtracking.
- [x] Add a real-ROM Prolog example that displays the image, queries generic,
  curated, and raw state, performs actions, imports successor situations, and
  closes with zero ScryNeuro handles.
- [x] Validate fake states, all saved states, and real ROM behavior, including
  finite atom counts, generic/curated agreement, unknown values, raw coverage,
  JSON conversion, viewer closure, invalid actions, repeated sessions,
  exception cleanup, and unchanged RL regression tests.
- [x] Document the language, interpretation, grounding records, APIs, raw-data
  status, process model, side-effect boundary, example commands, and future
  learned neuro-predicate extension.
- [x] Append every implementation and experiment milestone to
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

## Phase 2: Asynchronous Supervisory Meta-Agent

### Process roles

The Prolog layer remains the highest-level controller and is split into two
independent Scryer operating-system processes:

1. the **object-level controller** owns the Zelda environment, immutable
   situation structures, the active high-level policy symbol, and eventual
   neuro-policy calls;
2. the **supervisory meta-agent** owns qualitative-change rules, proof traces,
   policy-transition rules, and intervention decisions.

The supervisor never steps PyBoy directly. The controller publishes immutable
situation interpretations after reset and step. The supervisor imports its own
copy, compares predecessor and successor situations, and can asynchronously
request a policy transition. The controller applies requests only at explicit
safe policy boundaries; no message can interrupt a primitive emulator action
halfway through execution.

### Message semantics

Communication uses a local, atomic, bidirectional mailbox with a versioned JSON
envelope. Every message has a unique ID, kind, sender role, channel, timestamp,
optional correlation ID, and JSON payload. The two directions are isolated:

```text
controller  -- situation / ack / shutdown -->  supervisor
controller  <-- intervention / diagnostic --  supervisor
```

Inbox files are atomically claimed and require explicit acknowledgement.
Unacknowledged claims are recovered when an endpoint restarts, giving
at-least-once delivery. Consumers therefore deduplicate by message ID and make
intervention application idempotent. Runtime mailbox data is ignored local
state, not a tracked experiment artifact.

### Meta-language and interpreter

The supervisor uses a constrained, auditable meta-interpreter rather than
unrestricted `call/1`. Its event language initially includes:

- feature equality and change;
- monotonic increase/decrease;
- transition to zero;
- numeric threshold crossings;
- conjunction, disjunction, and explicit negation-as-no-proof;
- proof terms that record feature values and the rule selected.

Feature evaluators are separately declared and initially cover enemy count,
current health, maximum hearts, room identity, and enabled sprite count.
Learned/induced qualitative features can later be registered with provenance
and confidence without changing the transport protocol.

Policy transition rules have an identifier, source policy (or `any`), event
formula, target policy, priority, confidence, and provenance. For example, a
rule can request `open_chest` when `enemy_count` becomes zero while
`kill_enemies` is active. The supervisor selects the highest-priority proved
rule and sends the proof in the intervention payload.

### Phase 2 checklist

- [x] Add the atomic acknowledged JSON mailbox and ignored runtime directory.
- [x] Add Prolog messaging bindings for controller and supervisor endpoints.
- [x] Add an independently launched supervisor Scryer process with deterministic
  start, status, shutdown, crash recovery, and no orphan process.
- [x] Add controller policy-state APIs and publish reset/step interpretations to
  an attached supervisor.
- [x] Add the safe qualitative event meta-interpreter, feature registry, proof
  terms, and prioritized policy-transition rules.
- [x] Add idempotent intervention polling/application at controller safe points,
  including acknowledgement and message-ID deduplication.
- [x] Add the enemy-cleared `kill_enemies -> open_chest` example without making
  it Tail Cave-specific or binding policy symbols to a training framework.
- [x] Test mailbox ordering/recovery, duplicate delivery, two live Scryer
  processes, qualitative proofs, policy switching, process closure, and the
  unchanged single-process interface.
- [x] Extend the neuro-symbolic guide, pydoc/HTML/PDF, examples, and progress
  log after every validation gate passes.

### Phase 2 non-goals

This phase does not train neuro-policies, learn qualitative predicates from
trajectories, synthesize arbitrary first-order theories, or modify DreamerV3.
It supplies the lifecycle, meta-language, proof, and intervention boundaries
those later components require.
