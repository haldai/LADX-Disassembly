# Neuro-Symbolic Predicate Development Template

This template shows the smallest auditable path from a learned score to a
Prolog predicate. It is an example for future development, not an active claim
about Zelda state.

The two copyable source files are:

- `examples/neurosymbolic_predicate_template.py` — model adapter and JSON
  evidence producer;
- `examples/neurosymbolic_predicate_template.pl` — validation, retained
  evidence, epistemic query, and confidence-gated query.

## Contract

The example proposition is:

```prolog
example_enemy_nearby(
    Situation,
    Sprite,
    Truth,
    Confidence,
    Source,
    Evidence
).
```

The Python scorer estimates the probability that one sprite is a nearby enemy.
The adapter converts that score into an explicit `true`, `false`, or `unknown`
result. It never labels learned evidence as semantic RAM evidence:

```json
{
  "situation": "situation_0001",
  "atom": {
    "predicate": "example_enemy_nearby",
    "arguments": ["sprite_03"],
    "truth": "true",
    "confidence": 0.91,
    "source_path": "model.example_enemy_nearby",
    "evidence": "learned:enemy-nearby-v1"
  }
}
```

`Situation` must be the immutable situation from which the input observation
and semantic features were taken. Never attach a delayed prediction to the
worker's newer current situation.

## Python model adapter

Inject a scorer while prototyping:

```python
from examples.neurosymbolic_predicate_template import (
    EnemyNearbyPredicateTemplate,
)

predicate = EnemyNearbyPredicateTemplate(
    scorer=lambda observation, state: 0.91,
    model_revision="enemy-nearby-v1",
)
payload = predicate.predict_json(
    observation,
    semantic_state,
    situation="situation_0001",
    sprite="sprite_03",
)
```

For production, replace the scorer with a class that owns the loaded weights.
Load weights once per detached worker; do not reload them for every Prolog
query. The scorer must be side-effect-free with respect to PyBoy and return one
finite probability in `[0, 1]`.

The default thresholds are:

- probability at least `0.8`: `true`;
- probability at most `0.2`: `false`;
- otherwise: `unknown`.

For an abstained result, confidence is the normalized distance from the `0.5`
decision boundary, so a score of exactly `0.5` produces `unknown` with zero
confidence.

Keep abstention. Collapsing uncertain outputs to `false` makes negation unsafe
and loses information required for later rule or policy decisions.

## Prolog import and query

Load the template:

```prolog
?- use_module('examples/neurosymbolic_predicate_template.pl').
```

After the worker returns the prediction JSON:

```prolog
?- import_example_enemy_nearby_json(Json).
?- example_enemy_nearby(
     Situation,
     Sprite,
     Truth,
     Confidence,
     Source,
     Evidence
   ).
```

Rules that explicitly accept a threshold can use:

```prolog
attack_candidate(Situation, Sprite) :-
    trusted_enemy_nearby(Situation, Sprite, 0.85).
```

Failure of `trusted_enemy_nearby/3` means only that no sufficiently confident
true result is available. It does not prove `false`.

Predictions are keyed by immutable situation and sprite. Reimporting the same
key replaces its old result. Release retained evidence when the situation is
no longer needed:

```prolog
?- forget_example_predictions(Situation).
```

## Connecting it to the detached worker

For a real predicate:

1. Rename the example predicate and define its argument sorts and meaning.
2. Add a long-lived model adapter to `neurosymbolic/environment_worker.py`.
3. Add one read-only inference request to its dispatch table and to
   `neurosymbolic/messaging.py`.
4. Return the standard JSON envelope with situation, truth, confidence,
   source, and a versioned `learned:` evidence tag.
5. Add a low-level deterministic Prolog RPC wrapper in
   `neurosymbolic/prolog/zelda_runtime.pl`.
6. Import the result into a dedicated evidence table or the formal
   `ground_atom/7` store only after adding its predicate signature.
7. Keep the epistemic predicate public; make any Boolean convenience rule
   state its confidence threshold.
8. Test stale-situation rejection, thresholds, invalid/NaN scores, model
   revision provenance, replacement, forgetting, worker shutdown, and no
   emulator mutation.

If the predicate becomes part of the stable Zelda language, add its signature
to `zelda_language.pl`, its curated accessor to a separate learned-predicate
module, and its mode/determinism entry to
[the Prolog predicate reference](prolog_predicate_reference.md).
