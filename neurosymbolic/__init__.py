"""Finite logical grounding and Scryer Prolog control for Zelda environments.

The package deliberately separates three concerns:

* :mod:`neurosymbolic.grounding` interprets semantic-state schema v3;
* :mod:`neurosymbolic.wrapper` records immutable Gymnasium situations; and
* :mod:`neurosymbolic.bridge` exposes lifecycle and visualization operations to
  ScryNeuro without changing an agent's observations, actions, or rewards.
"""

from neurosymbolic.bridge import ZeldaBridgeConfig, ZeldaLogicInterface
from neurosymbolic.grounding import (
    DomainTerm,
    GroundAtom,
    GroundedInterpretation,
    SchemaV3Grounder,
)
from neurosymbolic.messaging import (
    AtomicJsonMailbox,
    ControlSequence,
    ControllerChannel,
)
from neurosymbolic.wrapper import NeuroSymbolicEnvWrapper

__all__ = [
    "DomainTerm",
    "GroundAtom",
    "GroundedInterpretation",
    "AtomicJsonMailbox",
    "ControlSequence",
    "ControllerChannel",
    "NeuroSymbolicEnvWrapper",
    "SchemaV3Grounder",
    "ZeldaBridgeConfig",
    "ZeldaLogicInterface",
]
