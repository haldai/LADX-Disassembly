"""Finite logical grounding and Scryer Prolog control for Zelda environments.

The package deliberately separates three concerns:

* :mod:`neurosymbolic.grounding` interprets semantic-state schema v3;
* :mod:`neurosymbolic.wrapper` records immutable Gymnasium situations; and
* :mod:`neurosymbolic.bridge` owns environment lifecycle and visualization;
* :mod:`neurosymbolic.messaging` keeps that runtime outside Scryer behind a
  detached request/reply worker.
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
    EnvironmentProcess,
)
from neurosymbolic.wrapper import NeuroSymbolicEnvWrapper

__all__ = [
    "DomainTerm",
    "GroundAtom",
    "GroundedInterpretation",
    "AtomicJsonMailbox",
    "ControlSequence",
    "ControllerChannel",
    "EnvironmentProcess",
    "NeuroSymbolicEnvWrapper",
    "SchemaV3Grounder",
    "ZeldaBridgeConfig",
    "ZeldaLogicInterface",
]
