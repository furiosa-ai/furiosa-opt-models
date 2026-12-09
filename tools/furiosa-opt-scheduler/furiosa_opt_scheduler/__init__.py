"""Pre-compile certifying schedule search, proof checking, and latency attribution."""

from . import api, cost, ir, machine, search
from .api import (
    SearchSpec,
    Solution,
    Source,
    attribute,
    bound,
    estimate,
    load,
    prove_interval_bounds,
    refine,
    solve,
    verify,
)
from .cost import diagnose, ratchet
from .cost.attribute import (
    Attribution,
    AttributionStatus,
    DifferentialCheck,
    LawStatus,
    ObservabilityEnvelope,
    SpanCheck,
    WindowCheck,
    WindowSample,
    WindowViolation,
)
from .cost.interval import DeltaInterval, Interval, IntervalBound
from .ir.program import Program, SsaError
from .machine.spec import Machine, MachineInterval
from .search.codegen.refine import Refinement, RefinementVerdict
from .search.proof import liveness
from .search.proof.cert import Verdict, VerdictStatus, WaitStatus, WaitVerdict

__all__ = [
    "Attribution",
    "AttributionStatus",
    "DeltaInterval",
    "DifferentialCheck",
    "Interval",
    "IntervalBound",
    "LawStatus",
    "Machine",
    "MachineInterval",
    "ObservabilityEnvelope",
    "Program",
    "Refinement",
    "RefinementVerdict",
    "SearchSpec",
    "Solution",
    "Source",
    "SpanCheck",
    "SsaError",
    "Verdict",
    "VerdictStatus",
    "WaitStatus",
    "WaitVerdict",
    "WindowCheck",
    "WindowSample",
    "WindowViolation",
    "api",
    "attribute",
    "bound",
    "cost",
    "diagnose",
    "estimate",
    "ir",
    "liveness",
    "load",
    "machine",
    "prove_interval_bounds",
    "ratchet",
    "refine",
    "search",
    "solve",
    "verify",
]
