"""Pre-compile certifying schedule search, proof checking, and latency attribution."""

from . import api, cost, ir, machine, search
from .api import (
    OpSearchBinding,
    SearchAxis,
    SearchSpec,
    SearchVarSpec,
    SixAxisProgramSpace,
    Solution,
    Source,
    attribute,
    bound,
    describe_search_space,
    estimate,
    load,
    prove_interval_bounds,
    refine,
    six_axis_catalog,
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
from .machine.contention_laws import CodeBudgetPlan, LoopCandidate
from .machine.spec import Machine, MachineInterval
from .search.codegen.refine import Refinement, RefinementVerdict
from .search.proof import liveness
from .search.proof.cert import Verdict, VerdictStatus, WaitStatus, WaitVerdict

__all__ = [
    "Attribution",
    "AttributionStatus",
    "CodeBudgetPlan",
    "DeltaInterval",
    "DifferentialCheck",
    "Interval",
    "IntervalBound",
    "LawStatus",
    "LoopCandidate",
    "Machine",
    "MachineInterval",
    "ObservabilityEnvelope",
    "OpSearchBinding",
    "Program",
    "Refinement",
    "RefinementVerdict",
    "SearchAxis",
    "SearchSpec",
    "SearchVarSpec",
    "SixAxisProgramSpace",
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
    "describe_search_space",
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
    "six_axis_catalog",
    "solve",
    "verify",
]
