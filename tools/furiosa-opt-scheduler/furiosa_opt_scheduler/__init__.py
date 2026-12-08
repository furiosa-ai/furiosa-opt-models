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
    refine,
    solve,
    verify,
)
from .cost.attribute import Attribution, AttributionStatus, ObservabilityEnvelope
from .ir.program import Program, SsaError
from .machine.spec import Machine
from .search.codegen.refine import Refinement, RefinementVerdict
from .search.proof.cert import Verdict, VerdictStatus, WaitStatus, WaitVerdict

__all__ = [
    "Attribution",
    "AttributionStatus",
    "Machine",
    "ObservabilityEnvelope",
    "Program",
    "Refinement",
    "RefinementVerdict",
    "SearchSpec",
    "Solution",
    "Source",
    "SsaError",
    "Verdict",
    "VerdictStatus",
    "WaitStatus",
    "WaitVerdict",
    "api",
    "attribute",
    "bound",
    "cost",
    "estimate",
    "ir",
    "load",
    "machine",
    "refine",
    "search",
    "solve",
    "verify",
]
