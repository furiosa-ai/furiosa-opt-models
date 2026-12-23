"""Global search `space`, `program`, inductive `certify`, `analyze`, and lazy `solve`."""

from __future__ import annotations

import importlib
from collections.abc import Mapping as PyMapping
from types import ModuleType

from ..ir.schedule import ir as sc
from ..ir.schedule import rewrite as rw
from ..ir.visa.ir import VisaIr
from ..machine import Duration, Machine
from ..result import Derivation, Result
from . import analyze, branch, certificate, check, program, space
from .analyze import (
    Counterfactual,
    FloorHierarchy,
    FloorLevel,
    FloorStage,
    InvariantViolation,
    ViolationKind,
    hierarchy,
    relax,
)
from .branch import compose_branch
from .certificate import (
    Bounded,
    Certificate,
    LeafProof,
    ModelInvalid,
    Optimal,
    Outcome,
    PartitionOutcome,
    PartitionSolved,
    Proof,
    ProvenInfeasible,
    PrunedCandidate,
    RegionOutcome,
    RegionSolved,
    RegretBound,
    SplitProof,
    Target,
    Violations,
    resolve_target,
)
from .certify import Certified, certify
from .program.model import Program, Solution
from .space.proof import AxisRange, Envelope

__all__ = [
    "AxisRange", "Bounded", "Certificate", "Certified", "Counterfactual", "Envelope",
    "FloorHierarchy", "FloorLevel", "FloorStage", "InvariantViolation", "LeafProof",
    "ModelInvalid", "Optimal", "Outcome", "PartitionOutcome", "PartitionSolved", "Proof",
    "ProvenInfeasible", "PrunedCandidate", "RegionOutcome", "RegionSolved", "RegretBound",
    "SplitProof", "Target", "ViolationKind", "Violations", "analyze", "branch", "certificate",
    "certify", "check", "compose_branch", "hierarchy", "lower_derivation", "partition", "program",
    "relax", "resolve_target", "solve", "solve_region", "space",
]  # fmt: skip

DEFAULT_SOLVE_BUDGET = Duration(5_000_000.0)


def solve(
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    budget: Duration = DEFAULT_SOLVE_BUDGET,
) -> Outcome:
    """Lazily invokes the solver entrypoint so checker imports stay 100% solver-free."""
    from .solver import solve as run_solve

    return run_solve(source, visa, envelope, target, budget)


def partition(
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    budget: Duration,
) -> PartitionOutcome:
    """Lazily invokes recursive envelope partition."""
    from .solver import partition as run_partition

    return run_partition(source, visa, envelope, target, budget)


def solve_region(
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    budget: Duration,
) -> RegionOutcome:
    """Lazily invokes single-regime loop-nest solver."""
    from .solver import solve_region as run_region

    return run_region(source, visa, envelope, target, budget)


def lower_derivation(
    source: sc.ScheduleIr,
    prog: Program,
    solution: Solution,
    machine: Machine,
    bounds: PyMapping[str, int],
) -> Result[Derivation[sc.ScheduleIr, rw.Rewrite], sc.Violation]:
    """Lazily invokes literal witnessed derivation lowering."""
    from .solver.derivation import lower_derivation as run_lower

    return run_lower(source, prog, solution, machine, bounds)


def __getattr__(name: str) -> ModuleType:
    if name == "solver":
        return importlib.import_module(".solver", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
