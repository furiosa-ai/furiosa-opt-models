"""Global scheduler entrypoint (`solve`) returning inductive `Certificate`s."""

from __future__ import annotations

from ...ir.schedule import ir as sc
from ...ir.visa.ir import VisaIr
from ...machine import Duration, Machine
from ..certificate import (
    Bounded,
    Certificate,
    ModelInvalid,
    Optimal,
    Outcome,
    PartitionSolved,
    ProvenInfeasible,
    RegretBound,
    Target,
    Unknown,
)
from ..space.proof import Envelope
from .derivation import lower_derivation
from .nest import NestQuery, solve_nests, solve_region
from .partition import partition

__all__ = [
    "DEFAULT_BUDGET",
    "NestQuery",
    "lower_derivation",
    "partition",
    "solve",
    "solve_nests",
    "solve_region",
]

DEFAULT_BUDGET = Duration(5_000_000.0)


def solve(
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    budget: Duration = DEFAULT_BUDGET,
) -> Outcome:
    """Runs `Partition -> LoopNest (B&B) -> Program -> solve_program -> Derivation`."""
    match partition(source, visa, envelope, target, budget):
        case PartitionSolved(
            schedule=sched,
            proof=proof,
            dual_lower=dual,
            primal_upper=primal,
            optimal=is_opt,
            pruned=pruned,
        ):
            if dual > primal + 1e-6:
                return ModelInvalid(
                    f"bound inversion: dual_lower {dual} > primal_upper {primal}"
                )
            cert = Certificate(proof=proof, dual_lower=dual, primal_upper=primal, pruned=pruned)
            if is_opt:
                return Optimal(schedule=sched, objective=primal, certificate=cert)
            return Bounded(schedule=sched, objective=RegretBound(dual, primal), certificate=cert)
        case ProvenInfeasible(reasons=reasons):
            return ProvenInfeasible(reasons=reasons)
        case Unknown(lower_bound=lb):
            return Unknown(lower_bound=lb)
        case ModelInvalid(reason=reason):
            return ModelInvalid(reason=reason)
