"""Global schedule search (`solve`), `Certificate`, `RegimeProof`, and `Outcome` union."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from ...cost import Shape
from ...ir.schedule import Branch, BranchReason, CountDecl, ScheduleIr, Step
from ...ir.schedule.layout import Tensor
from ...ir.visa import VisaIr
from ...machine import Duration, Machine
from ..program import Assignment, AxisSplit, AxisSwap, Envelope, Target, resolve_target
from . import adapt, partition, synthesize
from .adapt import (
    ModelInvalid,
    ProvenInfeasible,
    RegionOutcome,
    RegionSolution,
    Unknown,
    solve_region,
)
from .synthesize import apply_assignment

__all__ = [
    "Bounded",
    "Certificate",
    "Envelope",
    "ModelInvalid",
    "Optimal",
    "Outcome",
    "ProvenInfeasible",
    "PrunedCandidate",
    "RegimeProof",
    "RegionOutcome",
    "RegionSolution",
    "RegretBound",
    "Unknown",
    "adapt",
    "apply_assignment",
    "partition",
    "solve",
    "solve_region",
    "synthesize",
]


def solve(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    budget: Duration,
) -> Outcome:
    """Solves the global scheduling program over `envelope` using real leaf VISA commands."""
    resolved = resolve_target(target)
    part = partition.partition(schedule, visa, envelope, resolved, budget)
    match part:
        case ProvenInfeasible() | Unknown() | ModelInvalid():
            return part
        case regimes:
            if not regimes:
                return ProvenInfeasible(("infeasible",))

    def try_split(
        group: tuple[partition.Regime, ...], axis: str, threshold: int
    ) -> tuple[tuple[partition.Regime, ...], tuple[partition.Regime, ...]] | None:
        left, right = list[partition.Regime](), list[partition.Regime]()
        for reg in group:
            span = next(entry.span for entry in reg.envelope.axes if entry.axis == axis)
            if span.stop - 1 <= threshold:
                left.append(reg)
            elif span.start > threshold:
                right.append(reg)
            else:
                return None
        if not left or not right or (*left, *right) != group:
            return None
        return tuple(left), tuple(right)

    def compose_body(group: tuple[partition.Regime, ...]) -> tuple[Step, ...]:
        if len(group) == 1:
            return group[0].schedule.body
        split_info: (
            tuple[
                str, int, BranchReason, tuple[partition.Regime, ...], tuple[partition.Regime, ...]
            ]
            | None
        ) = None
        for axis, th, reason in group[0].boundaries:
            if (found := try_split(group, axis, th)) is not None:
                split_info = (axis, th, reason, found[0], found[1])
                break
        if split_info is None:
            lo, hi = group[0], group[-1]
            for lo_ax, hi_ax in zip(lo.envelope.axes, hi.envelope.axes, strict=True):
                if lo_ax.span != hi_ax.span:
                    th = lo_ax.span.stop - 1
                    if (found := try_split(group, lo_ax.axis, th)) is not None and lo.boundary:
                        split_info = (lo_ax.axis, th, lo.boundary, found[0], found[1])
                        break
        if split_info is None:
            raise ValueError("regimes do not form a valid binary guillotine partition")
        axis, threshold, reason, left, right = split_info
        return (
            Branch(
                axis=axis,
                threshold=threshold,
                reason=reason,
                then_body=compose_body(left),
                else_body=compose_body(right),
            ),
        )

    if len(regimes) == 1:
        out_schedule = regimes[0].schedule
    else:
        body = compose_body(regimes)
        seen = {t.name for t in schedule.tensors}
        extra: list[Tensor] = []
        seen_c = {(c.axis, c.name) for c in schedule.counts}
        extra_c: list[CountDecl] = []
        for reg in regimes:
            for tensor in reg.schedule.tensors:
                if tensor.name not in seen:
                    seen.add(tensor.name)
                    extra.append(tensor)
            for decl in reg.schedule.counts:
                if (decl.axis, decl.name) not in seen_c:
                    seen_c.add((decl.axis, decl.name))
                    extra_c.append(decl)
        out_schedule = schedule.model_copy(
            update={
                "counts": (*schedule.counts, *extra_c),
                "tensors": (*schedule.tensors, *extra),
                "body": body,
            }
        )

    dual_lower = max(r.dual_lower for r in regimes)
    primal_upper = max(r.primal_upper for r in regimes)
    all_optimal = all(r.optimal for r in regimes)
    cert = Certificate(
        regimes=tuple(
            RegimeProof(
                r.envelope, r.assignment, r.fission, r.interchange, r.corner_targets, r.splits
            )
            for r in regimes
        ),
        dual_lower=dual_lower,
        primal_upper=primal_upper,
        cover_complete=True,
        pruned=(),
    )
    if all_optimal and dual_lower >= primal_upper - 1e-6:
        return Optimal(schedule=out_schedule, objective=primal_upper, certificate=cert)
    return Bounded(
        schedule=out_schedule,
        objective=RegretBound(min(dual_lower, primal_upper), primal_upper),
        certificate=cert,
    )


class PrunedCandidate(NamedTuple):
    """Record of one candidate pruned during search along with its witness."""

    name: str
    reason: str
    witness: str


@dataclass(frozen=True, slots=True)
class RegretBound:
    """Dimensionless minimax regret interval `[lower, upper]` (`0 <= lower <= upper`)."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.lower)
            or not math.isfinite(self.upper)
            or self.lower < 0.0
            or self.lower > self.upper
        ):
            raise ValueError(f"invalid regret bound: [{self.lower!r}, {self.upper!r}]")


@dataclass(frozen=True, slots=True)
class RegimeProof:
    """One regime's sub-envelope paired with its solved `Assignment`, fission, splits, swaps."""

    envelope: Envelope
    assignment: Assignment
    fission: tuple[str, ...] = ()
    interchange: tuple[AxisSwap, ...] = ()
    corner_targets: tuple[tuple[Shape, Duration], ...] = ()
    splits: tuple[AxisSplit, ...] = ()


@dataclass(frozen=True, slots=True)
class Optimal:
    """Solver proved `lower == upper` inside the modeled search space."""

    schedule: ScheduleIr
    objective: float
    certificate: Certificate


@dataclass(frozen=True, slots=True)
class Bounded:
    """Time budget exhausted with a legal schedule and guaranteed `[lower, upper]` bound."""

    schedule: ScheduleIr
    objective: RegretBound
    certificate: Certificate


Outcome = Optimal | Bounded | ProvenInfeasible | Unknown | ModelInvalid


@dataclass(frozen=True, slots=True)
class Certificate:
    """Unverified solver proof: per-regime assignments, dual bound, cover, and pruned reasons."""

    regimes: tuple[RegimeProof, ...]
    dual_lower: float
    primal_upper: float
    cover_complete: bool
    pruned: tuple[PrunedCandidate, ...] = ()
