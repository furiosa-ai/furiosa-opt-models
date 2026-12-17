"""Global schedule search (`solve`), `Certificate`, `RegimeProof`, and `Outcome` union."""

from __future__ import annotations

from dataclasses import replace

from ...ir.schedule import (
    Branch,
    BranchReason,
    CountDecl,
    CountLe,
    CrossoverReason,
    ScheduleIr,
    Step,
)
from ...ir.schedule.lower import merge_regime_tensors
from ...ir.visa import VisaIr
from ...machine import Duration, Machine
from ..certificate import (
    Bounded,
    Certificate,
    ModelInvalid,
    Optimal,
    Outcome,
    ProvenInfeasible,
    PrunedCandidate,
    RegimeProof,
    RegionOutcome,
    RegionSolution,
    RegretBound,
    Unknown,
)
from ..program import Envelope, Target, resolve_target
from . import adapt, derivation, partition
from .adapt import solve_region
from .derivation import apply_assignment, lower_derivation

__all__ = [
    "Bounded", "Certificate", "Envelope", "ModelInvalid", "Optimal", "Outcome",
    "ProvenInfeasible", "PrunedCandidate", "RegimeProof", "RegionOutcome", "RegionSolution",
    "RegretBound", "Unknown", "adapt", "apply_assignment", "compose_regimes", "derivation",
    "lower_derivation", "partition", "solve", "solve_region",
]  # fmt: skip


def compose_regimes(regimes: tuple[partition.Regime, ...]) -> tuple[Step, ...]:
    """Composes guillotine regimes into a balanced binary `Branch` tree (depth <= ceil(log2 N))."""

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
        return (
            (tuple(left), tuple(right)) if (left and right and (*left, *right) == group) else None
        )

    def build_tree(group: tuple[partition.Regime, ...]) -> tuple[Step, ...]:
        if len(group) == 1:
            return group[0].schedule.body
        cands: list[
            tuple[
                str, int, BranchReason, str | None,
                tuple[partition.Regime, ...], tuple[partition.Regime, ...],
            ]
        ] = []  # fmt: skip
        seen_cuts: set[tuple[str, int]] = set()
        for reg in group:
            for mk in reg.boundaries:
                ax, th, rsn = mk[0], mk[1], mk[2]
                cnt = mk[3] if len(mk) == 4 else None
                if (ax, th) not in seen_cuts and (found := try_split(group, ax, th)):
                    seen_cuts.add((ax, th))
                    cands.append((ax, th, rsn, cnt, found[0], found[1]))
            for entry in reg.envelope.axes:
                th = entry.span.stop - 1
                if (entry.axis, th) not in seen_cuts and (
                    found := try_split(group, entry.axis, th)
                ):
                    seen_cuts.add((entry.axis, th))
                    reason = reg.boundary or CrossoverReason(
                        low_label=f"{entry.axis}<={th}", high_label=f"{entry.axis}>{th}"
                    )
                    cands.append((entry.axis, th, reason, None, found[0], found[1]))
        if not cands:
            raise ValueError("regimes do not form a valid binary guillotine partition")
        axis, threshold, reason, count, left, right = min(
            cands, key=lambda c: (abs(len(c[4]) - len(c[5])), max(len(c[4]), len(c[5])))
        )
        guard = CountLe(axis=axis, threshold=threshold, count=count) if count is not None else None
        return (
            Branch(
                axis=axis, threshold=threshold, reason=reason, guard=guard,
                then_body=build_tree(left), else_body=build_tree(right),
            ),
        )  # fmt: skip

    return build_tree(regimes)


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

    if len(regimes) == 1:
        out_schedule = regimes[0].schedule
    else:
        merged_t, patched_s = merge_regime_tensors(schedule, tuple(r.schedule for r in regimes))
        patched_r = tuple(replace(r, schedule=s) for r, s in zip(regimes, patched_s, strict=True))
        body = compose_regimes(patched_r)
        seen_c = {(c.axis, c.name) for c in schedule.counts}
        extra_c: list[CountDecl] = []
        for reg in regimes:
            for decl in reg.schedule.counts:
                if (decl.axis, decl.name) not in seen_c:
                    seen_c.add((decl.axis, decl.name))
                    extra_c.append(decl)
        out_schedule = schedule.model_copy(
            update={
                "counts": (*schedule.counts, *extra_c),
                "tensors": merged_t,
                "body": body,
            }
        )

    dual_lower = max(r.dual_lower for r in regimes)
    primal_upper = max(r.primal_upper for r in regimes)
    all_optimal = all(r.optimal for r in regimes)
    cert = Certificate(
        regimes=tuple(
            RegimeProof(
                r.envelope,
                r.assignment,
                r.fission,
                r.interchange,
                r.corner_targets,
                r.splits,
                r.derivation,
                r.fusions,
                r.subtiles,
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
