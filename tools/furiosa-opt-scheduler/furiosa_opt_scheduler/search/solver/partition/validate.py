"""Regime records and exact choice-pinned candidate cover validation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from enum import StrEnum

from ....cost import Shape
from ....ir.schedule import Branch, BranchReason, CountLe, ScheduleIr
from ....ir.schedule.rewrite import Fuse, Rewrite, SubTile
from ....machine import Duration
from ....optimization import covers_within
from ... import program as pg
from ..adapt import ModelInvalid, ProvenInfeasible, RegionSolution, Unknown, solve_region
from ..derivation import lower_derivation
from . import sweep as sw

__all__ = [
    "CornerTargets", "PartitionOutcome", "Regime", "RegionQuery", "Side", "SolveBestOutcome",
    "SolvedRegion", "SplitMark", "branch_split_guard", "corner_targets_of", "full_covers_all",
]  # fmt: skip


CornerTargets = tuple[tuple[Shape, Duration], ...]
SplitMark = tuple[str, int, BranchReason] | tuple[str, int, BranchReason, str | None]


class Side(StrEnum):
    """Which endpoint of a split sub-interval already carries a solved corner target."""

    LOWER = "lower"
    UPPER = "upper"


def corner_targets_of(prog: pg.Program, assign: pg.Assignment) -> CornerTargets:
    """Extracts `(shape, period)` corner targets from a solved `Assignment`."""
    return tuple((prog.parameters.shapes[s][0], st.period) for s, st in enumerate(assign.shapes))


def branch_split_guard(
    schedule: ScheduleIr, ax_cnts: dict[str, set[str]]
) -> tuple[Branch, CountLe] | ModelInvalid | None:
    """Validates a top-level `CountLe` regime branch for splitting, or returns `ModelInvalid`."""
    if not (len(schedule.body) == 1 and isinstance(br := schedule.body[0], Branch)):
        return None
    gd = br.effective_guard
    if not isinstance(gd, CountLe) or gd.tile is not None or gd.trip_offset != 0:
        return ModelInvalid(f"unsupported regime branch guard {gd!r}")
    if gd.count is None and len(ax_cnts.get(gd.axis, ())) > 1:
        return ModelInvalid(f"ambiguous branch on multi-count axis {gd.axis!r} without count")
    if gd.count is not None and {a for a, n, _ in schedule.counts if n == gd.count} != {gd.axis}:
        return ModelInvalid(f"branch count {gd.count!r} not bound to axis {gd.axis!r}")
    return br, gd


@dataclass(frozen=True, slots=True)
class Regime:
    """One contiguous sub-envelope served by one schedule with hardware boundary justifications."""

    envelope: pg.Envelope
    schedule: ScheduleIr
    assignment: pg.Assignment
    boundary: BranchReason | None = None
    dual_lower: float = 1.0
    primal_upper: float = 1.0
    optimal: bool = True
    fission: tuple[str, ...] = ()
    interchange: tuple[pg.AxisSwap, ...] = ()
    corner_targets: CornerTargets = ()
    boundaries: tuple[SplitMark, ...] = ()
    splits: tuple[pg.AxisSplit, ...] = ()
    derivation: tuple[Rewrite, ...] = ()
    fusions: tuple[Fuse, ...] = ()
    subtiles: tuple[SubTile, ...] = ()

    @classmethod
    def from_solved(
        cls,
        solved: SolvedRegion,
        env: pg.Envelope,
        boundary: BranchReason | None = None,
        boundaries: tuple[SplitMark, ...] = (),
    ) -> Regime:
        """Synthesizes a concrete `Regime` from a winning `SolvedRegion`."""
        sol = solved.solution
        sched, deriv = lower_derivation(solved.schedule, solved.program, sol.assignment)
        return cls(
            env, sched, sol.assignment, boundary, sol.dual_lower, sol.primal_upper,
            sol.optimal, solved.fission, solved.interchange, solved.corner_targets,
            boundaries, solved.splits, deriv, solved.fusions, solved.subtiles,
        )  # fmt: skip


@dataclass(frozen=True, slots=True)
class RegionQuery:
    """Envelope, hardware target, time budget, and optional corner targets for `solve_best`."""

    envelope: pg.Envelope
    target: pg.Target
    budget: Duration
    corner_targets: CornerTargets = ()
    tolerance: float = 0.03
    deadline: float | None = None
    floor_schedule: ScheduleIr | None = None
    narrowed_counts: tuple[tuple[str, str | None], ...] = ()

    def remaining(self) -> Duration:
        """Returns remaining budget capped by wall-clock `deadline` when present."""
        if self.deadline is None:
            return self.budget
        rem_us = max(0.0, (self.deadline - time.monotonic()) * 1e6)
        return Duration(min(self.budget.microseconds, rem_us))

    def expired(self, reserve_s: float = 0.0) -> bool:
        """Returns `True` iff wall-clock `deadline` is within `reserve_s` seconds."""
        return self.deadline is not None and time.monotonic() + reserve_s >= self.deadline

    def slice_query(
        self, envelope: pg.Envelope, share: float, corner_targets: CornerTargets = (),
        floor_us: float = 150_000.0, narrowed: tuple[tuple[str, str | None], ...] | None = None,
    ) -> RegionQuery:  # fmt: skip
        """Builds a child `RegionQuery` sharing `deadline` with `share` of remaining budget."""
        rem = self.remaining().microseconds
        sub = (
            max(floor_us, self.budget.microseconds * share)
            if self.deadline is None
            else min(max(floor_us, rem), max(floor_us, rem * share))
        )
        sub_dl = (
            None if self.deadline is None else min(self.deadline, time.monotonic() + sub * 1e-6)
        )
        nc = self.narrowed_counts if narrowed is None else narrowed
        return RegionQuery(
            envelope, self.target, Duration(sub), corner_targets,
            self.tolerance, sub_dl, self.floor_schedule, nc,
        )  # fmt: skip


@dataclass(frozen=True, slots=True)
class SolvedRegion:
    """Winning topology candidate and solved assignment for one sub-envelope."""

    schedule: ScheduleIr
    program: pg.Program
    solution: RegionSolution
    fission: tuple[str, ...] = ()
    interchange: tuple[pg.AxisSwap, ...] = ()
    corner_targets: CornerTargets = ()
    splits: tuple[pg.AxisSplit, ...] = ()
    fusions: tuple[Fuse, ...] = ()
    subtiles: tuple[SubTile, ...] = ()


SolveBestOutcome = SolvedRegion | ProvenInfeasible | Unknown | ModelInvalid
PartitionOutcome = tuple[Regime, ...] | ProvenInfeasible | Unknown | ModelInvalid


def exact_candidate_cost(
    ctx: sw.SweepContext,
    candidate: ScheduleIr,
    sig: tuple[sw.ChoicePoint, ...],
    point: int,
    budget: Duration | None = None,
) -> float:
    """Evaluates exact legality and period of `sig` at `point` by pinning choices in `Program`."""
    pin_budget = budget or Duration(250_000.0)
    prog = ctx.build_at(candidate, point)
    pins: list[pg.law.Allowed] = []
    for i in range(len(prog.parameters.operations)):
        if i >= len(sig):
            return math.inf
        matched = sw.match_choice(prog.parameters.choices[i], sig[i])
        if matched is None:
            return math.inf
        pins.append(pg.law.Allowed(f"pin_op{i}", (i,), ((int(matched.id),),)))
    res = solve_region(replace(prog, laws=(*prog.laws, *pins)), pin_budget)
    if isinstance(res, RegionSolution):
        return res.assignment.shapes[0].period.microseconds
    return math.inf


def full_covers_all(
    full: SolvedRegion,
    evaluations: tuple[sw.AxisEvaluation, ...],
    tolerance: float = 0.03,
    deadline: float | None = None,
) -> bool:
    """Validates single-regime cover using exact choice-pinned evaluation across all axes."""
    if full.solution.primal_upper > 1.0 + tolerance + 1e-6:
        return False
    full_sig = sw.choice_sig(full.program, full.solution.assignment)

    def validation_points(evaluation: sw.AxisEvaluation) -> tuple[int, ...]:
        pts = evaluation.cover.points
        if len(pts) <= 12:
            return pts
        lo, hi = evaluation.bounds
        must = {lo, hi, evaluation.cover.threshold, min(hi, evaluation.cover.threshold + 1)}

        def ratio_at(idx: int) -> float:
            best = evaluation.cover.best_costs[idx]
            if not math.isfinite(best):
                return 0.0
            worst = max(evaluation.cover.lower_costs[idx], evaluation.cover.upper_costs[idx])
            return worst / max(1e-9, best)

        ranked = sorted(range(len(pts)), key=ratio_at, reverse=True)
        must.update(pts[i] for i in ranked[:8])
        return tuple(sorted(must))

    def pin_budget() -> Duration:
        if deadline is None:
            return Duration(250_000.0)
        rem_us = max(50_000.0, (deadline - time.monotonic()) * 1e6)
        return Duration(min(250_000.0, rem_us))

    for evaluation in evaluations:
        lower_schedule, lower_sig = evaluation.lower_candidate
        upper_schedule, upper_sig = evaluation.upper_candidate
        pts = validation_points(evaluation)
        full_costs: list[float] = []
        ref_costs: list[float] = []
        for x in pts:
            if deadline is not None and time.monotonic() >= deadline:
                return False
            pb = pin_budget()
            full_costs.append(exact_candidate_cost(evaluation.ctx, full.schedule, full_sig, x, pb))
            ref_costs.append(
                min(
                    exact_candidate_cost(evaluation.ctx, lower_schedule, lower_sig, x, pb),
                    exact_candidate_cost(evaluation.ctx, upper_schedule, upper_sig, x, pb),
                )
            )
        if not covers_within(tuple(full_costs), tuple(ref_costs), tolerance):
            return False
    return True
