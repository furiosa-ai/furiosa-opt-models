"""Multi-parametric critical-region cover over 1D/2D `Envelope`s via recursive splitting."""

from __future__ import annotations

import time
from dataclasses import replace

from ....cost import Shape
from ....ir.schedule import BranchReason, CapacityReason, CrossoverReason, ScheduleIr
from ....ir.visa import VisaIr
from ....ir.work import MemorySpace
from ....machine import Duration, Machine
from ... import program as pg
from ..adapt import ModelInvalid, ProvenInfeasible, RegionSolution, Unknown, solve_region
from . import cegis, topology, validate
from . import sweep as sw
from .cegis import refine_interior
from .topology import TopologyCandidate, topology_candidates
from .validate import (
    CornerTargets,
    PartitionOutcome,
    Regime,
    RegionQuery,
    Side,
    SolveBestOutcome,
    SolvedRegion,
    SplitMark,
    corner_targets_of,
    full_covers_all,
)

__all__ = [
    "CornerTargets", "PartitionOutcome", "Regime", "RegionQuery", "Side", "SolveBestOutcome",
    "SolvedRegion", "SplitMark", "TopologyCandidate", "cegis", "corner_targets_of",
    "full_covers_all", "partition", "partition_region", "single_regime", "solve_best",
    "sub_targets", "topology", "topology_candidates", "validate",
]  # fmt: skip


def partition(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: pg.Envelope,
    target: Machine | pg.Target,
    budget: Duration,
) -> PartitionOutcome:
    """Covers `envelope` with minimal regimes via endpoint splitting + interior CEGIS refinement."""
    resolved = pg.resolve_target(target)
    layouts = {t.name: t for t in schedule.tensors}
    orig_sites, _, tiled = pg.loops.collect_sites(schedule.body, schedule.counts, layouts)
    joined = visa.join([site.run for site in orig_sites])
    narrow = resolved.machine.chip.cluster.pe.tu.te.narrow_rows
    cands = (len(pg.loops.tile_candidates(e, envelope, len(tiled), narrow, layouts)) for e in tiled)
    var_n = sum(len(e.span) > 1 for e in envelope.axes)
    max_depth = max(2, min(6, max(cands, default=1) - 1), var_n)
    deadline = time.monotonic() + max(0.2, budget.microseconds * 1e-6)
    query = RegionQuery(envelope, resolved, budget, deadline=deadline)
    initial = partition_region(schedule, joined, query, max_depth)
    if (
        not isinstance(initial, tuple) or query.expired(0.5)
        or not any(len(e.span) >= 3 for r in initial for e in r.envelope.axes)
    ):  # fmt: skip
        return initial
    return refine_interior(
        schedule, joined, initial, query, lambda q: solve_best(schedule, joined, q)
    )


def partition_region(
    schedule: ScheduleIr, visa: VisaIr, query: RegionQuery, depth: int
) -> PartitionOutcome:
    """Recursively splits `query.envelope` only along axes where hardware regret exceeds tol."""
    env, resolved = query.envelope, query.target
    var_axes = [(i, e) for i, e in enumerate(env.axes) if len(e.span) > 1]
    if not var_axes or depth <= 0 or query.expired(0.4):
        return single_regime(schedule, visa, query)

    anchor_share = 1.0 / max(6, 3 * len(var_axes))
    scored: list[tuple[sw.AxisEvaluation, CornerTargets, CornerTargets]] = []
    for ax_idx, entry in var_axes:
        if scored and query.expired(0.4):
            break
        lo, hi = entry.span.start, entry.span.stop - 1
        lo_b = solve_best(
            schedule, visa, query.slice_query(sw.slice_envelope(env, ax_idx, lo), anchor_share)
        )
        hi_b = solve_best(
            schedule, visa, query.slice_query(sw.slice_envelope(env, ax_idx, hi), anchor_share)
        )
        for res in (lo_b, hi_b):
            if isinstance(res, ModelInvalid):
                return res
        if not isinstance(lo_b, SolvedRegion) or not isinstance(hi_b, SolvedRegion):
            continue
        ctx = sw.SweepContext(schedule, visa, env, resolved, ax_idx, query.tolerance)
        evaluation = sw.evaluate_axis(
            ctx,
            (lo_b.schedule, lo_b.program, lo_b.solution.assignment),
            (hi_b.schedule, hi_b.program, hi_b.solution.assignment),
            lo_b.fission != hi_b.fission or lo_b.splits != hi_b.splits,
            query.tolerance,
        )
        lo_t = corner_targets_of(lo_b.program, lo_b.solution.assignment)
        hi_t = corner_targets_of(hi_b.program, hi_b.solution.assignment)
        scored.append((evaluation, lo_t, hi_t))
    if not scored:
        return single_regime(schedule, visa, query)

    forcing = [item for item in scored if item[0].needs_split]
    if not query.expired(0.5) and all(
        not evaluation.is_cap and not evaluation.has_fission for evaluation, _, _ in scored
    ):
        best_targets: dict[Shape, Duration] = {}
        for _, lo_t, hi_t in scored:
            for shape, dur in (*lo_t, *hi_t):
                if shape not in best_targets or dur < best_targets[shape]:
                    best_targets[shape] = dur
        full_share = 0.25 if forcing else 0.75
        full = solve_best(
            schedule, visa, query.slice_query(env, full_share, tuple(best_targets.items()))
        )
        if isinstance(full, ModelInvalid):
            return full
        if isinstance(full, SolvedRegion) and (
            not forcing
            or full_covers_all(
                full, tuple(ev for ev, _, _ in scored), query.tolerance, query.deadline
            )
        ):
            return (Regime.from_solved(full, env),)

    if not forcing:
        return single_regime(schedule, visa, query)

    win, lo_t, hi_t = max(forcing, key=lambda item: (int(item[0].is_cap), item[0].regret))
    lo, hi = win.bounds
    th = win.cover.threshold
    reason: BranchReason = (
        CapacityReason(resource=MemorySpace.DM, limit=resolved.compiler.dm_limit(resolved.machine))
        if win.is_cap
        else CrossoverReason(low_label=f"{win.axis}<={th}", high_label=f"{win.axis}>{th}")
    )
    sub_lo = sw.slice_envelope(env, win.ctx.axis_idx, range(lo, th + 1))
    sub_hi = sw.slice_envelope(env, win.ctx.axis_idx, range(th + 1, hi + 1))
    if depth <= 1:
        use_ct = query.remaining().microseconds > 6_000_000.0
        lo_b, hi_b = query.slice_query(sub_lo, 0.12).budget, query.slice_query(sub_hi, 0.12).budget
        lo_ct = (
            sub_targets(win.ctx, (lo, th), lo_t, lo_b, known_side=Side.LOWER) if use_ct else lo_t
        )
        hi_ct = (
            sub_targets(win.ctx, (th + 1, hi), hi_t, hi_b, known_side=Side.UPPER)
            if use_ct and query.remaining().microseconds > 4_000_000.0
            else hi_t
        )
        r_lo = solve_best(schedule, visa, query.slice_query(sub_lo, 0.48, lo_ct, 1_000_000.0))
        r_hi = solve_best(schedule, visa, query.slice_query(sub_hi, 0.90, hi_ct, 1_000_000.0))
        for res in (r_lo, r_hi):
            if isinstance(res, ModelInvalid):
                return res
        if not isinstance(r_lo, SolvedRegion) or not isinstance(r_hi, SolvedRegion):
            return single_regime(schedule, visa, query)
        lo_reg = Regime.from_solved(r_lo, sub_lo, reason, ((win.axis, th, reason),))
        return (lo_reg, Regime.from_solved(r_hi, sub_hi))

    left = partition_region(schedule, visa, query.slice_query(sub_lo, 0.5), depth - 1)
    if isinstance(left, ModelInvalid):
        return left
    right = partition_region(schedule, visa, query.slice_query(sub_hi, 0.95), depth - 1)
    if isinstance(right, ModelInvalid):
        return right
    if not isinstance(left, tuple) or not isinstance(right, tuple):
        return single_regime(schedule, visa, query)
    head = replace(
        left[0],
        boundary=left[0].boundary or reason,
        boundaries=((win.axis, th, reason), *left[0].boundaries),
    )
    return (head, *left[1:], *right)


def single_regime(schedule: ScheduleIr, visa: VisaIr, query: RegionQuery) -> PartitionOutcome:
    """Solves `query.envelope` as one undivided `Regime`, preserving exact non-feasible status."""
    best = solve_best(schedule, visa, query)
    if isinstance(best, SolvedRegion):
        return (Regime.from_solved(best, query.envelope),)
    return best


def solve_best(schedule: ScheduleIr, visa: VisaIr, query: RegionQuery) -> SolveBestOutcome:
    """Solves all topologies with sound disjunctive bounds (excluding only ProvenInfeasible)."""
    cands = topology_candidates(schedule, visa, query)
    has_alt = any(c.fission or c.splits for c in cands)
    feas: list[SolvedRegion] = []
    unknown_lbs: list[float] = []
    infeas_names: list[str] = []
    for idx, tc in enumerate(cands):
        if idx > 0 and feas and not tc.fission and query.expired(0.2):
            break
        rem_b = query.remaining().microseconds
        left = len(cands) - idx
        is_key = bool(tc.fission or (not feas and (tc.splits or (idx == 0 and not has_alt))))
        sub_b = Duration(max(1_000_000.0 if is_key else 400_000.0, rem_b / left))
        opts = pg.BuildOptions(None if tc.schedule is schedule else schedule, query.corner_targets)
        prog = pg.build(tc.schedule, visa, query.envelope, query.target, opts)
        res = solve_region(prog, sub_b)
        match res:
            case RegionSolution():
                feas.append(
                    SolvedRegion(
                        tc.schedule, prog, res, tc.fission, tc.interchange,
                        query.corner_targets, tc.splits,
                    )
                )  # fmt: skip
            case Unknown():
                unknown_lbs.append(res.lower_bound)
            case ProvenInfeasible():
                infeas_names.extend(res.constraints)
            case ModelInvalid():
                return res
    if not feas:
        if unknown_lbs:
            return Unknown(lower_bound=min(unknown_lbs))
        return ProvenInfeasible(constraints=tuple(dict.fromkeys(infeas_names)) or ("infeasible",))
    win = min(feas, key=lambda c: c.solution.primal_upper)
    dual_lo = min((*(c.solution.dual_lower for c in feas), *unknown_lbs))
    primal_hi = win.solution.primal_upper
    opt = (not unknown_lbs) and dual_lo >= primal_hi - 1e-6 and win.solution.optimal
    merged = RegionSolution(win.solution.assignment, dual_lo, primal_hi, opt)
    return SolvedRegion(
        win.schedule, win.program, merged, win.fission, win.interchange,
        query.corner_targets, win.splits,
    )  # fmt: skip


def sub_targets(
    ctx: sw.SweepContext, bounds: tuple[int, int], known: CornerTargets,
    budget: Duration, *, known_side: Side,
) -> CornerTargets:  # fmt: skip
    """Solves the missing split-point corner target to calibrate sub-regime relative regret."""
    if bounds[0] == bounds[1]:
        return ()
    other = bounds[1] if known_side == Side.LOWER else bounds[0]
    other_env = sw.slice_envelope(ctx.envelope, ctx.axis_idx, other)
    sol = solve_best(ctx.base_schedule, ctx.visa, RegionQuery(other_env, ctx.target, budget))
    if not isinstance(sol, SolvedRegion):
        return ()
    other_t = corner_targets_of(sol.program, sol.solution.assignment)
    return (known + other_t) if known_side == Side.LOWER else (other_t + known)
