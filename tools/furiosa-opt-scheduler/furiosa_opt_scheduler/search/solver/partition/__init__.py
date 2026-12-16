"""Multi-parametric critical-region cover over 1D/2D `Envelope`s via recursive splitting."""

from __future__ import annotations

import time
from dataclasses import replace

from ....cost import Shape
from ....ir.schedule import Branch, BranchReason, CapacityReason, CrossoverReason, ScheduleIr
from ....ir.visa import VisaIr
from ....ir.work import MemorySpace
from ....machine import Duration, Machine
from ... import program as pg
from ...space import bound as space_bound
from ..adapt import ModelInvalid, solve_region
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
    cache: dict[tuple[tuple[str, int, int], ...], SolvedRegion] = {}
    initial = partition_region(schedule, joined, query, max_depth, cache)
    if (
        not isinstance(initial, tuple) or query.expired(0.5)
        or not any(len(e.span) >= 3 for r in initial for e in r.envelope.axes)
    ):  # fmt: skip
        return initial
    return refine_interior(
        schedule, joined, initial, query, lambda q: solve_best(schedule, joined, q)
    )


def partition_region(
    schedule: ScheduleIr,
    visa: VisaIr,
    query: RegionQuery,
    depth: int,
    cache: dict[tuple[tuple[str, int, int], ...], SolvedRegion] | None = None,
) -> PartitionOutcome:
    """Recursively splits `query.envelope` only along axes where hardware regret exceeds tol."""
    env, resolved = query.envelope, query.target
    schedule = pg.loops.prune_branches(schedule, env)
    if len(schedule.body) == 1 and isinstance(br := schedule.body[0], Branch):
        for ax_i, e in enumerate(env.axes):
            if e.axis == br.axis and e.span.start <= br.threshold < e.span.stop - 1:
                s_lo = sw.slice_envelope(env, ax_i, range(e.span.start, br.threshold + 1))
                s_hi = sw.slice_envelope(env, ax_i, range(br.threshold + 1, e.span.stop))
                q_lo, q_hi = query.slice_query(s_lo, 0.5), query.slice_query(s_hi, 0.95)
                l_res = partition_region(schedule, visa, q_lo, depth, cache)
                if isinstance(l_res, ModelInvalid):
                    return l_res
                r_res = partition_region(schedule, visa, q_hi, depth, cache)
                if isinstance(r_res, ModelInvalid):
                    return r_res
                if isinstance(l_res, tuple) and isinstance(r_res, tuple):
                    mark = (br.axis, br.threshold, br.reason)
                    hd = replace(
                        l_res[0], boundary=l_res[0].boundary or br.reason,
                        boundaries=(mark, *l_res[0].boundaries),
                    )  # fmt: skip
                    return (hd, *l_res[1:], *r_res)
    var_axes = [(i, e) for i, e in enumerate(env.axes) if len(e.span) > 1]
    if not var_axes or depth <= 0 or query.expired(0.4):
        return single_regime(schedule, visa, query)

    pts_cache = cache if cache is not None else {}

    def solve_anchor(sub_env: pg.Envelope, share: float) -> SolveBestOutcome:
        key = tuple((a.axis, a.span.start, a.span.stop) for a in sub_env.axes)
        if key in pts_cache:
            return pts_cache[key]
        res = solve_best(schedule, visa, query.slice_query(sub_env, share))
        if isinstance(res, SolvedRegion):
            pts_cache[key] = res
        return res

    anchor_share = 1.0 / max(6, 3 * len(var_axes))
    scored: list[tuple[sw.AxisEvaluation, CornerTargets, CornerTargets]] = []
    for ax_idx, entry in var_axes:
        if scored and query.expired(0.4):
            break
        lo, hi = entry.span.start, entry.span.stop - 1
        lower = solve_anchor(sw.slice_envelope(env, ax_idx, lo), anchor_share)
        upper = solve_anchor(sw.slice_envelope(env, ax_idx, hi), anchor_share)
        for res in (lower, upper):
            if isinstance(res, ModelInvalid):
                return res
        if not isinstance(lower, SolvedRegion) or not isinstance(upper, SolvedRegion):
            continue
        ctx = sw.SweepContext(schedule, visa, env, resolved, ax_idx, query.tolerance)
        evaluation = sw.evaluate_axis(
            ctx,
            (lower.schedule, lower.program, lower.solution.assignment),
            (upper.schedule, upper.program, upper.solution.assignment),
            lower.fission != upper.fission or lower.splits != upper.splits,
            query.tolerance,
        )
        lower_targets = corner_targets_of(lower.program, lower.solution.assignment)
        upper_targets = corner_targets_of(upper.program, upper.solution.assignment)
        scored.append((evaluation, lower_targets, upper_targets))
    if not scored:
        return single_regime(schedule, visa, query)

    forcing = [item for item in scored if item[0].needs_split]
    best_targets: dict[Shape, Duration] = dict(query.corner_targets)
    for _, lower_targets, upper_targets in scored:
        for shape, dur in (*lower_targets, *upper_targets):
            if shape not in best_targets or dur < best_targets[shape]:
                best_targets[shape] = dur
    full_solved: SolvedRegion | None = None
    if (
        not query.expired(0.5)
        and all(not ev.is_cap and not ev.has_fission for ev, _, _ in scored)
        and (not forcing or max(ev.regret for ev, _, _ in forcing) <= 1.5)
    ):
        full_q = query.slice_query(env, 0.25 if forcing else 0.75, tuple(best_targets.items()))
        full = solve_best(schedule, visa, full_q)
        if isinstance(full, ModelInvalid):
            return full
        evs = tuple(ev for ev, _, _ in scored)
        if isinstance(full, SolvedRegion):
            full_solved = full
            if not forcing or full_covers_all(full, evs, query.tolerance, query.deadline):
                return (Regime.from_solved(full, env),)

    fallback = (Regime.from_solved(full_solved, env),) if full_solved is not None else None
    if not forcing:
        return fallback or single_regime(
            schedule, visa, replace(query, corner_targets=tuple(best_targets.items()))
        )

    win, lower_targets, upper_targets = max(
        forcing, key=lambda item: (int(item[0].is_cap), item[0].regret)
    )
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
        lower_budget = query.slice_query(sub_lo, 0.12).budget
        upper_budget = query.slice_query(sub_hi, 0.12).budget
        lo_ct = (
            sub_targets(win.ctx, (lo, th), lower_targets, lower_budget, known_side=Side.LOWER)
            if use_ct else lower_targets
        )  # fmt: skip
        hi_ct = (
            sub_targets(win.ctx, (th + 1, hi), upper_targets, upper_budget, known_side=Side.UPPER)
            if use_ct and query.remaining().microseconds > 4_000_000.0 else upper_targets
        )  # fmt: skip
        r_lo = solve_best(schedule, visa, query.slice_query(sub_lo, 0.48, lo_ct, 350_000.0))
        r_hi = solve_best(schedule, visa, query.slice_query(sub_hi, 0.90, hi_ct, 350_000.0))
        for res in (r_lo, r_hi):
            if isinstance(res, ModelInvalid):
                return res
        if not isinstance(r_lo, SolvedRegion) or not isinstance(r_hi, SolvedRegion):
            return fallback if fallback is not None else single_regime(schedule, visa, query)
        lo_reg = Regime.from_solved(r_lo, sub_lo, reason, ((win.axis, th, reason),))
        return (lo_reg, Regime.from_solved(r_hi, sub_hi))

    q_lo = query.slice_query(sub_lo, 0.5, lower_targets)
    left = partition_region(schedule, visa, q_lo, depth - 1, pts_cache)
    if isinstance(left, ModelInvalid):
        return left
    q_hi = query.slice_query(sub_hi, 0.95, upper_targets)
    right = partition_region(schedule, visa, q_hi, depth - 1, pts_cache)
    if isinstance(right, ModelInvalid):
        return right
    if not isinstance(left, tuple) or not isinstance(right, tuple):
        return fallback if fallback is not None else single_regime(schedule, visa, query)
    head = replace(
        left[0], boundary=left[0].boundary or reason,
        boundaries=((win.axis, th, reason), *left[0].boundaries),
    )  # fmt: skip
    return (head, *left[1:], *right)


def single_regime(schedule: ScheduleIr, visa: VisaIr, query: RegionQuery) -> PartitionOutcome:
    """Solves `query.envelope` as one undivided `Regime`, preserving exact non-feasible status."""
    best = solve_best(schedule, visa, query)
    if isinstance(best, SolvedRegion):
        return (Regime.from_solved(best, query.envelope),)
    return best


def solve_best(schedule: ScheduleIr, visa: VisaIr, query: RegionQuery) -> SolveBestOutcome:
    """Solves all topologies with sound `Space[Topology, Proof]` Branch-and-Bound pruning."""
    pruned = pg.loops.prune_branches(schedule, query.envelope)
    return space_bound.solve_best(pruned, visa, query, solver=solve_region)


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
