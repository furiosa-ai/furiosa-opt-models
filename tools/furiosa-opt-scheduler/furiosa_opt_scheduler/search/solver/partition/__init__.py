"""Multi-parametric critical-region cover over 1D/2D `Envelope`s via recursive splitting."""

from __future__ import annotations

import time
from dataclasses import replace
from functools import partial

from ....cost import Shape
from ....ir import schedule as sc
from ....ir.visa import VisaIr
from ....ir.work import MemorySpace
from ....machine import Duration, Machine
from ... import program as pg
from ...space import bound as space_bound
from ..adapt import ModelInvalid, solve_region
from . import cegis, dedup, topology, validate
from . import sweep as sw
from .cegis import refine_interior
from .dedup import dedup_regimes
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
)  # fmt: skip

__all__ = [
    "CornerTargets", "PartitionOutcome", "Regime", "RegionQuery", "Side", "SolveBestOutcome",
    "SolvedRegion", "SplitMark", "TopologyCandidate", "cegis", "corner_targets_of", "dedup",
    "dedup_regimes", "full_covers_all", "partition", "partition_region", "single_regime",
    "solve_best", "sub_targets", "topology", "topology_candidates", "validate",
]  # fmt: skip


def partition(
    schedule: sc.ScheduleIr, visa: VisaIr, envelope: pg.Envelope,
    target: Machine | pg.Target, budget: Duration,
) -> PartitionOutcome:  # fmt: skip
    """Covers `envelope` with minimal regimes via endpoint splitting, CEGIS, and deduplication."""
    resolved = pg.resolve_target(target)
    joined, max_depth = topology.max_partition_depth(schedule, visa, envelope, resolved)
    deadline = time.monotonic() + max(0.2, budget.microseconds * 1e-6)
    query = RegionQuery(envelope, resolved, budget, deadline=deadline, floor_schedule=schedule)
    initial = partition_region(schedule, joined, query, max_depth, {})
    if not isinstance(initial, tuple):
        return initial
    solve_q = partial(solve_best, schedule, joined)
    refined = (
        initial
        if query.expired(0.5) or not any(len(e.span) >= 3 for r in initial for e in r.envelope.axes)
        else refine_interior(schedule, joined, initial, query, solve_q)
    )
    return dedup_regimes(refined, query, solve_q) if isinstance(refined, tuple) else refined


def partition_region(
    schedule: sc.ScheduleIr, visa: VisaIr, query: RegionQuery, depth: int,
    cache: dict[tuple[tuple[str, int, int], ...], SolvedRegion] | None = None,
) -> PartitionOutcome:  # fmt: skip
    """Recursively splits `query.envelope` only along axes where hardware regret exceeds tol."""
    env, resolved = query.envelope, query.target
    if (mc := pg.loops.branch_count_error(schedule, env)) is not None:
        return ModelInvalid(mc[0])
    narrowed = dict(query.narrowed_counts)
    schedule = pg.loops.prune_branches(schedule, env, narrowed or None)
    ax_cnts: dict[str, set[str]] = {}
    for a, n, _ in schedule.counts:
        ax_cnts.setdefault(a, set()).add(n)
    if isinstance(br_chk := validate.branch_split_guard(schedule, ax_cnts), ModelInvalid):
        return br_chk
    if br_chk is not None:
        br, gd = br_chk
        for ax_i, e in enumerate(env.axes):
            if e.axis == gd.axis and e.span.start <= gd.threshold < e.span.stop - 1:
                s_lo = sw.slice_envelope(env, ax_i, range(e.span.start, gd.threshold + 1))
                s_hi = sw.slice_envelope(env, ax_i, range(gd.threshold + 1, e.span.stop))
                nc = tuple({**narrowed, gd.axis: gd.count}.items())
                q_lo, q_hi = (
                    query.slice_query(s_lo, 0.5, narrowed=nc),
                    query.slice_query(s_hi, 0.95, narrowed=nc),
                )
                l_res = partition_region(schedule, visa, q_lo, depth, cache)
                if isinstance(l_res, ModelInvalid):
                    return l_res
                r_res = partition_region(schedule, visa, q_hi, depth, cache)
                if isinstance(r_res, ModelInvalid):
                    return r_res
                if isinstance(l_res, tuple) and isinstance(r_res, tuple):
                    mark: SplitMark = (gd.axis, gd.threshold, br.reason, gd.count)
                    hd = replace(
                        l_res[0], boundary=l_res[0].boundary or br.reason,
                        boundaries=(mark, *l_res[0].boundaries),
                    )  # fmt: skip
                    return (hd, *l_res[1:], *r_res)
    var_axes = [
        (i, e) for i, e in enumerate(env.axes)
        if len(e.span) > 1 and len(ax_cnts.get(e.axis, ())) <= 1
    ]  # fmt: skip
    if not var_axes or depth <= 0 or query.expired(0.4):
        return single_regime(schedule, visa, query)

    pts_cache = cache if cache is not None else {}

    def solve_anchor(sub_env: pg.Envelope, share: float) -> SolveBestOutcome:
        key = tuple((a.axis, a.span.start, a.span.stop) for a in sub_env.axes)
        if key not in pts_cache:
            res = solve_best(schedule, visa, query.slice_query(sub_env, share))
            if isinstance(res, SolvedRegion):
                pts_cache[key] = res
            return res
        return pts_cache[key]

    anchor_share = 1.0 / max(6, 3 * len(var_axes))
    scored: list[tuple[sw.AxisEvaluation, CornerTargets, CornerTargets]] = []
    for ax_idx, entry in var_axes:
        if scored and query.expired(0.4):
            break
        lo, hi = entry.span.start, entry.span.stop - 1
        lower = solve_anchor(sw.slice_envelope(env, ax_idx, lo), anchor_share)
        upper = solve_anchor(sw.slice_envelope(env, ax_idx, hi), anchor_share)
        if isinstance(lower, ModelInvalid):
            return lower
        if isinstance(upper, ModelInvalid):
            return upper
        if not isinstance(lower, SolvedRegion) or not isinstance(upper, SolvedRegion):
            continue
        ctx = sw.SweepContext(
            schedule, visa, env, resolved, ax_idx, query.tolerance, query.floor_schedule
        )
        evaluation = sw.evaluate_axis(
            ctx, (lower.schedule, lower.program, lower.solution.assignment),
            (upper.schedule, upper.program, upper.solution.assignment),
            lower.fission != upper.fission or lower.splits != upper.splits, query.tolerance,
        )  # fmt: skip
        scored.append((
            evaluation, corner_targets_of(lower.program, lower.solution.assignment),
            corner_targets_of(upper.program, upper.solution.assignment),
        ))  # fmt: skip
    if not scored:
        return single_regime(schedule, visa, query)

    forcing = [item for item in scored if item[0].needs_split]
    best_targets: dict[Shape, Duration] = dict(query.corner_targets)
    for _, lower_targets, upper_targets in scored:
        for shape, dur in (*lower_targets, *upper_targets):
            if shape not in best_targets or dur < best_targets[shape]:
                best_targets[shape] = dur
    if (
        not query.expired(0.5) and all(not ev.is_cap and not ev.has_fission for ev, _, _ in scored)
        and (not forcing or max(ev.regret for ev, _, _ in forcing) <= 1.5)
    ):  # fmt: skip
        full = solve_best(
            schedule,
            visa,
            query.slice_query(env, 0.25 if forcing else 0.75, tuple(best_targets.items())),
        )
        if isinstance(full, ModelInvalid):
            return full
        evs = tuple(ev for ev, _, _ in scored)
        if isinstance(full, SolvedRegion) and (
            not forcing or full_covers_all(full, evs, query.tolerance, query.deadline)
        ):
            return (Regime.from_solved(full, env),)

    if not forcing:
        return single_regime(
            schedule, visa, replace(query, corner_targets=tuple(best_targets.items()))
        )
    win, lower_targets, upper_targets = max(forcing, key=lambda x: (int(x[0].is_cap), x[0].regret))
    lo, hi, th = *win.bounds, win.cover.threshold
    lim = resolved.compiler.dm_limit(resolved.machine)
    reason: sc.BranchReason = (
        sc.CapacityReason(resource=MemorySpace.DM, limit=lim)
        if win.is_cap
        else sc.CrossoverReason(low_label=f"{win.axis}<={th}", high_label=f"{win.axis}>{th}")
    )
    sub_lo = sw.slice_envelope(env, win.ctx.axis_idx, range(lo, th + 1))
    sub_hi = sw.slice_envelope(env, win.ctx.axis_idx, range(th + 1, hi + 1))
    lo_b, hi_b = query.slice_query(sub_lo, 0.12).budget, query.slice_query(sub_hi, 0.12).budget
    if depth <= 1:
        use_ct = query.remaining().microseconds > 6_000_000.0
        lo_ct = (
            sub_targets(win.ctx, (lo, th), lower_targets, lo_b, known_side=Side.LOWER)
            if use_ct else lower_targets
        )  # fmt: skip
        hi_ct = (
            sub_targets(win.ctx, (th + 1, hi), upper_targets, hi_b, known_side=Side.UPPER)
            if use_ct and query.remaining().microseconds > 4_000_000.0 else upper_targets
        )  # fmt: skip
        r_lo = solve_best(schedule, visa, query.slice_query(sub_lo, 0.48, lo_ct, 350_000.0))
        r_hi = solve_best(schedule, visa, query.slice_query(sub_hi, 0.90, hi_ct, 350_000.0))
        if isinstance(r_lo, ModelInvalid):
            return r_lo
        if isinstance(r_hi, ModelInvalid):
            return r_hi
        if not isinstance(r_lo, SolvedRegion) or not isinstance(r_hi, SolvedRegion):
            return single_regime(schedule, visa, query)
        if r_lo.schedule.body == r_hi.schedule.body and sw.choice_sig(
            r_lo.program, r_lo.solution.assignment
        ) == sw.choice_sig(r_hi.program, r_hi.solution.assignment):
            return single_regime(schedule, visa, query)
        return (
            Regime.from_solved(r_lo, sub_lo, reason, ((win.axis, th, reason),)),
            Regime.from_solved(r_hi, sub_hi),
        )
    q_l = query.slice_query(sub_lo, 0.5, lower_targets)
    q_r = query.slice_query(sub_hi, 0.95, upper_targets)
    left = partition_region(schedule, visa, q_l, depth - 1, pts_cache)
    if isinstance(left, ModelInvalid):
        return left
    right = partition_region(schedule, visa, q_r, depth - 1, pts_cache)
    if isinstance(right, ModelInvalid):
        return right
    if not isinstance(left, tuple) or not isinstance(right, tuple):
        return single_regime(schedule, visa, query)
    head = replace(
        left[0], boundary=left[0].boundary or reason,
        boundaries=((win.axis, th, reason), *left[0].boundaries),
    )  # fmt: skip
    return (head, *left[1:], *right)


def solve_best(schedule: sc.ScheduleIr, visa: VisaIr, query: RegionQuery) -> SolveBestOutcome:
    """Solves all topologies with sound `Space[Topology, Proof]` Branch-and-Bound pruning."""
    return space_bound.solve_best(
        pg.loops.prune_branches(schedule, query.envelope), visa, query, solver=solve_region
    )


def single_regime(schedule: sc.ScheduleIr, visa: VisaIr, query: RegionQuery) -> PartitionOutcome:
    """Solves `query.envelope` as one undivided `Regime`, preserving exact non-feasible status."""
    best = solve_best(schedule, visa, query)
    return (Regime.from_solved(best, query.envelope),) if isinstance(best, SolvedRegion) else best


def sub_targets(
    ctx: sw.SweepContext, bounds: tuple[int, int], known: CornerTargets,
    budget: Duration, *, known_side: Side,
) -> CornerTargets:  # fmt: skip
    """Solves the missing split-point corner target to calibrate sub-regime relative regret."""
    raw = (ctx.base_schedule, ctx.visa, ctx.envelope, ctx.target, ctx.axis_idx, ctx.floor_schedule)
    return topology.sub_targets(raw, bounds, known, (budget, known_side), solve_best)
