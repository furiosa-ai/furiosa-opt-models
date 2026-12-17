"""Interior CEGIS counterexample refinement, candidate pricing, and adjacent regime dedup."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from ...cost import timeline as cost_timeline
from ...cost.floor import floor as cost_floor
from ...ir.schedule import ir as sc
from ...ir.schedule.rewrite.clone import check_capacity
from ...ir.visa.ir import VisaIr
from ...machine import Duration
from ...result import Err
from ..branch import compose_branch
from ..certificate import (
    LeafProof,
    ModelInvalid,
    PartitionOutcome,
    PartitionSolved,
    RegionSolved,
    SplitProof,
    Target,
    envelope_bounds,
    slice_envelope,
)
from ..space.proof import Envelope
from ..space.sequence import collect_folds
from .nest import NestQuery, solve_nests
from .scalar import breakpoint_cover, collect_breakpoints, covers_within

__all__ = [
    "EvalCtx",
    "MAX_CEGIS_ROUNDS",
    "dedup_proof",
    "eval_schedule_at",
    "refine_proof",
    "same_leaf_decisions",
]

MAX_CEGIS_ROUNDS = 2


@dataclass(frozen=True, slots=True)
class EvalCtx:
    """Shared context for evaluating candidate schedules across an `Envelope`."""

    source: sc.ScheduleIr
    visa: VisaIr
    target: Target
    tolerance: float = 0.03
    deadline: float = 0.0
    memo: dict[tuple[int, int, int], float] = field(default_factory=dict)


def eval_schedule_at(
    sched: sc.ScheduleIr, ctx: EvalCtx, env: Envelope, ax_idx: int, point: int
) -> float:
    """Evaluates `sched` at integer `point` on `env.axes[ax_idx]` (`inf` if illegal/overflow)."""
    key = (id(sched), ax_idx, point)
    if (hit := ctx.memo.get(key)) is not None:
        return hit
    pt_env = slice_envelope(env, ax_idx, point)
    shape = pt_env.corners()[0]
    bounds = envelope_bounds(pt_env)
    src_axes = {f.axis for f in collect_folds(ctx.source) if f.tile is not None}
    cur_axes = {f.axis for f in collect_folds(sched) if f.tile is not None}
    for ax in src_axes - cur_axes:
        low = ax.lower()
        cur_tiles = [
            sz for vt in sched.values.values() if not isinstance(vt, sc.Hbm | sc.Opaque)
            for sym, sz in vt.axis_sizes().items() if sym == ax or low in sym.lower()
        ]  # fmt: skip
        orig_tiles = [f.tile for f in collect_folds(ctx.source) if f.axis == ax and f.tile]
        if bounds.get(ax, 1) > (min(cur_tiles) if cur_tiles else max(orig_tiles, default=1)):
            ctx.memo[key] = math.inf
            return math.inf
    for vt in sched.values.values():
        if check_capacity(vt, "Eval", ctx.target.machine, bounds) is not None:
            ctx.memo[key] = math.inf
            return math.inf
    tl = cost_timeline.estimate(
        sched,
        shape,
        ctx.target.machine,
        visa=ctx.visa,
        compiler=ctx.target.compiler,
    )
    val = tl.total.upper.microseconds
    ctx.memo[key] = val
    return val


def same_leaf_decisions(a: LeafProof, b: LeafProof) -> bool:
    """Returns `True` iff two adjacent `LeafProof`s carry identical structural decisions."""
    if a.derivation == b.derivation:
        return True
    sa, sb = a.solution, b.solution
    return (
        sa.sequence.tiles == sb.sequence.tiles
        and sa.sequence.hoists == sb.sequence.hoists
        and sa.sequence.shifts == sb.sequence.shifts
        and sa.tensor.layouts == sb.tensor.layouts
        and sa.tensor.edges == sb.tensor.edges
        and sa.method.methods == sb.method.methods
    )


def dedup_proof(solved: PartitionSolved, ctx: EvalCtx) -> PartitionSolved | ModelInvalid:
    """Collapses adjacent identical `LeafProof` siblings bottom-up when merged cover holds."""
    match solved.proof:
        case LeafProof():
            return solved
        case SplitProof(axis=ax, then_proof=tp, else_proof=ep):
            if not isinstance(tp, LeafProof) or not isinstance(ep, LeafProof):
                return solved
            if not same_leaf_decisions(tp, ep):
                return solved
            ax_i = next((i for i, e in enumerate(tp.envelope.axes) if e.axis == ax), None)
            if ax_i is None:
                return solved
            lo = tp.envelope.axes[ax_i].span.start
            hi = ep.envelope.axes[ax_i].span.stop - 1
            merged_env = slice_envelope(tp.envelope, ax_i, range(lo, hi + 1))
            rem = max(0.1, ctx.deadline - time.monotonic())
            res = solve_nests(
                ctx.source,
                ctx.visa,
                NestQuery(merged_env, ctx.target, Duration(rem * 1e6), deadline=ctx.deadline),
            )
            if isinstance(res, ModelInvalid):
                return res
            limit = solved.primal_upper + ctx.tolerance
            if isinstance(res, RegionSolved) and res.primal_upper <= limit:
                leaf = LeafProof(merged_env, res.derivation, res.solution, res.corner_targets)
                return PartitionSolved(
                    res.schedule, leaf, res.dual_lower, res.primal_upper,
                    res.optimal, (*solved.pruned, *res.pruned),
                )  # fmt: skip
            return solved


def refine_proof(solved: PartitionSolved, ctx: EvalCtx) -> PartitionOutcome:
    """Runs up to `MAX_CEGIS_ROUNDS` of interior counterexample discovery on `LeafProof`s."""
    machine = ctx.target.machine

    def scan_leaf(leaf: LeafProof, sched: sc.ScheduleIr) -> tuple[int, int, float] | None:
        best_hit: tuple[int, int, float] | None = None
        tiles = tuple(sorted({t for t in leaf.solution.sequence.tiles.values() if t > 1}))
        for ax_i, entry in enumerate(leaf.envelope.axes):
            if len(entry.span) < 3:
                continue
            lo, hi = entry.span.start, entry.span.stop - 1
            pts = collect_breakpoints(lo, hi, tiles, extra=((lo + hi) // 2,))
            for x in pts:
                if x <= lo or x >= hi:
                    continue
                pt_shape = slice_envelope(leaf.envelope, ax_i, x).corners()[0]
                fl = cost_floor(
                    ctx.source, ctx.visa, pt_shape, machine, single_period=True
                ).duration.microseconds
                cost = eval_schedule_at(sched, ctx, leaf.envelope, ax_i, x)
                ratio = cost / fl if fl > 0.0 else 1.0
                if ratio > 1.0 + ctx.tolerance + 1e-6 and (best_hit is None or ratio > best_hit[2]):
                    best_hit = (ax_i, x, ratio)
        return best_hit

    def refine_leaf(leaf: LeafProof, sched: sc.ScheduleIr) -> PartitionOutcome:
        env = leaf.envelope
        hit = scan_leaf(leaf, sched)
        if hit is None:
            return PartitionSolved(sched, leaf, 0.0, 0.0, False)
        ax_i, x_mid, _ = hit
        entry = env.axes[ax_i]
        lo, hi = entry.span.start, entry.span.stop - 1
        rem_b = Duration(max(0.1, (ctx.deadline - time.monotonic()) * 0.35) * 1e6)
        mid_env = slice_envelope(env, ax_i, x_mid)
        mid_res = solve_nests(
            ctx.source, ctx.visa, NestQuery(mid_env, ctx.target, rem_b, (), ctx.deadline)
        )
        if isinstance(mid_res, ModelInvalid):
            return mid_res
        if not isinstance(mid_res, RegionSolved):
            return PartitionSolved(sched, leaf, 0.0, 0.0, False)
        cur_mid = eval_schedule_at(sched, ctx, env, ax_i, x_mid)
        new_mid = eval_schedule_at(mid_res.schedule, ctx, env, ax_i, x_mid)
        if new_mid * (1.0 + ctx.tolerance) >= cur_mid:
            return PartitionSolved(sched, leaf, 0.0, 0.0, False)
        tiles = tuple(
            sorted(
                {*leaf.solution.sequence.tiles.values(), *mid_res.solution.sequence.tiles.values()}
            )
        )
        cov = breakpoint_cover(
            (lo, hi),
            lambda x: eval_schedule_at(sched, ctx, env, ax_i, x),
            lambda x: eval_schedule_at(mid_res.schedule, ctx, env, ax_i, x),
            breakpoints=collect_breakpoints(lo, hi, tiles, extra=(x_mid,)),
            tolerance=ctx.tolerance,
        )
        if covers_within(cov.lower_costs, cov.best_costs, ctx.tolerance):
            return PartitionSolved(sched, leaf, 0.0, 0.0, False)
        th = min(hi - 1, max(lo, cov.threshold))
        e_lo = slice_envelope(env, ax_i, range(lo, th + 1))
        e_hi = slice_envelope(env, ax_i, range(th + 1, hi + 1))
        half_b = Duration(max(0.1, (ctx.deadline - time.monotonic()) * 0.45) * 1e6)
        r_lo = solve_nests(
            ctx.source, ctx.visa, NestQuery(e_lo, ctx.target, half_b, (), ctx.deadline)
        )
        if isinstance(r_lo, ModelInvalid):
            return r_lo
        r_hi = solve_nests(
            ctx.source, ctx.visa, NestQuery(e_hi, ctx.target, half_b, (), ctx.deadline)
        )
        if isinstance(r_hi, ModelInvalid):
            return r_hi
        if not isinstance(r_lo, RegionSolved) or not isinstance(r_hi, RegionSolved):
            return PartitionSolved(sched, leaf, 0.0, 0.0, False)
        comp = compose_branch(entry.axis, th, r_lo.schedule, r_hi.schedule)
        if isinstance(comp, Err):
            return PartitionSolved(sched, leaf, 0.0, 0.0, False)
        sp = SplitProof(
            entry.axis,
            th,
            LeafProof(e_lo, r_lo.derivation, r_lo.solution, r_lo.corner_targets),
            LeafProof(e_hi, r_hi.derivation, r_hi.solution, r_hi.corner_targets),
        )
        return PartitionSolved(
            comp.value, sp, max(r_lo.dual_lower, r_hi.dual_lower),
            max(r_lo.primal_upper, r_hi.primal_upper),
            r_lo.optimal and r_hi.optimal, (*r_lo.pruned, *r_hi.pruned),
        )  # fmt: skip

    cur = solved
    for _ in range(MAX_CEGIS_ROUNDS):
        if time.monotonic() >= ctx.deadline - 0.1 or not isinstance(cur.proof, LeafProof):
            break
        nxt = refine_leaf(cur.proof, cur.schedule)
        if isinstance(nxt, ModelInvalid):
            return nxt
        if isinstance(nxt, PartitionSolved) and nxt.proof != cur.proof:
            cur = PartitionSolved(
                nxt.schedule, nxt.proof, nxt.dual_lower, nxt.primal_upper,
                nxt.optimal, (*cur.pruned, *nxt.pruned),
            )  # fmt: skip
        else:
            break
    return cur
