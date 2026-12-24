"""Full-digest point/rectangle memoization and 2D interior counterexample refinement."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ...cost import timeline as cost_timeline
from ...cost.events import fold_trips
from ...cost.floor import floor as cost_floor
from ...ir.schedule import ir as sc
from ...ir.schedule.algebra import iter_folds
from ...ir.schedule.rewrite.clone import check_capacity
from ...ir.visa.control import Launch
from ...ir.visa.ir import VisaIr
from ..certificate import (
    LeafProof,
    ModelInvalid,
    PartitionOutcome,
    PartitionSolved,
    ProvenInfeasible,
    RegionOutcome,
    RegionSolved,
    Target,
    Unknown,
    envelope_bounds,
    slice_envelope,
)
from ..space.proof import AxisRange, Envelope, uncovered_launch_witnesses
from ..space.sequence import collect_folds
from .scalar import collect_breakpoints

__all__ = [
    "EvalCtx",
    "MAX_CEGIS_ROUNDS",
    "PointKey",
    "RectKey",
    "RectMemoEntry",
    "envelope_launch_digest",
    "eval_schedule_at",
    "eval_schedule_point",
    "interior_candidates",
    "launch_digest",
    "launch_exceptions",
    "point_envelope",
    "rect_key",
    "refine_leaf_proof",
    "scan_interior_2d",
    "schedule_digest",
    "target_digest",
]

MAX_CEGIS_ROUNDS = 2
DEFAULT_PAGE_STEP = 64

PointKey = tuple[str, tuple[tuple[str, int], ...], str, str]
RectKey = tuple[tuple[tuple[str, int, int], ...], str, str, str]


@dataclass(frozen=True, slots=True)
class RectMemoEntry:
    """Cached rectangle solve result preserving timed-out bounds without caching as infeasible."""

    outcome: RegionSolved | ProvenInfeasible | Unknown
    dual_lower: float
    optimal: bool


def launch_digest(launch: Launch | None) -> str:
    """Returns deterministic digest of `Launch` metadata and all runtime input words."""
    if launch is None:
        return "none"
    h = hashlib.blake2b(digest_size=16)
    h.update(launch.digest.encode())
    for inp in launch.inputs:
        h.update(f"|{inp.tensor}:{inp.words}".encode())
    return h.hexdigest()


def envelope_launch_digest(env: Envelope) -> str:
    """Returns deterministic digest of all launches attached to `env`."""
    if not env.launches:
        return "none"
    h = hashlib.blake2b(digest_size=16)
    for coords, ln in env.launches:
        h.update(f"{coords}={launch_digest(ln)};".encode())
    return h.hexdigest()


def target_digest(target: Target) -> str:
    """Returns deterministic digest over full `Machine`, `Compiler`, and `tolerance`."""
    raw = f"{target.machine!r}|{target.compiler!r}|{target.tolerance!r}"
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).hexdigest()


def launch_exceptions(env: Envelope) -> tuple[Envelope, ...]:
    """Returns singleton envelopes for reachable `Launch` rules missed by `env.corners()`."""
    return tuple(point_envelope(env, coords) for coords in uncovered_launch_witnesses(env))


@dataclass(frozen=True, slots=True)
class EvalCtx:
    """Shared context holding full-digest point and rectangle memos across `partition`."""

    source: sc.ScheduleIr
    visa: VisaIr
    target: Target
    tolerance: float = 0.01
    deadline: float = 0.0
    memo: dict[PointKey, float] = field(default_factory=dict)
    rect_memo: dict[RectKey, RectMemoEntry] = field(default_factory=dict)
    sched_digests: dict[int, tuple[sc.ScheduleIr, str]] = field(default_factory=dict)
    source_digest: str = ""
    tgt_digest: str = ""


def schedule_digest(sched: sc.ScheduleIr, ctx: EvalCtx) -> str:
    """Computes and interns a deterministic content digest of `sched` (never `id`-only)."""
    sid = id(sched)
    hit = ctx.sched_digests.get(sid)
    if hit is not None and hit[0] is sched:
        return hit[1]
    dig = hashlib.blake2b(sched.model_dump_json().encode("utf-8"), digest_size=16).hexdigest()
    ctx.sched_digests[sid] = (sched, dig)
    return dig


def rect_key(env: Envelope, ctx: EvalCtx) -> RectKey:
    """Builds full-digest subproblem key `(half-open rect, launches, source+visa, target)`."""
    src_dig = ctx.source_digest or schedule_digest(ctx.source, ctx)
    t_dig = ctx.tgt_digest or target_digest(ctx.target)
    rect = tuple((a.axis, a.span.start, a.span.stop) for a in env.axes)
    return (rect, envelope_launch_digest(env), f"{src_dig}:{ctx.visa.digest}", t_dig)


def point_envelope(env: Envelope, coords: tuple[tuple[str, int], ...]) -> Envelope:
    """Constructs a singleton `Envelope` pinned to exact full integer coordinates `coords`."""
    c_map = dict(coords)
    axes = tuple(
        AxisRange(a.axis, range(c_map[a.axis], c_map[a.axis] + 1))
        if a.axis in c_map
        else AxisRange(a.axis, range(a.span.start, a.span.start + 1))
        for a in env.axes
    )
    return Envelope(axes, env.launches)


def eval_schedule_point(sched: sc.ScheduleIr, ctx: EvalCtx, pt_env: Envelope) -> float:
    """Evaluates `sched` at exact singleton `pt_env`, keyed by full coordinates + launch digest."""
    shape = pt_env.corners()[0]
    s_dig = schedule_digest(sched, ctx)
    t_dig = ctx.tgt_digest or target_digest(ctx.target)
    key: PointKey = (s_dig, shape.axes, launch_digest(shape.launch), t_dig)
    if (hit := ctx.memo.get(key)) is not None:
        return hit
    bounds = envelope_bounds(pt_env)
    src_axes = {f.axis for f in collect_folds(ctx.source) if f.tile is not None}
    cur_axes = {f.axis for f in collect_folds(sched) if f.tile is not None}
    for ax in src_axes - cur_axes:
        low = ax.lower()
        cur_tiles = [
            sz
            for vt in sched.values.values()
            if not isinstance(vt, sc.Hbm | sc.Opaque)
            for sym, sz in vt.axis_sizes().items()
            if sym == ax or low in sym.lower()
        ]
        orig_tiles = [f.tile for f in collect_folds(ctx.source) if f.axis == ax and f.tile]
        if bounds.get(ax, 1) > (min(cur_tiles) if cur_tiles else max(orig_tiles, default=1)):
            ctx.memo[key] = math.inf
            return math.inf
    for vt in sched.values.values():
        if check_capacity(vt, "Eval", ctx.target.machine, bounds) is not None:
            ctx.memo[key] = math.inf
            return math.inf
    for f in iter_folds(sched.body):
        if (
            isinstance(f.start, sc.Start)
            and isinstance(f.end, sc.End)
            and f.end.off < 0
            and fold_trips(f, bounds, {}, sched) < 1
        ):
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


def eval_schedule_at(
    sched: sc.ScheduleIr, ctx: EvalCtx, env: Envelope, ax_idx: int, point: int
) -> float:
    """Evaluates worst cost of `sched` at `env.axes[ax_idx] == point` across all other corners."""
    sl = slice_envelope(env, ax_idx, point)
    worst = 0.0
    for sh in sl.corners():
        val = eval_schedule_point(sched, ctx, point_envelope(env, sh.axes))
        if not math.isfinite(val):
            return math.inf
        worst = max(worst, val)
    return worst


def interior_candidates(
    env: Envelope, tiles: tuple[int, ...], skip_axes: frozenset[str] = frozenset()
) -> tuple[Envelope, ...]:
    """Generates Launch-override, 1D breakpoint, and joint 2D interior singleton envelopes."""
    out: list[Envelope] = []
    seen: set[tuple[tuple[str, int], ...]] = set()
    corners = env.corners()

    def push_coords(coords: tuple[tuple[str, int], ...]) -> None:
        if coords not in seen:
            seen.add(coords)
            out.append(point_envelope(env, coords))

    for lex in launch_exceptions(env):
        push_coords(lex.corners()[0].axes)

    var_axes = [
        (i, e)
        for i, e in enumerate(env.axes)
        if len(e.span) >= 3 and e.axis not in skip_axes
    ]
    if not var_axes:
        return tuple(out)
    periods = tuple(sorted({*tiles, DEFAULT_PAGE_STEP}))
    per_axis: dict[str, tuple[int, ...]] = {}
    for _i, entry in var_axes:
        lo, hi = entry.span.start, entry.span.stop - 1
        pts = collect_breakpoints(lo, hi, periods, extra=((lo + hi) // 2,))
        inner = tuple(x for x in pts if lo < x < hi)
        if inner:
            per_axis[entry.axis] = inner

    # Joint 2D interior intersections first so non-monotone 2D overflows surface immediately.
    if len(var_axes) >= 2:
        base_axes = corners[0].axes
        joint_by_ax: dict[str, tuple[int, ...]] = {}
        for _i, entry in var_axes:
            lo, hi = entry.span.start, entry.span.stop - 1
            mid = (lo + hi) // 2
            cands = {
                x
                for x in (
                    mid,
                    mid + 1,
                    *(v for p in periods for v in (p, p + 1)),
                )
                if lo < x < hi
            }
            if cands:
                joint_by_ax[entry.axis] = tuple(sorted(cands))
        for idx_a in range(len(var_axes)):
            ax_a = var_axes[idx_a][1].axis
            pts_a = joint_by_ax.get(ax_a, ())
            if not pts_a:
                continue
            for idx_b in range(idx_a + 1, len(var_axes)):
                ax_b = var_axes[idx_b][1].axis
                pts_b = joint_by_ax.get(ax_b, ())
                if not pts_b:
                    continue
                for xa in pts_a:
                    for xb in pts_b:
                        coords = tuple(
                            (a, xa if a == ax_a else (xb if a == ax_b else v))
                            for a, v in base_axes
                        )
                        push_coords(coords)

    # 1D interior points paired with extremal corner values of other axes.
    for _i, entry in var_axes:
        ax = entry.axis
        for x in per_axis.get(ax, ()):
            for c_sh in (corners[0], corners[-1]):
                coords = tuple((a, x if a == ax else v) for a, v in c_sh.axes)
                push_coords(coords)
    return tuple(out)


def scan_interior_2d(
    sched: sc.ScheduleIr,
    env: Envelope,
    tiles: tuple[int, ...],
    ctx: EvalCtx,
    skip_axes: frozenset[str] = frozenset(),
) -> tuple[Envelope, float] | None:
    """Scans 1D and joint 2D interior points; returns worst counterexample `(pt_env, ratio)`."""
    machine = ctx.target.machine
    best_hit: tuple[Envelope, float] | None = None
    now_s = time.monotonic()
    scan_dl = (
        min(ctx.deadline - 0.15, now_s + min(2.0, max(0.05, (ctx.deadline - now_s) * 0.10)))
        if ctx.deadline > 0.0
        else 0.0
    )
    for pt_env in interior_candidates(env, tiles, skip_axes):
        if scan_dl > 0.0 and time.monotonic() >= scan_dl:
            break
        cost = eval_schedule_point(sched, ctx, pt_env)
        if not math.isfinite(cost):
            return (pt_env, math.inf)
        pt_shape = pt_env.corners()[0]
        fl = cost_floor(
            ctx.source, ctx.visa, pt_shape, machine, single_period=True
        ).duration.microseconds
        ratio = cost / fl if fl > 0.0 else 1.0
        if ratio > 1.0 + ctx.tolerance + 1e-6 and (best_hit is None or ratio > best_hit[1]):
            best_hit = (pt_env, ratio)
    return best_hit


def refine_leaf_proof(
    leaf: LeafProof,
    sched: sc.ScheduleIr,
    ctx: EvalCtx,
    solve_rect: Callable[[Envelope, float], RegionOutcome],
    compose_fn: Callable[
        [str, int, PartitionSolved, PartitionSolved], PartitionSolved | ModelInvalid | None
    ],
) -> PartitionOutcome:
    """Refines one `LeafProof` if a 1D or 2D interior counterexample breaks feasibility/regret."""
    env = leaf.envelope
    tiles = tuple(sorted({t for t in leaf.solution.sequence.tiles.values() if t > 1}))
    hit = scan_interior_2d(sched, env, tiles, ctx)
    if hit is None:
        return PartitionSolved(
            sched, leaf, leaf.dual_lower, leaf.primal_upper or 0.0, False
        )
    pt_env, ratio = hit
    is_overflow = not math.isfinite(ratio)
    pt_map = {a.axis: a.span.start for a in pt_env.axes}
    # Choose the variable axis where the counterexample lies strictly inside `(lo, hi)`.
    cand_axes = [
        (i, e)
        for i, e in enumerate(env.axes)
        if len(e.span) >= 3 and e.span.start < pt_map[e.axis] < e.span.stop - 1
    ]
    if not cand_axes:
        return PartitionSolved(
            sched, leaf, leaf.dual_lower, leaf.primal_upper or 0.0, False
        )
    if not is_overflow:
        mid_res = solve_rect(pt_env, 0.30)
        if isinstance(mid_res, ModelInvalid):
            return mid_res
        if not isinstance(mid_res, RegionSolved):
            return PartitionSolved(
                sched, leaf, leaf.dual_lower, leaf.primal_upper or 0.0, False
            )
        cur_mid = eval_schedule_point(sched, ctx, pt_env)
        new_mid = eval_schedule_point(mid_res.schedule, ctx, pt_env)
        leaf_u = leaf.primal_upper or 0.0
        pt_exceeds_leaf = mid_res.primal_upper > leaf_u + 1e-4
        if not pt_exceeds_leaf and new_mid * (1.0 + ctx.tolerance) >= cur_mid:
            return PartitionSolved(
                sched, leaf, leaf.dual_lower, leaf_u, False
            )
    ax_i, entry = cand_axes[0]
    lo, hi = entry.span.start, entry.span.stop - 1
    th = min(hi - 1, max(lo, pt_map[entry.axis] - 1))
    e_lo = slice_envelope(env, ax_i, range(lo, th + 1))
    e_hi = slice_envelope(env, ax_i, range(th + 1, hi + 1))
    r_lo = solve_rect(e_lo, 0.45)
    if isinstance(r_lo, ModelInvalid):
        return r_lo
    r_hi = solve_rect(e_hi, 0.45)
    if isinstance(r_hi, ModelInvalid):
        return r_hi
    if not isinstance(r_lo, RegionSolved) or not isinstance(r_hi, RegionSolved):
        if is_overflow:
            return Unknown(leaf.dual_lower)
        return PartitionSolved(
            sched, leaf, leaf.dual_lower, leaf.primal_upper or 0.0, False
        )
    lo_single = all(len(a.span) <= 1 for a in e_lo.axes)
    hi_single = all(len(a.span) <= 1 for a in e_hi.axes)
    lo_dl = r_lo.dual_lower if lo_single else 0.0
    hi_dl = r_hi.dual_lower if hi_single else 0.0
    p_lo = PartitionSolved(
        r_lo.schedule,
        LeafProof(
            e_lo, r_lo.derivation, r_lo.solution, r_lo.corner_targets,
            lo_dl, r_lo.primal_upper,
        ),
        lo_dl,
        r_lo.primal_upper,
        lo_single and r_lo.optimal,
        r_lo.pruned,
    )
    p_hi = PartitionSolved(
        r_hi.schedule,
        LeafProof(
            e_hi, r_hi.derivation, r_hi.solution, r_hi.corner_targets,
            hi_dl, r_hi.primal_upper,
        ),
        hi_dl,
        r_hi.primal_upper,
        hi_single and r_hi.optimal,
        r_hi.pruned,
    )
    built = compose_fn(entry.axis, th, p_lo, p_hi)
    if isinstance(built, ModelInvalid):
        return built
    if built is None:
        if is_overflow:
            return Unknown(leaf.dual_lower)
        return PartitionSolved(
            sched, leaf, leaf.dual_lower, leaf.primal_upper or 0.0, False
        )
    return built
