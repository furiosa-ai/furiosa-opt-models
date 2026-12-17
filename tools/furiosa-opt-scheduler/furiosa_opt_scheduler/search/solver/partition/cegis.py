"""1-2 round interior CEGIS counterexample discovery and regime re-partitioning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ....cost import Shape, floor
from ....ir.schedule import CrossoverReason, ScheduleIr
from ....ir.visa import VisaIr
from ....machine import Duration
from ....optimization import breakpoint_cover, collect_breakpoints, covers_within
from ....result import Ok
from ... import program as pg
from ...program.spacetime import fuse as fuse_mod
from ..adapt import ModelInvalid
from . import sweep as sw
from .validate import (
    Regime,
    RegionQuery,
    SolveBestOutcome,
    SolvedRegion,
    exact_candidate_cost,
)

__all__ = ["InteriorHit", "MAX_CEGIS_PROBES", "MAX_CEGIS_ROUNDS", "refine_interior"]

MAX_CEGIS_ROUNDS = 2
MAX_CEGIS_PROBES = 6


@dataclass(frozen=True, slots=True)
class InteriorHit:
    """Worst-headroom interior point selected for CEGIS verification."""

    reg_idx: int
    axis_idx: int
    point: int
    headroom: float
    cost: float = 0.0


def refine_interior(
    base: ScheduleIr,
    visa: VisaIr,
    regimes: tuple[Regime, ...],
    query: RegionQuery,
    solve_fn: Callable[[RegionQuery], SolveBestOutcome],
) -> tuple[Regime, ...] | ModelInvalid:
    """Runs up to `MAX_CEGIS_ROUNDS` of interior counterexample discovery and re-partitioning."""

    def regime_base(reg: Regime) -> ScheduleIr:
        pruned = pg.loops.prune_branches(base, reg.envelope)
        spec = fuse_mod.ReplaySpec(
            reg.splits, reg.interchange, reg.fission, reg.fusions, reg.subtiles
        )
        res = fuse_mod.replay_topology(pruned, spec, query.target.machine, reg.envelope)
        return res.value[0] if isinstance(res, Ok) else pruned

    narrow = query.target.machine.chip.cluster.pe.tu.te.narrow_rows

    def interior_scan_points(lo: int, hi: int, tiles: tuple[int, ...]) -> tuple[int, ...]:
        tile_cuts = tuple(x for t in tiles for x in (t, t + 1) if lo < x < hi)
        extra = (
            *tile_cuts,
            *((narrow, narrow + 1) if lo <= narrow < hi and any(t > narrow for t in tiles) else ()),
            (lo + hi) // 2,
        )
        raw = collect_breakpoints(lo, hi, tiles, extra=extra)
        mids = tuple((a + b) // 2 for a, b in zip(raw, raw[1:], strict=False))
        pts = tuple(sorted({x for x in (*raw, *mids) if lo < x < hi}))
        if len(pts) <= 24:
            return pts
        step = max(1, len(pts) // 24)
        must = {pts[0], pts[-1], (lo + hi) // 2, *tile_cuts}
        return tuple(sorted(must | set(pts[::step])))

    ax_cnts: dict[str, set[str]] = {}
    for a, n, _ in base.counts:
        ax_cnts.setdefault(a, set()).add(n)

    def worst_interior(
        active: tuple[Regime, ...], tested: set[tuple[int, int, int]]
    ) -> InteriorHit | None:
        best: InteriorHit | None = None
        best_key: tuple[int, float, float] | None = None
        for r_idx, reg in enumerate(active):
            var_axes = [
                (i, e) for i, e in enumerate(reg.envelope.axes)
                if len(e.span) >= 3 and len(ax_cnts.get(e.axis, ())) <= 1
            ]  # fmt: skip
            if not var_axes:
                continue
            candidate = regime_base(reg)
            opts = pg.BuildOptions(base, reg.corner_targets)
            prog = pg.build(candidate, visa, reg.envelope, query.target, opts)
            sig = sw.choice_sig(prog, reg.assignment)
            tiles = sw.collect_tiles(prog, prog)
            for ax_idx, entry in var_axes:
                lo, hi = entry.span.start, entry.span.stop - 1
                ctx = sw.SweepContext(
                    base, visa, reg.envelope, query.target, ax_idx,
                    floor_schedule=query.floor_schedule,
                )  # fmt: skip
                tile_set = {t for t in tiles if lo < t < hi} | (
                    {narrow} if lo < narrow < hi and any(t > narrow for t in tiles) else set[int]()
                )
                for x in interior_scan_points(lo, hi, tiles):
                    if (r_idx, ax_idx, x) in tested:
                        continue
                    pt_env = sw.slice_envelope(reg.envelope, ax_idx, x)
                    shape = Shape(tuple((e.axis, e.span.start) for e in pt_env.axes))
                    fl = floor(base, visa, pg.loops.period_shape(base, shape), query.target.machine)
                    floor_cost = fl.duration.microseconds
                    cand_cost = sw.eval_point(ctx, candidate, sig, x, check_dm=True)
                    ratio = cand_cost / floor_cost if floor_cost > 0.0 else 1.0
                    is_t = int(x in tile_set and ratio > 1.0 + query.tolerance + 1e-6)
                    key = (is_t, round(ratio, 6), cand_cost)
                    if best_key is None or key > best_key:
                        best_key = key
                        best = InteriorHit(r_idx, ax_idx, x, ratio, cand_cost)
        return best

    def split_interior(
        ctx: sw.SweepContext,
        reg: Regime,
        current: tuple[ScheduleIr, tuple[sw.ChoicePoint, ...]],
        midpoint: tuple[int, SolvedRegion],
    ) -> tuple[Regime, ...] | ModelInvalid | None:
        entry = ctx.envelope.axes[ctx.axis_idx]
        lo, hi = entry.span.start, entry.span.stop - 1
        x_mid, mid_solved = midpoint
        current_schedule, current_sig = current
        mid_sig = sw.choice_sig(mid_solved.program, mid_solved.solution.assignment)
        reg_opts = pg.BuildOptions(base, reg.corner_targets)
        reg_prog = pg.build(current_schedule, visa, reg.envelope, query.target, reg_opts)
        tiles = sw.collect_tiles(reg_prog, mid_solved.program)
        tol = ctx.tolerance
        cov_l = breakpoint_cover(
            (lo, x_mid),
            lambda x: sw.eval_point(ctx, current_schedule, current_sig, x, check_dm=True),
            lambda x: sw.eval_point(ctx, mid_solved.schedule, mid_sig, x, check_dm=True),
            breakpoints=collect_breakpoints(lo, x_mid, tiles),
            tolerance=tol,
        )
        cov_r = breakpoint_cover(
            (x_mid, hi),
            lambda x: sw.eval_point(ctx, mid_solved.schedule, mid_sig, x, check_dm=True),
            lambda x: sw.eval_point(ctx, current_schedule, current_sig, x, check_dm=True),
            breakpoints=collect_breakpoints(x_mid, hi, tiles),
            tolerance=tol,
        )
        cuts: list[int] = []
        if not covers_within(cov_l.upper_costs, cov_l.best_costs, tol):
            cuts.append(min(x_mid - 1, max(lo, cov_l.threshold)))
        if not covers_within(cov_r.lower_costs, cov_r.best_costs, tol):
            cuts.append(max(x_mid, min(hi - 1, cov_r.threshold)))
        if not cuts or query.expired(0.4):
            return None
        spans = tuple(zip((lo, *(c + 1 for c in cuts)), (*cuts, hi), strict=True))
        built: list[Regime] = []
        for idx, (a, b) in enumerate(spans):
            sub_env = sw.slice_envelope(ctx.envelope, ctx.axis_idx, range(a, b + 1))
            share = 1.0 / max(1, len(spans) - idx)
            res = solve_fn(query.slice_query(sub_env, share))
            if isinstance(res, ModelInvalid):
                return res
            if not isinstance(res, SolvedRegion):
                return None
            reason = CrossoverReason(low_label=f"{entry.axis}<={b}", high_label=f"{entry.axis}>{b}")
            mark = (entry.axis, b, reason) if idx < len(cuts) else None
            bnds = (
                (*reg.boundaries, mark)
                if idx == 0 and mark is not None
                else (reg.boundaries if idx == 0 else ((mark,) if mark is not None else ()))
            )
            bnd = mark[2] if mark is not None else reg.boundary
            built.append(Regime.from_solved(res, sub_env, bnd, bnds))
        return tuple(built)

    active, splits = regimes, 0
    tested: set[tuple[int, int, int]] = set()
    tol = query.tolerance
    for _ in range(MAX_CEGIS_PROBES):
        if splits >= MAX_CEGIS_ROUNDS or query.expired(0.5):
            return active
        hit = worst_interior(active, tested)
        if hit is None or hit.headroom <= 1.0 + tol + 1e-6:
            return active
        reg = active[hit.reg_idx]
        candidate = regime_base(reg)
        opts = pg.BuildOptions(base, reg.corner_targets)
        reg_prog = pg.build(candidate, visa, reg.envelope, query.target, opts)
        current_sig = sw.choice_sig(reg_prog, reg.assignment)
        ctx = sw.SweepContext(
            base, visa, reg.envelope, query.target, hit.axis_idx, tol, query.floor_schedule
        )
        mid_env = sw.slice_envelope(reg.envelope, hit.axis_idx, hit.point)
        mid_res = solve_fn(query.slice_query(mid_env, 0.35))
        if isinstance(mid_res, ModelInvalid):
            return mid_res
        if not isinstance(mid_res, SolvedRegion):
            return active
        pin_b = Duration(min(250_000.0, max(50_000.0, query.remaining().microseconds * 0.2)))
        current_cost = exact_candidate_cost(ctx, candidate, current_sig, hit.point, pin_b)
        midpoint_cost = mid_res.solution.assignment.shapes[0].period.microseconds
        if current_cost <= midpoint_cost * (1.0 + tol + 1e-6):
            tested.add((hit.reg_idx, hit.axis_idx, hit.point))
            continue
        replaced = split_interior(ctx, reg, (candidate, current_sig), (hit.point, mid_res))
        if isinstance(replaced, ModelInvalid):
            return replaced
        if replaced is None:
            tested.add((hit.reg_idx, hit.axis_idx, hit.point))
            continue
        active = (*active[: hit.reg_idx], *replaced, *active[hit.reg_idx + 1 :])
        splits += 1
        tested.clear()
    return active
