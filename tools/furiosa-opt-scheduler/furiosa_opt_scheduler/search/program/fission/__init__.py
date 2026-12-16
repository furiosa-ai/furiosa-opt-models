"""Multi-phase, multi-tensor residual, and untiled-barrier loop fission over `ScheduleIr`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from ....ir.schedule import Each, Index, Run, ScheduleIr, Step
from ....ir.schedule import layout as ly
from ....ir.visa import VisaIr
from ....ir.visa.liveness import DmScale
from ....ir.work import MemorySpace
from ....machine import Compiler, Machine
from .. import loops, tiling
from ..model import Envelope
from .rewrite import apply_fission
from .splits import BarrierSplit, FissionSplit, is_barrier, split_barrier, split_steps

__all__ = [
    "BarrierSplit", "FissionSplit", "apply_fission", "fission_plans",
    "find_cuts", "is_barrier", "split_barrier", "split_steps",
]  # fmt: skip

MAX_CUTS = 4


@dataclass(frozen=True, slots=True)
class CutContext:
    """Joined VISA IR, tensor layouts, envelope, tiled loop count, and DM limits."""

    joined: VisaIr
    layouts: Mapping[str, ly.Tensor]
    envelope: Envelope
    tiled_count: int
    narrow: int
    dm_limit: int
    slice_limit: int
    slices: int


def best_dm_cut(each: Each, ctx: CutContext) -> tuple[str | None, float, float]:
    """Returns `(best_cut, best_pressure, fused_pressure)` across chip and per-slice DM."""
    max_tile = max(
        loops.tile_candidates(each, ctx.envelope, ctx.tiled_count, ctx.narrow, ctx.layouts)
    )
    ext = {entry.axis: max(1, entry.span.stop - 1) for entry in ctx.envelope.axes}
    allocs = ctx.joined.group_allocs(MemorySpace.DM)
    origins = ctx.joined.origin_peak_dm.keys() | ctx.joined.origin_output_dm.keys()
    base, ax_keys = each.tile or 1, frozenset({each.axis.lower(), each.count.lower()})
    body_defs = {
        nm
        for st in each.body
        for nm in (
            (st.bind, *st.all_outputs())
            if isinstance(st, Run)
            else ((st.bind,) if isinstance(st, Each) and st.bind else ())
        )
    }

    def measure_run(run: Run) -> tuple[bool, int, int, int, int]:
        al = allocs.get(run.named) or allocs.get(run.bind) or ()
        ext_only = all(o.name not in body_defs and o.name != each.carry for o in run.operands)
        in_pos = any(isinstance(p, Index) and p.var == each.var for p in run.position)
        is_inv = ext_only and each.axis not in {ax for ax, _ in run.axes} and not in_pos
        scale = loops.tile_scale(base, max_tile, is_inv, ctx.narrow)
        fb = max((a.live for a in al), default=0)
        sl_fb = max((a.slice_allocated for a in al), default=0)
        layout = ctx.layouts.get(run.output)
        tb = loops.scaled_dm(layout, ext, scale, fb)
        sl_tb = tiling.scaled_slice_dm(layout, ext, scale, sl_fb)
        key = run.named if run.named in origins else run.bind
        dm_b, sc = DmScale(ax_keys, scale, is_inv, tb).footprint(
            ctx.joined, key, al, MemorySpace.DM
        )
        sl_b, sl_sc = DmScale(ax_keys, scale, is_inv, sl_tb).footprint(
            ctx.joined, key, al, MemorySpace.DM, per_slice=True
        )
        n_sl = max(1, ctx.slices)
        if dm_b > 0:
            sl_b = max(sl_b, math.ceil(dm_b / n_sl))
        if sc > 0:
            sl_sc = max(sl_sc, math.ceil(sc / n_sl))
        return is_inv, dm_b, sc, sl_b, sl_sc

    def sub_runs(step: Step) -> list[Run]:
        if isinstance(step, Run):
            return [step]
        return [r for c in step.body for r in sub_runs(c)] if isinstance(step, Each) else []

    inv_dm, body_dm = dict[int, int](), dict[int, int]()
    inv_sl, body_sl = dict[int, int](), dict[int, int]()
    for i, step in enumerate(each.body):
        if isinstance(step, Run):
            is_inv, dm_b, sc, sl_b, sl_sc = measure_run(step)
            (inv_dm if is_inv else body_dm)[i] = dm_b if is_inv else dm_b + sc
            (inv_sl if is_inv else body_sl)[i] = sl_b if is_inv else sl_b + sl_sc
        elif isinstance(step, Each):
            runs = sub_runs(step)
            ms = [measure_run(r) for r in runs]
            body_dm[i] = max((d + s for _, d, s, _, _ in ms), default=0)
            body_sl[i] = max((sd + ss for _, _, _, sd, ss in ms), default=0)

    def pressure(chip_b: int, slice_b: int) -> float:
        return max(chip_b / max(1, ctx.dm_limit), slice_b / max(1, ctx.slice_limit))

    fused_p = pressure(
        sum(inv_dm.values()) + max(body_dm.values(), default=0),
        sum(inv_sl.values()) + max(body_sl.values(), default=0),
    )
    best_cut, best_p = None, fused_p
    best_rank: tuple[bool, int, float, int] | None = None
    for step in each.body:
        if (
            not isinstance(step, Run)
            or (split := split_steps(each, step.output, ctx.layouts)) is None
        ):
            continue
        p1_inv = sum(inv_dm.get(i, 0) for i in split.phase1)
        p2_inv = sum(inv_dm.get(i, 0) for i in split.phase2)
        p1_si = sum(inv_sl.get(i, 0) for i in split.phase1)
        p2_si = sum(inv_sl.get(i, 0) for i in split.phase2)
        if not ((p1_inv and p2_inv) or (p1_si and p2_si)):
            continue
        p1_dm = p1_inv + max((body_dm.get(i, 0) for i in split.phase1), default=0)
        p2_dm = p2_inv + max((body_dm.get(i, 0) for i in split.phase2), default=0)
        p1_sl = p1_si + max((body_sl.get(i, 0) for i in split.phase1), default=0)
        p2_sl = p2_si + max((body_sl.get(i, 0) for i in split.phase2), default=0)
        peak_p = pressure(max(p1_dm, p2_dm), max(p1_sl, p2_sl))
        if peak_p >= fused_p:
            continue
        n_sp = len(split.spills)
        rank = (peak_p > 1.0, n_sp if peak_p <= 1.0 else 0, peak_p, n_sp)
        if best_rank is None or rank < best_rank:
            best_rank, best_p, best_cut = rank, peak_p, step.output
    return best_cut, best_p, fused_p


def find_cuts(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    machine: Machine,
    compiler: Compiler | None = None,
) -> tuple[str, ...]:
    """Finds barrier and/or multi-cut DM fission cuts bringing every tiled phase within budget."""
    comp = compiler or Compiler()
    dm_limit, slice_limit = comp.dm_limit(machine), comp.slice_dm_limit(machine)
    narrow, slices = machine.chip.cluster.pe.tu.te.narrow_rows, machine.chip.slices
    c_bounds = {k: max(1, b) for ax, nm, b in schedule.counts if b is not None for k in (ax, nm)}
    cur = schedule
    chosen: list[str] = []

    for _ in range(MAX_CUTS):
        layouts = {t.name: t for t in cur.tensors}
        sites, _, tiled = loops.collect_sites(cur.body, cur.counts, layouts)
        n_t = len(tiled)
        multi = [
            e for e in tiled
            if e.tile and e.tile > 0 and loops.max_extent(e, envelope, n_t, c_bounds) > e.tile
        ]  # fmt: skip
        if not multi:
            break
        barrier_cut = next(
            (
                step.output for each in multi for step in each.body
                if isinstance(step, Run) and is_barrier(step, each, layouts)
                and split_barrier(each, step.output, layouts) is not None
            ),
            None,
        )  # fmt: skip
        if barrier_cut is not None and (nxt := apply_fission(cur, (barrier_cut,))) is not None:
            chosen.append(barrier_cut)
            cur = nxt
            continue
        joined = visa.join([site.run for site in sites])
        ctx = CutContext(
            joined, layouts, envelope, len(tiled), narrow, dm_limit, slice_limit, slices
        )
        picked: tuple[float, str] | None = None
        for each in multi:
            cut, peak, fused = best_dm_cut(each, ctx)
            if (
                fused > 1.0
                and cut is not None
                and peak < fused
                and (picked is None or fused > picked[0])
            ):
                picked = (fused, cut)
        if picked is None:
            break
        nxt = apply_fission(cur, (picked[1],))
        if nxt is None:
            break
        chosen.append(picked[1])
        cur = nxt
    return tuple(chosen)


def fission_plans(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    machine: Machine,
    compiler: Compiler | None = None,
) -> tuple[tuple[ScheduleIr, tuple[str, ...]], ...]:
    """Enumerates 2-phase, multi-phase, residual, and 3-phase untiled-barrier fission plans."""
    plans: list[tuple[ScheduleIr, tuple[str, ...]]] = []
    seen: set[tuple[str, ...]] = set()
    comp = compiler or Compiler()
    dm_limit, slice_limit = comp.dm_limit(machine), comp.slice_dm_limit(machine)
    narrow, slices = machine.chip.cluster.pe.tu.te.narrow_rows, machine.chip.slices

    def record(cuts: tuple[str, ...]) -> ScheduleIr | None:
        if not cuts or cuts in seen:
            return None
        if (cand := apply_fission(schedule, cuts)) is None:
            return None
        seen.add(cuts)
        plans.append((cand, cuts))
        return cand

    cuts = find_cuts(schedule, visa, envelope, machine, compiler)
    for k in range(1, len(cuts) + 1):
        record(cuts[:k])

    if len(cuts) == 1 and plans:
        mid_sched = plans[-1][0]
        layouts = {t.name: t for t in mid_sched.tensors}
        sites, _, tiled = loops.collect_sites(mid_sched.body, mid_sched.counts, layouts)
        joined = visa.join([site.run for site in sites])
        ctx = CutContext(
            joined, layouts, envelope, len(tiled), narrow, dm_limit, slice_limit, slices
        )
        c_bounds = {
            k: max(1, b) for ax, nm, b in mid_sched.counts if b is not None for k in (ax, nm)
        }
        for each in tiled:
            if (
                each.tile
                and each.tile > 0
                and loops.max_extent(each, envelope, len(tiled), c_bounds) > each.tile
            ):
                extra, peak, fused = best_dm_cut(each, ctx)
                if extra is not None and peak < fused:
                    record((*cuts, extra))
                    break
    return tuple(plans)
