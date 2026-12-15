"""Multi-phase and untiled-barrier loop fission over `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ....ir.schedule import Each, Run, ScheduleIr, Step
from ....ir.schedule import layout as ly
from ....ir.visa import VisaIr
from ....ir.visa.liveness import DmScale
from ....ir.work import MemorySpace
from ....machine import Compiler, Machine
from .. import loops
from ..model import Envelope
from .rewrite import apply_fission
from .splits import BarrierSplit, FissionSplit, is_barrier, split_barrier, split_steps

__all__ = [
    "BarrierSplit",
    "FissionSplit",
    "apply_fission",
    "fission_plans",
    "find_cuts",
    "is_barrier",
    "split_barrier",
    "split_steps",
]

MAX_CUTS = 4


@dataclass(frozen=True, slots=True)
class CutContext:
    """Joined VISA IR, tensor layouts, envelope, tiled loop count, and narrow row floor."""

    joined: VisaIr
    layouts: Mapping[str, ly.Tensor]
    envelope: Envelope
    tiled_count: int
    narrow: int


def best_dm_cut(each: Each, ctx: CutContext) -> tuple[str | None, int, int]:
    """Returns `(best_cut, best_peak, fused_peak)` for one multi-trip tiled `Each`."""
    max_tile = max(
        loops.tile_candidates(each, ctx.envelope, ctx.tiled_count, ctx.narrow, ctx.layouts)
    )
    ext = {entry.axis: max(1, entry.span.stop - 1) for entry in ctx.envelope.axes}
    allocs = ctx.joined.group_allocs(MemorySpace.DM)
    origins = ctx.joined.origin_peak_dm.keys() | ctx.joined.origin_output_dm.keys()
    base, ax_keys = each.tile or 1, frozenset({each.axis.lower(), each.count.lower()})

    def measure_run(run: Run) -> tuple[bool, int, int]:
        al = allocs.get(run.named) or allocs.get(run.bind) or ()
        is_inv = not run.operands and each.axis not in {ax for ax, _ in run.axes}
        scale = loops.tile_scale(base, max_tile, is_inv, ctx.narrow)
        fb = max((a.live for a in al), default=0)
        tb = loops.scaled_dm(ctx.layouts.get(run.output), ext, scale, fb)
        key = run.named if run.named in origins else run.bind
        dm_b, sc = DmScale(ax_keys, scale, is_inv, tb).footprint(
            ctx.joined, key, al, MemorySpace.DM
        )
        return is_inv, dm_b, sc

    def sub_runs(step: Step) -> list[Run]:
        if isinstance(step, Run):
            return [step]
        return [r for c in step.body for r in sub_runs(c)] if isinstance(step, Each) else []

    inv_dm, body_dm = dict[int, int](), dict[int, int]()
    for i, step in enumerate(each.body):
        if isinstance(step, Run):
            is_inv, dm_b, sc = measure_run(step)
            (inv_dm if is_inv else body_dm)[i] = dm_b if is_inv else dm_b + sc
        elif isinstance(step, Each):
            runs = sub_runs(step)
            body_dm[i] = max((d + s for r in runs for _, d, s in (measure_run(r),)), default=0)
    fused_peak = sum(inv_dm.values()) + max(body_dm.values(), default=0)
    best_cut, best_peak = None, fused_peak
    for step in each.body:
        if (
            not isinstance(step, Run)
            or (split := split_steps(each, step.output, ctx.layouts)) is None
        ):
            continue
        p1_inv = sum(inv_dm.get(i, 0) for i in split.phase1)
        p2_inv = sum(inv_dm.get(i, 0) for i in split.phase2)
        if not (p1_inv and p2_inv):
            continue
        p1_pk = p1_inv + max((body_dm.get(i, 0) for i in split.phase1), default=0)
        p2_pk = p2_inv + max((body_dm.get(i, 0) for i in split.phase2), default=0)
        if (peak := max(p1_pk, p2_pk)) < best_peak:
            best_peak, best_cut = peak, step.output
    return best_cut, best_peak, fused_peak


def find_cuts(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    machine: Machine,
    compiler: Compiler | None = None,
) -> tuple[str, ...]:
    """Finds barrier and/or multi-cut DM fission cuts bringing every tiled phase within budget."""
    dm_limit = (compiler or Compiler()).dm_limit(machine)
    narrow = machine.chip.cluster.pe.tu.te.narrow_rows
    c_bounds = {k: max(1, b) for ax, nm, b in schedule.counts if b is not None for k in (ax, nm)}
    cur = schedule
    chosen: list[str] = []

    for _ in range(MAX_CUTS):
        layouts = {t.name: t for t in cur.tensors}
        sites, _, tiled = loops.collect_sites(cur.body, cur.counts, layouts)
        multi = [
            e
            for e in tiled
            if e.tile
            and e.tile > 0
            and loops.max_extent(e, envelope, len(tiled), c_bounds) > e.tile
        ]
        if not multi:
            break
        barrier_cut = next(
            (
                step.output
                for each in multi
                for step in each.body
                if isinstance(step, Run)
                and is_barrier(step, each, layouts)
                and split_barrier(each, step.output, layouts) is not None
            ),
            None,
        )
        if barrier_cut is not None and (nxt := apply_fission(cur, (barrier_cut,))) is not None:
            chosen.append(barrier_cut)
            cur = nxt
            continue
        joined = visa.join([site.run for site in sites])
        ctx = CutContext(joined, layouts, envelope, len(tiled), narrow)
        picked: tuple[int, str] | None = None
        for each in multi:
            cut, peak, fused = best_dm_cut(each, ctx)
            if (
                fused > dm_limit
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
    """Enumerates 2-phase, multi-phase, and 3-phase untiled-barrier fission candidates."""
    plans: list[tuple[ScheduleIr, tuple[str, ...]]] = []
    seen: set[tuple[str, ...]] = set()
    narrow = machine.chip.cluster.pe.tu.te.narrow_rows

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
        ctx = CutContext(joined, layouts, envelope, len(tiled), narrow)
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
