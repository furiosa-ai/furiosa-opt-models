"""Conserved-work fluid contention simulator over RNGD engines, CP cursor, and four fabrics."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import ir as sc
from ..ir.visa.ir import VisaIr
from ..ir.work import Engine, HbmDirection
from ..machine import Compiler, Duration, Interval, Machine, MemoryContention
from ..result import Err, Ok, Result
from .duration import duration
from .events import EventGraph, Shape, expand
from .fabric_profile import Fabric, FabricRates, ItemProfile
from .timeline import Convergence, S, Timeline, TimelineSpan, branch_levels

__all__ = ["CycleError", "Fabric", "estimate_fluid", "simulate_fluid"]


@dataclass(frozen=True, slots=True)
class CycleError:
    """Explicit failure returned when an `EventGraph` contains a directed dependency cycle."""

    nodes: tuple[int, ...]
    reason: str


def simulate_fluid(
    graph: EventGraph,
    machine: Machine,
    extra_sync: Interval,
    compiler: Compiler | None = None,
) -> Result[tuple[tuple[TimelineSpan, ...], Interval, Convergence], CycleError]:
    """Runs conserved-work fluid simulation across engines, CP cursor, and four fabrics."""
    events, count = graph.events, len(graph.events)
    if count == 0:
        return Ok(((), Interval.ZERO, Convergence.CONVERGED))

    succs: list[list[int]] = [[] for _ in range(count)]
    indeg = [0] * count
    for src, dst in dict.fromkeys(graph.edges):
        succs[src].append(dst)
        indeg[dst] += 1
    deg, stack, visited = list(indeg), [i for i in range(count) if indeg[i] == 0], 0
    while stack:
        visited += 1
        for dst in succs[stack.pop()]:
            deg[dst] -= 1
            if deg[dst] == 0:
                stack.append(dst)
    if visited < count:
        stuck = tuple(i for i in range(count) if deg[i] > 0)
        return Err(CycleError(stuck, f"cyclic dependency across {len(stuck)} events"))

    solos = [duration(ev.item, MemoryContention.UNCONTENDED, machine, compiler) for ev in events]
    profs = [ItemProfile.of(ev.item, machine) for ev in events]

    def run_bound(*, upper: bool) -> tuple[list[float], list[float], float]:
        caps = FabricRates.of(machine, upper=upper)
        sync_us = caps.pick(extra_sync)
        launch_t, hold_t, body_t = [0.0] * count, [0.0] * count, [0.0] * count
        hbm_r, dm_r = [0.0] * count, [0.0] * count
        for i, pf in enumerate(profs):
            solo = caps.pick(solos[i])
            ln = min(solo, caps.pick(pf.launch))
            launch_t[i] = ln
            hold_t[i] = min(solo, max(ln, caps.pick(pf.hold)))
            body_t[i] = max(0.0, solo - ln)
            if (body := body_t[i]) > 0.0:
                hbm_r[i] = pf.hbm_bytes / (body * 1e-6) if pf.hbm_bytes > 0.0 else 0.0
                if pf.dpe_slices > 0:
                    dm_r[i] = pf.dpe_slices * caps.slice_dm_rate
                elif pf.dm_bytes > 0.0:
                    dm_r[i] = pf.dm_bytes / (body * 1e-6)

        rem_p = list(indeg)
        ready_m: dict[int, list[int]] = {}
        for i in range(count):
            if rem_p[i] == 0:
                heapq.heappush(ready_m.setdefault(profs[i].locks, []), i)
        launching: list[tuple[float, int]] = []
        finishing: list[tuple[float, int]] = []
        active: dict[int, float] = {}
        cp_done, starts, ends = [0.0] * count, [0.0] * count, [0.0] * count
        t, cp_end, busy, done, total = 0.0, 0.0, 0, 0, 0.0

        def complete(idx: int, now: float) -> None:
            nonlocal busy, done, total
            busy &= ~profs[idx].locks
            ends[idx] = now
            if now > total:
                total = now
            done += 1
            for dst in succs[idx]:
                rem_p[dst] -= 1
                if rem_p[dst] == 0:
                    heapq.heappush(ready_m.setdefault(profs[dst].locks, []), dst)

        def next_mask() -> int | None:
            best_i, best_m = count, None
            for mask, heap in ready_m.items():
                if heap and (busy & mask) == 0 and heap[0] < best_i:
                    best_i, best_m = heap[0], mask
            return best_m

        while done < count:
            progress = True
            while progress:
                progress, eps = False, max(1e-15, 1e-12 * max(1.0, t))
                while finishing and finishing[0][0] <= t + eps:
                    complete(heapq.heappop(finishing)[1], t)
                    progress = True
                while launching and launching[0][0] <= t + eps:
                    li = heapq.heappop(launching)[1]
                    active[li] = body_t[li]
                    progress = True
                while t >= cp_end - eps and (mask := next_mask()) is not None:
                    idx = heapq.heappop(ready_m[mask])
                    starts[idx] = t
                    busy |= profs[idx].locks
                    cp_end = t + hold_t[idx]
                    cp_done[idx] = cp_end
                    if body_t[idx] > 0.0:
                        if launch_t[idx] > 0.0:
                            heapq.heappush(launching, (t + launch_t[idx], idx))
                        else:
                            active[idx] = body_t[idx]
                    elif (t_fin := cp_end + sync_us) <= t + eps:
                        complete(idx, t)
                    else:
                        heapq.heappush(finishing, (t_fin, idx))
                    progress = True

            if done == count:
                break

            hbm_d = [(i, hbm_r[i]) for i in active if hbm_r[i] > 0.0]
            has_r = any(profs[i].is_read for i, _ in hbm_d)
            has_w = any(profs[i].is_write for i, _ in hbm_d)
            h_sc = caps.water_fill(hbm_d, caps.hbm_rw if (has_r and has_w) else caps.hbm_seq)
            dm_d = [(i, dm_r[i]) for i in active if dm_r[i] > 0.0]
            d_sc = caps.water_fill(dm_d, caps.dm_port)
            rates = {i: min(h_sc.get(i, 1.0), d_sc.get(i, 1.0)) for i in active}

            # Compute delta directly to avoid catastrophic cancellation at large clocks.
            dt, eps = math.inf, max(1e-15, 1e-12 * max(1.0, t))
            if cp_end > t + eps and next_mask() is not None:
                dt = min(dt, cp_end - t)
            if launching:
                dt = min(dt, max(0.0, launching[0][0] - t))
            if finishing:
                dt = min(dt, max(0.0, finishing[0][0] - t))
            for i, rem in active.items():
                dt = min(dt, rem / rates[i])
            t += dt
            eps_n = max(1e-15, 1e-12 * max(1.0, t))
            for i in list(active):
                rem_a = active[i] - rates[i] * dt
                if rem_a <= max(1e-15, 1e-12 * body_t[i]):
                    del active[i]
                    if (t_fin := max(t, cp_done[i]) + sync_us) <= t + eps_n:
                        complete(i, t)
                    else:
                        heapq.heappush(finishing, (t_fin, i))
                else:
                    active[i] = rem_a
        return starts, ends, total

    s_lo, e_lo, tot_lo = run_bound(upper=False)
    s_hi, e_hi, tot_hi = run_bound(upper=True)
    spans = tuple(
        TimelineSpan(
            events[i].op_id,
            events[i].item.engine,
            Interval(Duration(min(s_lo[i], s_hi[i])), Duration(max(s_lo[i], s_hi[i]))),
            Interval(Duration(min(e_lo[i], e_hi[i])), Duration(max(e_lo[i], e_hi[i]))),
            events[i].coord,
        )
        for i in range(count)
    )
    total_iv = Interval(Duration(min(tot_lo, tot_hi)), Duration(max(tot_lo, tot_hi)))
    return Ok((spans, total_iv, Convergence.CONVERGED))


def estimate_fluid(
    ir: S,
    shape: Shape,
    machine: Machine,
    *,
    visa: VisaIr | None = None,
    compiler: Compiler | None = None,
) -> Result[Timeline[S], CycleError]:
    """Evaluates `ScheduleIr`, `VisaIr`, or `RlIr` under conserved-work fluid contention."""
    comp, ideal = compiler or Compiler(), Compiler.ideal()
    match ir:
        case sc.ScheduleIr():
            leaf = visa if visa is not None else VisaIr(ir.family, ir.chips, {})
            graph = expand(ir, leaf, shape, machine=machine)
        case VisaIr():
            graph = EventGraph.from_visa(ir)
        case RlIr():
            graph = EventGraph.from_rl(ir)
    ideal_r = simulate_fluid(graph, machine, Interval.ZERO, ideal)
    if isinstance(ideal_r, Err):
        return ideal_r
    i_spans, i_tot, i_conv = ideal_r.value
    sync_iv, dm_live = comp.extra_sync.interval, graph.memory.dm
    extra_dm = max(0, dm_live - comp.dm_limit(machine)) - max(0, dm_live - machine.chip.dm)
    spill = (
        duration(
            work.Hbm("compiler_spill", 2 * extra_dm, 256, HbmDirection.WRITE, Engine.TDMA),
            MemoryContention.UNCONTENDED,
            machine,
            comp,
        )
        if extra_dm > 0
        else Interval.ZERO
    )
    disp = (
        comp.branch_dispatch * branch_levels(ir, shape)
        if isinstance(ir, sc.ScheduleIr)
        else Interval.ZERO
    )
    scales = (
        comp.sub_trf_scale,
        comp.sub_switch_scale,
        comp.sub_ve_scale,
        comp.main_transposed_bcast_scale,
    )
    has_debt = scales != (1.0, 1.0, 1.0, 1.0)
    if (
        sync_iv == Interval.ZERO
        and spill == Interval.ZERO
        and disp == Interval.ZERO
        and not has_debt
    ):
        return Ok(Timeline(spans=i_spans, total=i_tot, convergence=i_conv))
    c_r = (
        simulate_fluid(graph, machine, sync_iv, comp)
        if (sync_iv != Interval.ZERO or has_debt)
        else ideal_r
    )
    if isinstance(c_r, Err):
        return c_r
    c_spans, c_tot, c_conv = c_r.value
    total = c_tot + spill + disp
    gap = max(0.0, total.midpoint.microseconds - i_tot.midpoint.microseconds)
    return Ok(Timeline(c_spans, total, Duration(gap), c_conv))
