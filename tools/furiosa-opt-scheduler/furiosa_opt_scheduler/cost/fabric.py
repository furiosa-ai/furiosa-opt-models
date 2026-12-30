"""Conserved-work fluid simulation over engines, issue and shared memory."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass

from ..ir import OpId
from ..ir.work import Dpe, Engine, Hbm, MemorySpace, Sram
from ..machine import Duration, Interval, Machine, MemoryContention
from ..result import Err, Ok, Result
from .duration import duration
from .events import Coord, EventGraph
from .fabric_profile import Fabric, FabricRates, ItemProfile

__all__ = ["CycleError", "Fabric", "TimelineSpan", "simulate_fluid"]


@dataclass(frozen=True, slots=True)
class TimelineSpan:
    """One scheduled or lowered hardware operation on an engine queue, keyed by `OpId`."""

    op_id: OpId | None
    engine: Engine
    start: Interval
    end: Interval
    coord: Coord = ()


@dataclass(frozen=True, slots=True)
class CycleError:
    """Explicit failure returned when an `EventGraph` contains a directed dependency cycle."""

    nodes: tuple[int, ...]
    reason: str


def simulate_fluid(
    graph: EventGraph,
    machine: Machine,
    priorities: tuple[int, ...] = (),
    *,
    observe: Callable[[list[float], list[float], float], None] | None = None,
) -> Result[tuple[tuple[TimelineSpan, ...], Interval], CycleError]:
    events, count = graph.events, len(graph.events)
    if count == 0:
        return Ok(((), Interval.ZERO))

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

    items = dict.fromkeys(ev.item for ev in events)
    times = {item: duration(item, MemoryContention.UNCONTENDED, machine) for item in items}
    profiles = {item: ItemProfile.of(item, machine) for item in items}
    solos = [times[ev.item] for ev in events]
    profs = [profiles[ev.item] for ev in events]

    def run_bound(*, upper: bool) -> tuple[list[float], list[float], float]:
        caps = FabricRates.of(machine, upper=upper)
        hbm_share = 1 - machine.background / machine.chip.hbm.peak
        sram = machine.chip.cluster.pe.sram
        banks = caps.dm_port * sram.banks * sram.bank_bytes / sram.slice_bw_bytes_per_cycle
        launch_t, hold_t, body_t = [0.0] * count, [0.0] * count, [0.0] * count
        hbm_r, dm_r = [0.0] * count, [0.0] * count
        for i, pf in enumerate(profs):
            solo = caps.pick(solos[i])
            ln = min(solo, caps.pick(pf.launch))
            launch_t[i] = ln
            hold_t[i] = min(solo, max(ln, caps.pick(pf.hold)))
            body_t[i] = max(0.0, solo - ln)
            item = events[i].item
            if machine.background and isinstance(item, Hbm) and item.channel is Engine.TDMA:
                body_t[i] /= hbm_share
            if (body := body_t[i]) > 0.0:
                hbm_r[i] = pf.hbm_bytes / (body * 1e-6) if pf.hbm_bytes > 0.0 else 0.0
                if pf.dpe_slices > 0:
                    dm_r[i] = pf.dpe_slices * caps.slice_dm_rate
                elif pf.dm_bytes > 0.0:
                    dm_r[i] = pf.dm_bytes / (body * 1e-6)

        rem_p = list(indeg)
        ready_m: dict[int, list[tuple[int, int]]] = {}
        pending: list[tuple[float, int]] = []
        t = 0.0

        def enqueue(i: int) -> None:
            if events[i].release > t:
                heapq.heappush(pending, (events[i].release, i))
                return
            heapq.heappush(
                ready_m.setdefault(profs[i].locks, []), (priorities[i] if priorities else i, i)
            )

        for i in range(count):
            if rem_p[i] == 0:
                enqueue(i)
        launching: list[tuple[float, int]] = []
        finishing: list[tuple[float, int]] = []
        active: dict[int, float] = {}
        waiting: list[int] = []
        main = sub = None
        cp_done, starts, ends = [0.0] * count, [0.0] * count, [0.0] * count
        t, cp_end, busy, done, total = 0.0, 0.0, 0, 0, 0.0

        def complete(idx: int, now: float) -> None:
            nonlocal busy, done, total, main, sub
            if idx == main:
                main = None
            if idx == sub:
                sub = None
            busy &= ~profs[idx].locks
            ends[idx] = now
            if now > total:
                total = now
            done += 1
            for dst in succs[idx]:
                rem_p[dst] -= 1
                if rem_p[dst] == 0:
                    enqueue(dst)

        def next_mask() -> int | None:
            best_i: tuple[int, int] | None = None
            best_m: int | None = None
            for mask, heap in ready_m.items():
                if not heap or busy & mask:
                    continue
                item = events[heap[0][1]].item
                if (
                    upper
                    and main is not None
                    and isinstance(events[main].item, Dpe)
                    and isinstance(item, Sram)
                    and item.engine is Engine.SUB
                    and item.slice_bytes
                    and item.target is not MemorySpace.TRF
                ):
                    continue
                if best_i is None or heap[0] < best_i:
                    best_i, best_m = heap[0], mask
            return best_m

        while done < count:
            while pending and pending[0][0] <= t:
                enqueue(heapq.heappop(pending)[1])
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
                    _, idx = heapq.heappop(ready_m[mask])
                    starts[idx] = t
                    busy |= profs[idx].locks
                    if events[idx].item.engine is Engine.MAIN:
                        main = idx
                    if events[idx].item.engine is Engine.SUB:
                        sub = idx
                    if upper and idx in (main, sub) and main is not None and sub is not None:
                        chip = machine.chip
                        elapsed = round((t - starts[main]) * chip.tcp_clock / 1e6)
                        consumed = round((t - starts[sub]) * chip.tcp_clock / 1e6)
                        length = max(0, (profs[sub].sub_read + 7) // 8 - consumed)
                        streams = profs[main].streams
                        waits = sum(s.stall(length, consumed * 8, elapsed) for s in streams)
                        is_dpe = idx == main and isinstance(events[main].item, Dpe)
                        clock = chip.cluster.pe.tu.dpe.half_clock if is_dpe else 0
                        loss = (2 * waits + clock) * 1e6 / chip.core_clock
                        if sub in active:
                            active[sub] += loss
                        else:
                            body_t[sub] += loss
                    cp_end = t + hold_t[idx]
                    cp_done[idx] = cp_end
                    if body_t[idx] > 0.0:
                        if launch_t[idx] > 0.0:
                            heapq.heappush(launching, (t + launch_t[idx], idx))
                        else:
                            active[idx] = body_t[idx]
                    elif (t_fin := cp_end) <= t + eps:
                        complete(idx, t)
                    else:
                        heapq.heappush(finishing, (t_fin, idx))
                    progress = True

            if done == count:
                break

            hbm_d = [(i, hbm_r[i]) for i in active if hbm_r[i] > 0.0]
            has_r = any(profs[i].is_read for i, _ in hbm_d)
            has_w = any(profs[i].is_write for i, _ in hbm_d)
            has_g = any(profs[i].is_gather for i, _ in hbm_d)
            ceiling = caps.hbm_gather_rw if has_g and has_w else (
                caps.hbm_rw if has_r and has_w else caps.hbm_seq
            )  # fmt: skip
            h_sc = caps.water_fill(hbm_d, ceiling * hbm_share)
            dm_d = [(i, dm_r[i]) for i in active if dm_r[i] > 0.0 and (main is None or i != sub)]
            mapped = any(
                isinstance(it := events[i].item, Dpe) and it.read_bytes is not None for i in active
            )
            d_sc = caps.water_fill(dm_d, banks if mapped else caps.dm_port)
            trf_pes = 0
            for k in active:
                trf_pes |= profs[k].trf_conflict_pes
            rates = {
                i: 0.0
                if profs[i].trf_writer_pes & trf_pes
                else min(h_sc.get(i, 1.0), d_sc.get(i, 1.0))
                for i in active
            }

            # Compute delta directly to avoid catastrophic cancellation at large clocks.
            dt, eps = math.inf, max(1e-15, 1e-12 * max(1.0, t))
            if pending:
                dt = min(dt, pending[0][0] - t)
            if cp_end > t + eps and next_mask() is not None:
                dt = min(dt, cp_end - t)
            if launching:
                dt = min(dt, max(0.0, launching[0][0] - t))
            if finishing:
                dt = min(dt, max(0.0, finishing[0][0] - t))
            for i, rem in active.items():
                if rates[i] > 0.0:
                    dt = min(dt, rem / rates[i])
            t += dt
            eps_n = max(1e-15, 1e-12 * max(1.0, t))
            done_now: list[int] = []
            for i in list(active):
                rem_a = active[i] - rates[i] * dt
                if rem_a <= max(1e-15, 1e-12 * body_t[i]):
                    del active[i]
                    done_now.append(i)
                else:
                    active[i] = rem_a
            land_pes = 0
            for k in active if upper and (done_now or waiting) else ():
                land_pes |= profs[k].landing_pes
            still: list[int] = []
            for i in (*waiting, *done_now):
                if upper and (profs[i].dm_reader_pes & land_pes):
                    still.append(i)
                elif (t_fin := max(t, cp_done[i])) <= t + eps_n:
                    complete(i, t)
                else:
                    heapq.heappush(finishing, (t_fin, i))
            waiting = still
        if observe:
            observe(starts, ends, total)
        return starts, ends, total

    def iv(a: float, b: float) -> Interval:
        return Interval(Duration(min(a, b)), Duration(max(a, b)))

    s_lo, e_lo, tot_lo = run_bound(upper=False)
    s_hi, e_hi, tot_hi = run_bound(upper=True)
    spans = tuple(
        TimelineSpan(ev.op_id, ev.item.engine, iv(s_lo[i], s_hi[i]), iv(e_lo[i], e_hi[i]), ev.coord)
        for i, ev in enumerate(events)
    )
    return Ok((spans, iv(tot_lo, tot_hi)))
