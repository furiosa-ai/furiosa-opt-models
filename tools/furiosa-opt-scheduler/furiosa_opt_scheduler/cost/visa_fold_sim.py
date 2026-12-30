"""Per-engine exclusive-lock fluid DAG scheduler for folded engine-window graphs."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from ..ir.work import Engine
from ..machine import Duration, Interval, Machine
from ..result import Err, Ok, Result
from .fabric_profile import ENG_BIT, FabricRates

__all__ = ["EngineWindow", "FoldGraph", "FoldSpan", "SimOut", "simulate_folded"]


@dataclass(frozen=True, slots=True)
class FoldSpan:
    """One engine activity span (or a zero-cost anchor when `engine` is `None`)."""

    engine: Engine | None
    lo: float
    hi: float
    busy: float
    hbm_read: float = 0.0
    hbm_write: float = 0.0


@dataclass(frozen=True, slots=True)
class FoldGraph:
    """DAG of `FoldSpan` windows with delayed intra-block offsets and peak DM bytes."""

    nodes: tuple[FoldSpan, ...]
    edges: tuple[tuple[int, int], ...]
    delayed: tuple[tuple[int, int, float, float], ...]
    dm_bytes: int


@dataclass(frozen=True, slots=True)
class EngineWindow:
    """Relative `[offset, end]` activity window and midpoint busy microseconds for one engine."""

    offset_lo: float
    end_lo: float
    offset_hi: float
    end_hi: float
    busy: float
    hbm_read: float = 0.0
    hbm_write: float = 0.0

    def merge(self, other: EngineWindow) -> EngineWindow:
        """Unions two windows on the same engine, summing their midpoint busy times."""
        return EngineWindow(
            min(self.offset_lo, other.offset_lo),
            max(self.end_lo, other.end_lo),
            min(self.offset_hi, other.offset_hi),
            max(self.end_hi, other.end_hi),
            self.busy + other.busy,
            self.hbm_read + other.hbm_read,
            self.hbm_write + other.hbm_write,
        )


SimOut = tuple[Interval, dict[Engine, EngineWindow], tuple[list[float], list[float]]]


def simulate_folded(graph: FoldGraph, machine: Machine | None = None) -> Result[SimOut, str]:
    """Schedules `graph` under per-engine locks, delayed offsets, and HBM RW contention."""
    nodes, n = graph.nodes, len(graph.nodes)
    if n == 0:
        return Ok((Interval.ZERO, {}, ([], [])))
    order = TopologicalSorter[int]()
    succs: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for src, dst in dict.fromkeys(graph.edges):
        order.add(dst, src)
        succs[src].append(dst)
        indeg[dst] += 1
    for src, dst, _, _ in graph.delayed:
        order.add(dst, src)
    try:
        order.prepare()
    except CycleError:
        return Err("cycle in FoldGraph")
    mach = machine or Machine()
    hbm_share = 1.0 - mach.background / mach.chip.hbm.peak

    def run_bound(*, upper: bool) -> tuple[list[float], list[float], float]:
        caps = FabricRates.of(mach, upper=upper)
        rem_p = list(indeg)
        delayed: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for src, dst, d_lo, d_hi in graph.delayed:
            delayed[src].append((dst, d_hi if upper else d_lo))
            rem_p[dst] += 1
        locks = [0 if nd.engine is None else ENG_BIT[nd.engine] for nd in nodes]
        durs = [nd.hi if upper else nd.lo for nd in nodes]
        hbm_r = [
            (nd.hbm_read + nd.hbm_write) / (durs[i] * 1e-6)
            if durs[i] > 0.0 and (nd.hbm_read > 0.0 or nd.hbm_write > 0.0)
            else 0.0
            for i, nd in enumerate(nodes)
        ]
        ready = {i for i in range(n) if rem_p[i] == 0}
        wakes: list[tuple[float, int]] = []
        active: dict[int, float] = {}
        starts, ends = [0.0] * n, [0.0] * n
        t, busy, done, total = 0.0, 0, 0, 0.0

        def wake(dst: int) -> None:
            rem_p[dst] -= 1
            if rem_p[dst] == 0:
                ready.add(dst)

        def finish(idx: int) -> None:
            nonlocal busy, done, total
            busy &= ~locks[idx]
            ends[idx], total, done = t, max(total, t), done + 1
            for dst in succs[idx]:
                wake(dst)

        while done < n:
            progress = True
            while progress:
                progress, eps = False, max(1e-15, 1e-12 * max(1.0, t))
                while wakes and wakes[0][0] <= t + eps:
                    wake(heapq.heappop(wakes)[1])
                    progress = True
                while (idx := min((i for i in ready if (busy & locks[i]) == 0), default=-1)) >= 0:
                    ready.remove(idx)
                    starts[idx], busy, progress = t, busy | locks[idx], True
                    for dst, delta in delayed[idx]:
                        heapq.heappush(wakes, (t + delta, dst))
                    if durs[idx] > 0.0:
                        active[idx] = durs[idx]
                    else:
                        finish(idx)
            if done == n:
                break
            hbm_d = [(i, hbm_r[i]) for i in active if hbm_r[i] > 0.0]
            has_r = any(nodes[i].hbm_read > 0.0 for i, _ in hbm_d)
            has_w = any(nodes[i].hbm_write > 0.0 for i, _ in hbm_d)
            ceiling = caps.hbm_rw if has_r and has_w else caps.hbm_seq
            rates = caps.water_fill(hbm_d, ceiling * hbm_share)
            dt = math.inf
            if wakes:
                dt = min(dt, max(0.0, wakes[0][0] - t))
            for i, rem in active.items():
                dt = min(dt, rem / rates.get(i, 1.0))
            t += dt
            for i in list(active):
                rem_a = active[i] - rates.get(i, 1.0) * dt
                if rem_a <= max(1e-15, 1e-12 * durs[i]):
                    del active[i]
                    finish(i)
                else:
                    active[i] = rem_a
        return starts, ends, total

    s_lo, e_lo, tot_lo = run_bound(upper=False)
    s_hi, e_hi, tot_hi = run_bound(upper=True)
    wins: dict[Engine, EngineWindow] = {}
    for i, node in enumerate(nodes):
        if (eng := node.engine) is not None:
            w = EngineWindow(
                s_lo[i], e_lo[i], s_hi[i], e_hi[i], node.busy, node.hbm_read, node.hbm_write
            )
            wins[eng] = w if eng not in wins else wins[eng].merge(w)
    iv = Interval(Duration(min(tot_lo, tot_hi)), Duration(max(tot_lo, tot_hi)))
    return Ok((iv, wins, (e_lo, e_hi)))
