"""Per-engine exclusive-lock DAG scheduler for folded engine-window graphs."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from ..ir.work import Engine
from ..machine import Duration, Interval
from ..result import Err, Ok, Result
from .fabric_profile import ENG_BIT

__all__ = ["EngineWindow", "FoldGraph", "FoldSpan", "SimOut", "simulate_folded"]


@dataclass(frozen=True, slots=True)
class FoldSpan:
    """One engine activity span (or a zero-cost anchor when `engine` is `None`)."""

    engine: Engine | None
    lo: float
    hi: float
    busy: float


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

    def merge(self, other: EngineWindow) -> EngineWindow:
        """Unions two windows on the same engine, summing their midpoint busy times."""
        return EngineWindow(
            min(self.offset_lo, other.offset_lo),
            max(self.end_lo, other.end_lo),
            min(self.offset_hi, other.offset_hi),
            max(self.end_hi, other.end_hi),
            self.busy + other.busy,
        )


SimOut = tuple[Interval, dict[Engine, EngineWindow], tuple[list[float], list[float]]]


def simulate_folded(graph: FoldGraph) -> Result[SimOut, str]:
    """Schedules `graph` under per-engine exclusive locks and delayed intra-block offsets."""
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

    def run_bound(*, upper: bool) -> tuple[list[float], list[float], float]:
        rem_p = list(indeg)
        delayed: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for src, dst, d_lo, d_hi in graph.delayed:
            delayed[src].append((dst, d_hi if upper else d_lo))
            rem_p[dst] += 1
        locks = [0 if nd.engine is None else ENG_BIT[nd.engine] for nd in nodes]
        durs = [nd.hi if upper else nd.lo for nd in nodes]
        ready = {i for i in range(n) if rem_p[i] == 0}
        events: list[tuple[float, int, int]] = []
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
                while events and events[0][0] <= t + eps:
                    _, kind, idx = heapq.heappop(events)
                    progress = True
                    if kind == 0:
                        finish(idx)
                    else:
                        wake(idx)
                while (idx := min((i for i in ready if (busy & locks[i]) == 0), default=-1)) >= 0:
                    ready.remove(idx)
                    starts[idx], busy, progress = t, busy | locks[idx], True
                    for dst, delta in delayed[idx]:
                        heapq.heappush(events, (t + delta, 1, dst))
                    if durs[idx] > 0.0:
                        heapq.heappush(events, (t + durs[idx], 0, idx))
                    else:
                        finish(idx)
            if done < n:
                t = max(t, events[0][0])
        return starts, ends, total

    s_lo, e_lo, tot_lo = run_bound(upper=False)
    s_hi, e_hi, tot_hi = run_bound(upper=True)
    wins: dict[Engine, EngineWindow] = {}
    for i, node in enumerate(nodes):
        if (eng := node.engine) is not None:
            w = EngineWindow(s_lo[i], e_lo[i], s_hi[i], e_hi[i], node.busy)
            wins[eng] = w if eng not in wins else wins[eng].merge(w)
    iv = Interval(Duration(min(tot_lo, tot_hi)), Duration(max(tot_lo, tot_hi)))
    return Ok((iv, wins, (e_lo, e_hi)))
