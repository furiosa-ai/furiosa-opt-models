"""Five-engine chronological discrete-event timeline estimator shared across IR stages."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import ScheduleIr
from ..ir.visa import VisaIr
from ..ir.work import Engine, HbmDirection, MemorySpace
from ..machine import Compiler, Duration, Interval, Machine, MemoryContention
from .duration import duration
from .events import Coord, Event, EventGraph, Shape, branch_levels, expand

__all__ = [
    "Convergence", "Coord", "Event", "EventGraph", "Shape",
    "Span", "Timeline", "branch_levels", "estimate", "expand", "simulate",
]  # fmt: skip

S = TypeVar("S", ScheduleIr, VisaIr, RlIr)
MAX_FIXED_POINT_ITERS = 4


class Convergence(StrEnum):
    """Fixed-point convergence outcome of bounded contention simulation."""

    CONVERGED = "converged"
    OSCILLATING = "oscillating"
    BUDGET_EXHAUSTED = "budget_exhausted"


@dataclass(frozen=True, slots=True)
class Span:
    """One scheduled or lowered hardware operation on an engine queue."""

    origin: str
    engine: Engine
    start: Interval
    end: Interval
    coord: Coord = ()


@dataclass(frozen=True, slots=True)
class Timeline(Generic[S]):
    """Five-engine max-plus timeline tagged with its IR stage `S`."""

    spans: tuple[Span, ...]
    total: Interval
    compiler_gap: Duration = Duration.ZERO
    convergence: Convergence = Convergence.CONVERGED


def simulate(
    graph: EventGraph | work.Graph,
    machine: Machine,
    extra_sync: Interval,
) -> tuple[tuple[Span, ...], Interval, Convergence]:
    """Runs chronological discrete-event simulation with bounded contention fixed-point."""
    event_graph = graph if isinstance(graph, EventGraph) else EventGraph.from_work(graph)
    events = event_graph.events
    count = len(events)
    if count == 0:
        return (), Interval.ZERO, Convergence.CONVERGED

    successors: list[list[int]] = [[] for _ in range(count)]
    base_indegree = [0] * count
    for src_index, dst_index in event_graph.edges:
        successors[src_index].append(dst_index)
        base_indegree[dst_index] += 1

    def uses_switch(item: work.Item) -> bool:
        return isinstance(item, work.Switch) or (isinstance(item, work.Ve) and item.inter_slice)

    def run_pass(modes: tuple[MemoryContention, ...]) -> tuple[tuple[Span, ...], Interval]:
        indegree = list(base_indegree)
        dep_ready = [Interval.ZERO] * count
        engine_end, switch_end = dict.fromkeys(Engine, Interval.ZERO), Interval.ZERO
        ready_queues: dict[Engine, list[tuple[float, float, int]]] = {e: [] for e in Engine}
        scheduled = [False] * count
        spans: list[Span | None] = [None] * count
        total = Interval.ZERO

        for index in range(count):
            if indegree[index] == 0:
                heapq.heappush(ready_queues[events[index].item.engine], (0.0, 0.0, index))

        done = 0
        while done < count:
            best_engine: Engine | None = None
            best_key: tuple[float, float, int] | None = None
            best_start = Interval.ZERO
            for engine, queue in ready_queues.items():
                if queue:
                    head_idx = queue[0][2]
                    start = dep_ready[head_idx].max(engine_end[engine])
                    if uses_switch(events[head_idx].item):
                        start = start.max(switch_end)
                    key = (start.midpoint.microseconds, start.lower.microseconds, head_idx)
                    if best_key is None or key < best_key:
                        best_key, best_engine, best_start = key, engine, start
            if best_engine is None:
                index = min(
                    (idx for idx in range(count) if not scheduled[idx]),
                    key=lambda idx: (indegree[idx], idx),
                )
                engine = events[index].item.engine
                start = dep_ready[index].max(engine_end[engine])
                if uses_switch(events[index].item):
                    start = start.max(switch_end)
            else:
                _, _, index = heapq.heappop(ready_queues[best_engine])
                engine, start = best_engine, best_start
            if scheduled[index]:
                continue
            scheduled[index] = True
            done += 1
            event = events[index]
            end = start + duration(event.item, modes[index], machine) + extra_sync
            engine_end[engine] = end
            if uses_switch(event.item):
                switch_end = end
            spans[index] = Span(event.origin, engine, start, end, event.coord)
            total = total.max(end)
            for dst_index in successors[index]:
                dep_ready[dst_index] = dep_ready[dst_index].max(end)
                indegree[dst_index] -= 1
                if indegree[dst_index] == 0 and not scheduled[dst_index]:
                    ready_iv = dep_ready[dst_index]
                    heapq.heappush(
                        ready_queues[events[dst_index].item.engine],
                        (ready_iv.midpoint.microseconds, ready_iv.lower.microseconds, dst_index),
                    )
        return tuple(span for span in spans if span is not None), total

    def classify(
        index: int,
        item: work.Item,
        span: Span,
        hbm_windows: list[tuple[int, Engine, HbmDirection, Interval, Interval]],
        pcie_windows: list[tuple[int, Interval, Interval]],
    ) -> MemoryContention:
        start, end = span.start, span.end
        if isinstance(item, work.Hbm):
            if item.direction is HbmDirection.RW:
                return MemoryContention.CONTENDED
            over_hbm = any(
                other != index
                and (win_eng is not item.engine or win_dir is not item.direction)
                and win_end.upper > start.lower
                and win_start.lower < end.upper
                for other, win_eng, win_dir, win_start, win_end in hbm_windows
            )
            over_pcie = any(
                other != index and win_end.upper > start.lower and win_start.lower < end.upper
                for other, win_start, win_end in pcie_windows
            )
            if over_hbm or over_pcie:
                return MemoryContention.CONTENDED
        elif isinstance(item, work.Dpe | work.Sram) and any(
            other != index and win_end.upper > start.lower and win_start.lower < end.upper
            for other, _, _, win_start, win_end in hbm_windows
        ):
            return MemoryContention.CONTENDED
        return MemoryContention.UNCONTENDED

    modes = (MemoryContention.UNCONTENDED,) * count
    visited: set[tuple[MemoryContention, ...]] = {modes}
    spans: tuple[Span, ...] = ()
    total, convergence = Interval.ZERO, Convergence.BUDGET_EXHAUSTED

    for _ in range(MAX_FIXED_POINT_ITERS):
        spans, total = run_pass(modes)
        hbm_windows = [
            (idx, ev.item.engine, ev.item.direction, spans[idx].start, spans[idx].end)
            for idx, ev in enumerate(events)
            if isinstance(ev.item, work.Hbm)
        ]
        pcie_windows = [
            (idx, spans[idx].start, spans[idx].end)
            for idx, ev in enumerate(events)
            if isinstance(ev.item, work.Link)
        ]
        next_modes = tuple(
            classify(idx, ev.item, spans[idx], hbm_windows, pcie_windows)
            for idx, ev in enumerate(events)
        )
        if next_modes == modes:
            convergence = Convergence.CONVERGED
            break
        if next_modes in visited:
            convergence = Convergence.OSCILLATING
            break
        visited.add(next_modes)
        modes = next_modes

    return spans, total, convergence


def estimate(
    ir: S,
    shape: Shape,
    machine: Machine,
    *,
    visa: VisaIr | None = None,
    compiler: Compiler | None = None,
) -> Timeline[S]:
    """Evaluates `ScheduleIr` (with leaf `visa`), `VisaIr`, or `RlIr` on one shared timeline."""
    comp = compiler or Compiler()
    if isinstance(ir, ScheduleIr):
        if visa is None:
            raise ValueError("ScheduleIr estimate requires VisaIr leaf commands")
        event_graph = expand(ir, visa, shape)
    else:
        event_graph = EventGraph.from_work(ir.graph)
    ideal_spans, ideal_total, ideal_conv = simulate(event_graph, machine, Interval.ZERO)
    sync_iv = comp.extra_sync.interval
    dm_live = max(
        (a.live for a in event_graph.allocations if a.memory is MemorySpace.DM), default=0
    )
    extra_dm = max(0, dm_live - comp.dm_limit(machine)) - max(0, dm_live - machine.chip.dm)
    spill_iv = (
        duration(
            work.Hbm("compiler_spill", 2 * extra_dm, 256, HbmDirection.WRITE, Engine.TDMA),
            MemoryContention.UNCONTENDED, machine,
        )
        if extra_dm > 0 else Interval.ZERO
    )  # fmt: skip
    levels = branch_levels(ir, shape) if isinstance(ir, ScheduleIr) else 0
    dispatch_iv = comp.branch_dispatch * levels if levels > 0 else Interval.ZERO
    if sync_iv == Interval.ZERO and spill_iv == Interval.ZERO and dispatch_iv == Interval.ZERO:
        return Timeline(spans=ideal_spans, total=ideal_total, convergence=ideal_conv)
    comp_spans, comp_total, comp_conv = (
        simulate(event_graph, machine, sync_iv)
        if sync_iv != Interval.ZERO
        else (ideal_spans, ideal_total, ideal_conv)
    )
    total = comp_total + spill_iv + dispatch_iv
    gap = max(0.0, total.midpoint.microseconds - ideal_total.midpoint.microseconds)
    return Timeline(
        spans=comp_spans, total=total, compiler_gap=Duration(gap), convergence=comp_conv
    )
