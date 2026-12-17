"""Five-engine chronological discrete-event timeline estimator keyed directly by `OpId`."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import ir as sc
from ..ir.visa.ir import VisaIr
from ..ir.work import Engine, HbmDirection
from ..machine import Compiler, Duration, Interval, Machine, MemoryContention
from .duration import duration
from .events import Coord, Event, EventGraph, Shape, expand, fold_trips
from .fold import FoldRuntime, SimCursors

__all__ = [
    "Convergence", "Coord", "Event", "EventGraph", "Shape",
    "Timeline", "TimelineSpan", "branch_levels", "estimate", "expand", "simulate",
]  # fmt: skip

S = TypeVar("S", sc.ScheduleIr, VisaIr, RlIr)
MAX_FIXED_POINT_ITERS = 4


class Convergence(StrEnum):
    """Fixed-point convergence outcome of bounded contention simulation."""

    CONVERGED, OSCILLATING, BUDGET_EXHAUSTED = "converged", "oscillating", "budget_exhausted"


@dataclass(frozen=True, slots=True)
class TimelineSpan:
    """One scheduled or lowered hardware operation on an engine queue, keyed by `OpId`."""

    op_id: sc.OpId | None
    engine: Engine
    start: Interval
    end: Interval
    coord: Coord = ()


@dataclass(frozen=True, slots=True)
class Timeline(Generic[S]):
    """Five-engine max-plus timeline tagged with its IR stage `S`."""

    spans: tuple[TimelineSpan, ...]
    total: Interval
    compiler_gap: Duration = Duration.ZERO
    convergence: Convergence = Convergence.CONVERGED


def branch_levels(schedule: sc.ScheduleIr, shape: Shape) -> int:
    """Counts active runtime `Branch` dispatch levels executed at `shape`."""
    extents = dict(shape.axes)

    def walk(stmts: tuple[sc.Stmt, ...], mult: int, loop_vals: dict[str, int]) -> int:
        total = 0
        for st in stmts:
            match st:
                case sc.Fold(body=body):
                    if (trips := fold_trips(st, extents, loop_vals)) > 0:
                        total += walk(body, mult * trips, {**loop_vals, st.var: 0})
                case sc.Branch(axis=ax, threshold=th, then_body=tb, else_body=eb):
                    total += mult + walk(tb if extents.get(ax, 0) <= th else eb, mult, loop_vals)
                case sc.Empty() | sc.Op():
                    pass
        return total

    return walk(schedule.body, 1, {})


def simulate(
    graph: EventGraph,
    machine: Machine,
    extra_sync: Interval,
    compiler: Compiler | None = None,
) -> tuple[tuple[TimelineSpan, ...], Interval, Convergence]:
    """Runs chronological discrete-event simulation with bounded contention fixed-point."""
    events, count = graph.events, len(graph.events)
    if count == 0:
        return (), Interval.ZERO, Convergence.CONVERGED
    successors: list[list[int]] = [[] for _ in range(count)]
    base_indegree = [0] * count
    for src_index, dst_index in graph.edges:
        successors[src_index].append(dst_index)
        base_indegree[dst_index] += 1

    def run_pass(modes: tuple[MemoryContention, ...]) -> tuple[tuple[TimelineSpan, ...], Interval]:
        indegree, dep_ready = list(base_indegree), [Interval.ZERO] * count
        cur = SimCursors(dict.fromkeys(Engine, Interval.ZERO))
        fold_rt = FoldRuntime.of(graph.folds) if graph.folds else None
        ready_queues: dict[Engine, list[tuple[float, float, int]]] = {e: [] for e in Engine}
        scheduled, spans = [False] * count, list[TimelineSpan | None]([None] * count)
        for index in range(count):
            if indegree[index] == 0:
                heapq.heappush(ready_queues[events[index].item.engine], (0.0, 0.0, index))

        def release_dep(dst: int, ready_at: Interval) -> None:
            dep_ready[dst] = dep_ready[dst].max(ready_at)
            indegree[dst] -= 1
            if indegree[dst] == 0 and not scheduled[dst]:
                rv = dep_ready[dst]
                heapq.heappush(
                    ready_queues[events[dst].item.engine],
                    (rv.midpoint.microseconds, rv.lower.microseconds, dst),
                )

        done = 0
        while done < count:
            best_engine: Engine | None = None
            best_key: tuple[float, float, int] | None = None
            best_start = Interval.ZERO
            for engine, queue in ready_queues.items():
                if not queue:
                    continue
                head_idx = queue[0][2]
                start = cur.ready(events[head_idx].item, dep_ready[head_idx])
                key = (start.midpoint.microseconds, start.lower.microseconds, head_idx)
                if best_key is None or key < best_key:
                    best_key, best_engine, best_start = key, engine, start
            if best_engine is None:
                index = min(
                    (i for i in range(count) if not scheduled[i]), key=lambda i: (indegree[i], i)
                )
                engine, start = (
                    events[index].item.engine,
                    cur.ready(events[index].item, dep_ready[index]),
                )
            else:
                _, _, index = heapq.heappop(ready_queues[best_engine])
                engine, start = best_engine, best_start
            if scheduled[index]:
                continue
            scheduled[index], done = True, done + 1
            event = events[index]
            end = start + duration(event.item, modes[index], machine, compiler) + extra_sync
            cur.advance(event.item, end)
            spans[index] = TimelineSpan(event.op_id, engine, start, end, event.coord)
            for dst_index in successors[index]:
                if fold_rt is None or not fold_rt.hold_successor(
                    index, dst_index, events[dst_index].item.engine
                ):
                    release_dep(dst_index, end)
            if fold_rt is not None:
                for dst_index, rel_at in fold_rt.complete(index, event.item, end, cur):
                    release_dep(dst_index, rel_at)
        return tuple(s for s in spans if s is not None), cur.total

    def classify(
        index: int, item: work.Item, span: TimelineSpan,
        hbm_w: list[tuple[int, Engine, Interval, Interval]],
        pcie_w: list[tuple[int, Interval, Interval]],
    ) -> MemoryContention:  # fmt: skip
        start, end = span.start, span.end
        if isinstance(item, work.Hbm):
            if item.direction is HbmDirection.RW:
                return MemoryContention.CONTENDED
            over_hbm = any(
                other != index and eng is not item.engine
                and we.upper > start.lower and ws.lower < end.upper
                for other, eng, ws, we in hbm_w
            )  # fmt: skip
            over_pcie = any(
                other != index and we.upper > start.lower and ws.lower < end.upper
                for other, ws, we in pcie_w
            )
            if over_hbm or over_pcie:
                return MemoryContention.CONTENDED
        elif isinstance(item, work.Dpe | work.Sram) and any(
            other != index and eng is not item.engine
            and we.upper > start.lower and ws.lower < end.upper
            for other, eng, ws, we in hbm_w
        ):  # fmt: skip
            return MemoryContention.CONTENDED
        return MemoryContention.UNCONTENDED

    modes = (MemoryContention.UNCONTENDED,) * count
    visited: set[tuple[MemoryContention, ...]] = {modes}
    spans, total = tuple[TimelineSpan, ...](), Interval.ZERO
    for _ in range(MAX_FIXED_POINT_ITERS):
        spans, total = run_pass(modes)
        hbm_w = [
            (i, ev.item.engine, spans[i].start, spans[i].end)
            for i, ev in enumerate(events) if isinstance(ev.item, work.Hbm)
        ]  # fmt: skip
        pcie_w = [
            (i, spans[i].start, spans[i].end)
            for i, ev in enumerate(events) if isinstance(ev.item, work.Link)
        ]  # fmt: skip
        nxt = tuple(classify(i, ev.item, spans[i], hbm_w, pcie_w) for i, ev in enumerate(events))
        if nxt == modes:
            return spans, total, Convergence.CONVERGED
        if nxt in visited:
            return spans, total, Convergence.OSCILLATING
        visited.add(nxt)
        modes = nxt
    return spans, total, Convergence.BUDGET_EXHAUSTED


def estimate(
    ir: S, shape: Shape, machine: Machine, *,
    visa: VisaIr | None = None, compiler: Compiler | None = None,
) -> Timeline[S]:  # fmt: skip
    """Evaluates canonical `ScheduleIr` (with `visa`), `VisaIr`, or `RlIr` on one timeline."""
    comp, ideal_comp = compiler or Compiler(), Compiler.ideal()
    match ir:
        case sc.ScheduleIr():
            leaf_visa = visa if visa is not None else VisaIr(ir.family, ir.chips, {})
            graph = expand(
                ir, leaf_visa, shape,
                dpe_sat_rows=machine.chip.cluster.pe.tu.dpe.fp8_cols, machine=machine,
            )  # fmt: skip
        case VisaIr():
            graph = EventGraph.from_visa(ir)
        case RlIr():
            graph = EventGraph.from_rl(ir)
    ideal_spans, ideal_total, ideal_conv = simulate(graph, machine, Interval.ZERO, ideal_comp)
    sync_iv, dm_live = comp.extra_sync.interval, graph.memory.dm
    extra_dm = max(0, dm_live - comp.dm_limit(machine)) - max(0, dm_live - machine.chip.dm)
    spill_iv = (
        duration(
            work.Hbm("compiler_spill", 2 * extra_dm, 256, HbmDirection.WRITE, Engine.TDMA),
            MemoryContention.UNCONTENDED, machine, comp,
        )
        if extra_dm > 0 else Interval.ZERO
    )  # fmt: skip
    levels = branch_levels(ir, shape) if isinstance(ir, sc.ScheduleIr) else 0
    dispatch_iv = comp.branch_dispatch * levels if levels > 0 else Interval.ZERO
    rate_debt = (
        comp.sub_trf_scale != ideal_comp.sub_trf_scale
        or comp.sub_switch_scale != ideal_comp.sub_switch_scale
        or comp.main_transposed_bcast_scale != ideal_comp.main_transposed_bcast_scale
    )
    if (
        sync_iv == Interval.ZERO and spill_iv == Interval.ZERO
        and dispatch_iv == Interval.ZERO and not rate_debt
    ):  # fmt: skip
        return Timeline(spans=ideal_spans, total=ideal_total, convergence=ideal_conv)
    comp_spans, comp_total, comp_conv = (
        simulate(graph, machine, sync_iv, comp) if (sync_iv != Interval.ZERO or rate_debt)
        else (ideal_spans, ideal_total, ideal_conv)
    )  # fmt: skip
    total = comp_total + spill_iv + dispatch_iv
    gap = max(0.0, total.midpoint.microseconds - ideal_total.midpoint.microseconds)
    return Timeline(comp_spans, total, Duration(gap), comp_conv)
