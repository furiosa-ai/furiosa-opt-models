"""Five-engine chronological discrete-event timeline estimator keyed directly by `OpId`."""

from __future__ import annotations

import heapq
from bisect import bisect_left
from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import ir as sc
from ..ir.visa.ir import VisaIr
from ..ir.work import Engine, HbmDirection
from ..machine import Compiler, Duration, Interval, Machine, MemoryContention
from .cursors import SimCursors
from .duration import duration
from .events import Coord, Event, EventGraph, Shape, expand, fold_trips

__all__ = [
    "Convergence", "Coord", "Event", "EventGraph", "Shape",
    "Timeline", "TimelineSpan", "branch_levels", "estimate", "expand", "simulate",
]  # fmt: skip

S = TypeVar("S", sc.ScheduleIr, VisaIr, RlIr)
MAX_FIXED_POINT_ITERS = 4
WinIndex = tuple[
    list[float],
    list[tuple[float, Engine | None, float, Engine | None]],
    list[tuple[float, int, float, int]],
]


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
    preds: list[list[int]] = [[] for _ in range(count)]
    indegree = [0] * count
    for src_index, dst_index in graph.edges:
        successors[src_index].append(dst_index)
        preds[dst_index].append(src_index)
        indegree[dst_index] += 1

    ready = [i for i in range(count) if indegree[i] == 0]
    heapq.heapify(ready)
    order: list[int] = []
    seen = [False] * count
    while len(order) < count:
        idx = (
            heapq.heappop(ready)
            if ready
            else min((i for i in range(count) if not seen[i]), key=lambda i: (indegree[i], i))
        )
        if seen[idx]:
            continue
        seen[idx] = True
        order.append(idx)
        for dst in successors[idx]:
            indegree[dst] -= 1
            if indegree[dst] == 0 and not seen[dst]:
                heapq.heappush(ready, dst)

    def run_pass(modes: tuple[MemoryContention, ...]) -> tuple[tuple[TimelineSpan, ...], Interval]:
        cur = SimCursors(dict.fromkeys(Engine, Interval.ZERO))
        ends = [Interval.ZERO] * count
        spans: list[TimelineSpan | None] = [None] * count
        prev_sub_end = Interval.ZERO
        sub_run = 0
        for idx in order:
            ev = events[idx]
            dep = Interval.ZERO
            for src in preds[idx]:
                dep = dep.max(ends[src])
            if ev.item.engine is Engine.MAIN and sub_run >= 2:
                dep = dep.max(prev_sub_end)
            start = cur.ready(ev.item, dep)
            end = start + duration(ev.item, modes[idx], machine, compiler) + extra_sync
            cur.advance(ev.item, end)
            ends[idx] = end
            if ev.item.engine is Engine.SUB:
                if sub_run == 0:
                    prev_sub_end = end
                sub_run += 1
            elif ev.item.engine is Engine.MAIN:
                sub_run = 0
            spans[idx] = TimelineSpan(ev.op_id, ev.item.engine, start, end, ev.coord)
        return tuple(s for s in spans if s is not None), cur.total

    def index_windows(raw: list[tuple[int, Engine, float, float]]) -> WinIndex:
        raw.sort(key=lambda w: w[2])
        ws_list: list[float] = []
        top_eng: list[tuple[float, Engine | None, float, Engine | None]] = []
        top_idx: list[tuple[float, int, float, int]] = []
        e1, eng1, e2, eng2 = -1.0, None, -1.0, None
        i1_e, i1, i2_e, i2 = -1.0, -1, -1.0, -1
        for idx_w, eng_w, ws_lo, we_hi in raw:
            ws_list.append(ws_lo)
            if eng1 is eng_w:
                if we_hi > e1:
                    e1 = we_hi
            elif we_hi > e1:
                e2, eng2 = e1, eng1
                e1, eng1 = we_hi, eng_w
            elif we_hi > e2:
                e2, eng2 = we_hi, eng_w
            top_eng.append((e1, eng1, e2, eng2))
            if idx_w == i1:
                if we_hi > i1_e:
                    i1_e = we_hi
            elif we_hi > i1_e:
                i2_e, i2 = i1_e, i1
                i1_e, i1 = we_hi, idx_w
            elif we_hi > i2_e:
                i2_e, i2 = we_hi, idx_w
            top_idx.append((i1_e, i1, i2_e, i2))
        return ws_list, top_eng, top_idx

    def overlaps_any(
        idx_tbl: WinIndex,
        index: int,
        skip_eng: Engine | None,
        bounds: tuple[float, float],
    ) -> bool:
        ws_list, top_eng, top_idx = idx_tbl
        if not ws_list:
            return False
        start_lo, end_hi = bounds
        k = bisect_left(ws_list, end_hi) - 1
        if k < 0:
            return False
        if skip_eng is None:
            ea, ia, eb, _ib = top_idx[k]
            return (ea if ia != index else eb) > start_lo
        e1, eng1, e2, _eng2 = top_eng[k]
        return (e1 if eng1 is not skip_eng else e2) > start_lo

    def classify(
        index: int,
        item: work.Item,
        span: TimelineSpan,
        hbm_idx: WinIndex,
        pcie_idx: WinIndex,
    ) -> MemoryContention:
        bnds = (span.start.lower.microseconds, span.end.upper.microseconds)
        if isinstance(item, work.Hbm):
            if item.direction is HbmDirection.RW:
                return MemoryContention.CONTENDED
            if overlaps_any(hbm_idx, index, item.engine, bnds) or overlaps_any(
                pcie_idx, index, None, bnds
            ):
                return MemoryContention.CONTENDED
        elif isinstance(item, work.Dpe | work.Sram | work.Switch) and overlaps_any(
            hbm_idx, index, item.engine, bnds
        ):
            return MemoryContention.CONTENDED
        return MemoryContention.UNCONTENDED

    modes = (MemoryContention.UNCONTENDED,) * count
    visited: set[tuple[MemoryContention, ...]] = {modes}
    spans, total = tuple[TimelineSpan, ...](), Interval.ZERO
    for _ in range(MAX_FIXED_POINT_ITERS):
        spans, total = run_pass(modes)
        hbm_idx = index_windows(
            [
                (
                    i,
                    ev.item.engine,
                    spans[i].start.lower.microseconds,
                    spans[i].end.upper.microseconds,
                )
                for i, ev in enumerate(events)
                if isinstance(ev.item, work.Hbm)
            ]
        )
        pcie_idx = index_windows(
            [
                (
                    i,
                    ev.item.engine,
                    spans[i].start.lower.microseconds,
                    spans[i].end.upper.microseconds,
                )
                for i, ev in enumerate(events)
                if isinstance(ev.item, work.Link)
            ]
        )
        nxt = tuple(
            classify(i, ev.item, spans[i], hbm_idx, pcie_idx) for i, ev in enumerate(events)
        )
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
            graph = expand(ir, leaf_visa, shape, machine=machine)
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
        or comp.sub_ve_scale != ideal_comp.sub_ve_scale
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
