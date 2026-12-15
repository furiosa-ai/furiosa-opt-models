"""Five-engine max-plus timeline estimator shared across IR stages."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import reduce
from typing import Generic, TypeVar

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import Branch, Each, Run, ScheduleIr, Step, method_tu
from ..ir.visa import VisaIr
from ..ir.work import Engine, HbmDirection, MemorySpace
from ..machine import Compiler, Duration, Interval, Machine, MemoryContention
from ..structures.graph import toposort
from .duration import duration

__all__ = ["Shape", "Span", "Timeline", "estimate"]

S = TypeVar("S", ScheduleIr, VisaIr, RlIr)


@dataclass(frozen=True, slots=True)
class Shape:
    """One concrete axis-extent point inside an `Envelope`."""

    axes: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Span:
    """One scheduled or lowered hardware operation on an engine queue."""

    origin: str
    engine: Engine
    start: Interval
    end: Interval


@dataclass(frozen=True, slots=True)
class Timeline(Generic[S]):
    """Five-engine max-plus timeline tagged with its IR stage `S`."""

    spans: tuple[Span, ...]
    total: Interval
    compiler_gap: Duration = Duration.ZERO


def estimate(
    ir: S,
    shape: Shape,
    machine: Machine,
    *,
    visa: VisaIr | None = None,
    compiler: Compiler | None = None,
) -> Timeline[S]:
    """Evaluates `ScheduleIr` (with leaf `visa`), `VisaIr`, or `RlIr` on one shared timeline."""
    resolved_compiler = compiler or Compiler()

    def expand_schedule(schedule: ScheduleIr, leaf_visa: VisaIr) -> work.Graph:
        extents = dict(shape.axes)
        items: list[work.Item] = []
        edges: list[work.Edge] = []
        producers: dict[str, str] = {}
        seen_runs: dict[str, int] = {}

        def walk(steps: tuple[Step, ...]) -> None:
            for step in steps:
                match step:
                    case Run():
                        occ = seen_runs.get(step.named, 0)
                        seen_runs[step.named] = occ + 1
                        tag = step.named if occ == 0 else f"{step.named}#{occ}"
                        leaf_items = leaf_visa.by_origin(step.named) or leaf_visa.by_origin(
                            step.bind
                        )
                        run_tu = (
                            method_tu(step.method)
                            if (step.tu is not None or step.exec_method is not None)
                            else None
                        )
                        items.extend(
                            replace(leaf, origin=tag, unit=run_tu)
                            if run_tu is not None and isinstance(leaf, work.Dpe | work.Ve)
                            else replace(leaf, origin=tag)
                            for leaf in leaf_items
                        )
                        edges.extend(
                            work.Edge(source=src, target=tag, reason="data")
                            for opnd in step.operands
                            if (src := producers.get(opnd.name)) is not None and src != tag
                        )
                        for out_name in step.all_outputs():
                            producers[out_name] = tag
                    case Each():
                        extent = extents.get(step.axis, 1)
                        trips = (
                            (extent + step.tile - 1) // step.tile
                            if step.tile and step.tile > 0
                            else extent
                        )
                        for _ in range(max(0, trips)):
                            walk(step.body)
                    case Branch():
                        chosen = (
                            step.then_body
                            if extents.get(step.axis, 0) <= step.threshold
                            else step.else_body
                        )
                        walk(chosen)

        walk(schedule.body)
        valid = {item.origin for item in items}
        visa_edges = tuple(
            edge for edge in leaf_visa.graph.edges if edge.source in valid and edge.target in valid
        )
        return work.Graph(
            items=tuple(items),
            edges=(*edges, *visa_edges),
            allocations=leaf_visa.graph.allocations,
        )

    def simulate(graph: work.Graph, extra_sync: Interval) -> Timeline[S]:
        if not graph.edges or len(graph.items) <= 1:
            ordered = graph.items
        else:
            grouped: dict[str, list[work.Item]] = defaultdict(list)
            for item in graph.items:
                grouped[item.origin].append(item)
            names = toposort(tuple(grouped), ((edge.source, edge.target) for edge in graph.edges))
            ordered = tuple(item for origin in names for item in grouped[origin])

        preds: dict[str, list[str]] = defaultdict(list)
        for edge in graph.edges:
            preds[edge.target].append(edge.source)

        engine_end: dict[Engine, Interval] = dict.fromkeys(Engine, Interval.ZERO)
        origin_end: dict[str, Interval] = {}
        active_hbm: list[tuple[Engine, HbmDirection, Interval, Interval]] = []
        active_pcie: list[tuple[Interval, Interval]] = []
        spans: list[Span] = []
        total = Interval.ZERO

        for item in ordered:
            eng = item.engine
            ready = reduce(
                Interval.max,
                (origin_end[src] for src in preds.get(item.origin, ()) if src in origin_end),
                engine_end[eng],
            )
            contention = MemoryContention.UNCONTENDED
            if isinstance(item, work.Hbm):
                base_end = ready + duration(item, MemoryContention.UNCONTENDED, machine)
                overlaps_hbm = any(
                    (o_eng is not eng or o_dir is not item.direction)
                    and o_end.upper > ready.lower
                    and o_start.lower < base_end.upper
                    for o_eng, o_dir, o_start, o_end in active_hbm
                )
                overlaps_pcie = any(
                    p_end.upper > ready.lower and p_start.lower < base_end.upper
                    for p_start, p_end in active_pcie
                )
                if item.direction is HbmDirection.RW or overlaps_hbm or overlaps_pcie:
                    contention = MemoryContention.CONTENDED
            elif isinstance(item, work.Dpe):
                base_end = ready + duration(item, MemoryContention.UNCONTENDED, machine)
                if any(
                    o_end.upper > ready.lower and o_start.lower < base_end.upper
                    for _, _, o_start, o_end in active_hbm
                ):
                    contention = MemoryContention.CONTENDED
            end = ready + duration(item, contention, machine) + extra_sync
            engine_end[eng] = end
            origin_end[item.origin] = origin_end.get(item.origin, Interval.ZERO).max(end)
            total = total.max(end)
            if isinstance(item, work.Hbm):
                active_hbm.append((eng, item.direction, ready, end))
            elif isinstance(item, work.Link):
                active_pcie.append((ready, end))
            spans.append(Span(origin=item.origin, engine=eng, start=ready, end=end))

        return Timeline(spans=tuple(spans), total=total)

    if isinstance(ir, ScheduleIr):
        if visa is None:
            raise ValueError("ScheduleIr estimate requires VisaIr leaf commands")
        graph = expand_schedule(ir, visa)
    else:
        graph = ir.graph
    ideal = simulate(graph, Interval.ZERO)
    sync_iv = resolved_compiler.extra_sync.interval
    dm_live = max((a.live for a in graph.allocations if a.memory is MemorySpace.DM), default=0)
    extra_dm = max(0, dm_live - resolved_compiler.dm_limit(machine)) - max(
        0, dm_live - machine.chip.dm
    )
    spill_iv = (
        duration(
            work.Hbm("compiler_spill", 2 * extra_dm, 256, HbmDirection.WRITE, Engine.TDMA),
            MemoryContention.UNCONTENDED,
            machine,
        )
        if extra_dm > 0
        else Interval.ZERO
    )
    if sync_iv == Interval.ZERO and spill_iv == Interval.ZERO:
        return ideal
    comp = simulate(graph, sync_iv)
    total = comp.total + spill_iv
    gap = max(0.0, total.midpoint.microseconds - ideal.total.midpoint.microseconds)
    return Timeline(spans=comp.spans, total=total, compiler_gap=Duration(gap))
