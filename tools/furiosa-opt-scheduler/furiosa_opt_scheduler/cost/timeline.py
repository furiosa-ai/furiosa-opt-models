"""Five-engine max-plus timeline estimator shared across IR stages."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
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

__all__ = ["Shape", "SimState", "Span", "Timeline", "estimate", "expand"]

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


@dataclass(frozen=True, slots=True)
class HbmWindow:
    """One active HBM transfer interval tracked for bus and SRAM port contention."""

    engine: Engine
    direction: HbmDirection
    start: Interval
    end: Interval


@dataclass(frozen=True, slots=True)
class ExpandState:
    """Immutable fold state expanding a `ScheduleIr` tree against leaf `VisaIr` items."""

    items: tuple[work.Item, ...] = ()
    edges: tuple[work.Edge, ...] = ()
    producers: Mapping[str, str] = field(default_factory=dict[str, str])
    seen: Mapping[str, int] = field(default_factory=dict[str, int])

    def run(self, step: Run, visa: VisaIr) -> ExpandState:
        occ = self.seen.get(step.named, 0)
        tag = step.named if occ == 0 else f"{step.named}#{occ}"
        leaves = visa.by_origin(step.named) or visa.by_origin(step.bind)
        tu = (
            method_tu(step.method)
            if (step.tu is not None or step.exec_method is not None)
            else None
        )
        added = tuple(
            replace(leaf, origin=tag, unit=tu)
            if tu is not None and isinstance(leaf, work.Dpe | work.Ve)
            else replace(leaf, origin=tag)
            for leaf in leaves
        )
        new_edges = tuple(
            work.Edge(source=src, target=tag, reason="data")
            for opnd in step.operands
            if (src := self.producers.get(opnd.name)) is not None and src != tag
        )
        next_prod = {**self.producers, **{out: tag for out in step.all_outputs()}}
        next_seen = {**self.seen, step.named: occ + 1}
        return ExpandState((*self.items, *added), (*self.edges, *new_edges), next_prod, next_seen)

    def walk(
        self, steps: tuple[Step, ...], visa: VisaIr, extents: Mapping[str, int]
    ) -> ExpandState:
        state = self
        for step in steps:
            match step:
                case Run():
                    state = state.run(step, visa)
                case Each():
                    ext = extents.get(step.axis, 1)
                    trips = (
                        (ext + step.tile - 1) // step.tile if step.tile and step.tile > 0 else ext
                    )
                    for _ in range(max(0, trips)):
                        state = state.walk(step.body, visa, extents)
                case Branch():
                    chosen = (
                        step.then_body
                        if extents.get(step.axis, 0) <= step.threshold
                        else step.else_body
                    )
                    state = state.walk(chosen, visa, extents)
        return state


def expand(schedule: ScheduleIr, visa: VisaIr, shape: Shape) -> work.Graph:
    """Expands `schedule` at `shape` by instantiating leaf `visa` commands in tree order."""
    final = ExpandState().walk(schedule.body, visa, dict(shape.axes))
    valid = frozenset(item.origin for item in final.items)
    visa_edges = tuple(e for e in visa.graph.edges if e.source in valid and e.target in valid)
    return work.Graph(final.items, (*final.edges, *visa_edges), visa.graph.allocations)


@dataclass(frozen=True, slots=True)
class SimState:
    """Immutable max-plus simulation state folded functionally over ordered work items."""

    engine_end: Mapping[Engine, Interval]
    origin_end: Mapping[str, Interval]
    active_hbm: tuple[HbmWindow, ...]
    active_pcie: tuple[tuple[Interval, Interval], ...]
    spans: tuple[Span, ...]
    total: Interval

    @classmethod
    def empty(cls) -> SimState:
        return cls(dict.fromkeys(Engine, Interval.ZERO), {}, (), (), (), Interval.ZERO)

    def contention(self, item: work.Item, ready: Interval, machine: Machine) -> MemoryContention:
        if isinstance(item, work.Hbm):
            end = ready + duration(item, MemoryContention.UNCONTENDED, machine)
            over_hbm = any(
                (w.engine is not item.engine or w.direction is not item.direction)
                and w.end.upper > ready.lower and w.start.lower < end.upper
                for w in self.active_hbm
            )  # fmt: skip
            over_pcie = any(
                p_end.upper > ready.lower and p_start.lower < end.upper
                for p_start, p_end in self.active_pcie
            )
            if item.direction is HbmDirection.RW or over_hbm or over_pcie:
                return MemoryContention.CONTENDED
        elif isinstance(item, work.Dpe | work.Sram):
            end = ready + duration(item, MemoryContention.UNCONTENDED, machine)
            if any(
                w.end.upper > ready.lower and w.start.lower < end.upper for w in self.active_hbm
            ):
                return MemoryContention.CONTENDED
        return MemoryContention.UNCONTENDED

    def advance(
        self,
        item: work.Item,
        preds: Mapping[str, tuple[str, ...]],
        machine: Machine,
        sync: Interval,
    ) -> SimState:
        eng = item.engine
        ready = reduce(
            Interval.max,
            (self.origin_end[src] for src in preds.get(item.origin, ()) if src in self.origin_end),
            self.engine_end[eng],
        )
        end = ready + duration(item, self.contention(item, ready, machine), machine) + sync
        next_eng = {**self.engine_end, eng: end}
        next_orig = {
            **self.origin_end,
            item.origin: self.origin_end.get(item.origin, Interval.ZERO).max(end),
        }
        next_hbm = (
            (*self.active_hbm, HbmWindow(eng, item.direction, ready, end))
            if isinstance(item, work.Hbm)
            else self.active_hbm
        )
        next_pcie = (
            (*self.active_pcie, (ready, end)) if isinstance(item, work.Link) else self.active_pcie
        )
        span = Span(origin=item.origin, engine=eng, start=ready, end=end)
        return SimState(
            next_eng, next_orig, next_hbm, next_pcie, (*self.spans, span), self.total.max(end)
        )

    @classmethod
    def run(cls, graph: work.Graph, machine: Machine, extra_sync: Interval) -> SimState:
        if not graph.edges or len(graph.items) <= 1:
            ordered = graph.items
        else:
            grouped: dict[str, list[work.Item]] = defaultdict(list)
            for item in graph.items:
                grouped[item.origin].append(item)
            names = toposort(tuple(grouped), ((edge.source, edge.target) for edge in graph.edges))
            ordered = tuple(item for origin in names for item in grouped[origin])
        raw_preds: dict[str, list[str]] = defaultdict(list)
        for edge in graph.edges:
            raw_preds[edge.target].append(edge.source)
        preds = {target: tuple(srcs) for target, srcs in raw_preds.items()}
        return reduce(
            lambda st, it: st.advance(it, preds, machine, extra_sync), ordered, cls.empty()
        )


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
    if isinstance(ir, ScheduleIr):
        if visa is None:
            raise ValueError("ScheduleIr estimate requires VisaIr leaf commands")
        graph = expand(ir, visa, shape)
    else:
        graph = ir.graph
    ideal = SimState.run(graph, machine, Interval.ZERO)
    sync_iv = resolved_compiler.extra_sync.interval
    dm_live = max((a.live for a in graph.allocations if a.memory is MemorySpace.DM), default=0)
    extra_dm = max(0, dm_live - resolved_compiler.dm_limit(machine)) - max(
        0, dm_live - machine.chip.dm
    )
    spill_iv = (
        duration(
            work.Hbm("compiler_spill", 2 * extra_dm, 256, HbmDirection.WRITE, Engine.TDMA),
            MemoryContention.UNCONTENDED, machine,
        )
        if extra_dm > 0
        else Interval.ZERO
    )  # fmt: skip
    if sync_iv == Interval.ZERO and spill_iv == Interval.ZERO:
        return Timeline(spans=ideal.spans, total=ideal.total)
    comp = SimState.run(graph, machine, sync_iv)
    total = comp.total + spill_iv
    gap = max(0.0, total.midpoint.microseconds - ideal.total.midpoint.microseconds)
    return Timeline(spans=comp.spans, total=total, compiler_gap=Duration(gap))
