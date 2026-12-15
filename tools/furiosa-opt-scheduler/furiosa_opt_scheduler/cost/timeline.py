"""Five-engine max-plus timeline estimator shared across IR stages."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import Branch, Each, Run, ScheduleIr, Step, method_tu
from ..ir.visa import VisaIr
from ..ir.work import Engine, HbmDirection, MemorySpace
from ..machine import Compiler, Duration, Interval, Machine, MemoryContention
from ..structures.graph import toposort
from .duration import duration

__all__ = ["Shape", "Span", "Timeline", "estimate", "expand", "simulate"]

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
    """Five-engine max-plus timeline tagged with its IR stage `S`.

    `compiler_gap` measures modeled compiler-parameter sensitivity (`extra_sync` and
    `sram_reserve` spill) on this graph, distinct from Stage-2 explicit lowering debt.
    """

    spans: tuple[Span, ...]
    total: Interval
    compiler_gap: Duration = Duration.ZERO


def expand(schedule: ScheduleIr, visa: VisaIr, shape: Shape) -> work.Graph:
    """Expands `schedule` at `shape` with leaf `visa` commands and per-occurrence edges."""
    extents = dict(shape.axes)
    items: list[work.Item] = []
    edges: list[work.Edge] = []
    producers: dict[str, str] = {}
    seen: dict[str, int] = {}
    origin_tags: dict[str, list[str]] = defaultdict(list)

    def walk(steps: tuple[Step, ...]) -> None:
        for step in steps:
            match step:
                case Run():
                    occ = seen.get(step.named, 0)
                    tag = step.named if occ == 0 else f"{step.named}#{occ}"
                    seen[step.named] = occ + 1
                    leaves = visa.by_origin(step.named) or visa.by_origin(step.bind)
                    tu = (
                        method_tu(step.method)
                        if (step.tu is not None or step.exec_method is not None)
                        else None
                    )
                    for leaf in leaves:
                        items.append(
                            replace(leaf, origin=tag, unit=tu)
                            if tu is not None and isinstance(leaf, work.Dpe | work.Ve)
                            else replace(leaf, origin=tag)
                        )
                    if leaves:
                        base_orig = leaves[0].origin
                        origin_tags[base_orig].append(tag)
                        if step.named != base_orig:
                            origin_tags[step.named].append(tag)
                    for opnd in step.operands:
                        if (src := producers.get(opnd.name)) is not None and src != tag:
                            edges.append(work.Edge(source=src, target=tag, reason="data"))
                    for out in step.all_outputs():
                        producers[out] = tag
                case Each():
                    ext = extents.get(step.axis, 1)
                    trips = (
                        (ext + step.tile - 1) // step.tile if step.tile and step.tile > 0 else ext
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
    for edge in visa.graph.edges:
        for src_tag, dst_tag in zip(
            origin_tags.get(edge.source, ()), origin_tags.get(edge.target, ()), strict=False
        ):
            if src_tag != dst_tag:
                edges.append(work.Edge(source=src_tag, target=dst_tag, reason=edge.reason))
    return work.Graph(tuple(items), tuple(edges), visa.graph.allocations)


def simulate(
    graph: work.Graph, machine: Machine, extra_sync: Interval
) -> tuple[tuple[Span, ...], Interval]:
    """Runs bounded fixed-point max-plus simulation with traversal-order-invariant contention."""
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

    def classify(
        idx: int,
        item: work.Item,
        span: Span,
        hbm_wins: list[tuple[int, Engine, HbmDirection, Interval, Interval]],
        pcie_wins: list[tuple[int, Interval, Interval]],
    ) -> MemoryContention:
        start, end = span.start, span.end
        if isinstance(item, work.Hbm):
            if item.direction is HbmDirection.RW:
                return MemoryContention.CONTENDED
            over_hbm = any(
                i != idx
                and (w_eng is not item.engine or w_dir is not item.direction)
                and w_end.upper > start.lower
                and w_start.lower < end.upper
                for i, w_eng, w_dir, w_start, w_end in hbm_wins
            )
            over_pcie = any(
                i != idx and p_end.upper > start.lower and p_start.lower < end.upper
                for i, p_start, p_end in pcie_wins
            )
            if over_hbm or over_pcie:
                return MemoryContention.CONTENDED
        elif isinstance(item, work.Dpe | work.Sram) and any(
            i != idx and w_end.upper > start.lower and w_start.lower < end.upper
            for i, _, _, w_start, w_end in hbm_wins
        ):
            return MemoryContention.CONTENDED
        return MemoryContention.UNCONTENDED

    modes = [MemoryContention.UNCONTENDED] * len(ordered)
    spans: list[Span] = []
    total = Interval.ZERO
    for step in range(3):
        engine_end = dict.fromkeys(Engine, Interval.ZERO)
        origin_end: dict[str, Interval] = {}
        spans = []
        total = Interval.ZERO
        for idx, item in enumerate(ordered):
            eng = item.engine
            ready = engine_end[eng]
            for src in preds.get(item.origin, ()):
                if src in origin_end:
                    ready = ready.max(origin_end[src])
            end = ready + duration(item, modes[idx], machine) + extra_sync
            engine_end[eng] = end
            prev = origin_end.get(item.origin)
            origin_end[item.origin] = end if prev is None else prev.max(end)
            spans.append(Span(origin=item.origin, engine=eng, start=ready, end=end))
            total = total.max(end)
        if step == 2:
            break
        hbm_wins = [
            (i, item.engine, item.direction, spans[i].start, spans[i].end)
            for i, item in enumerate(ordered)
            if isinstance(item, work.Hbm)
        ]
        pcie_wins = [
            (i, spans[i].start, spans[i].end)
            for i, item in enumerate(ordered)
            if isinstance(item, work.Link)
        ]
        next_modes = [
            classify(idx, item, spans[idx], hbm_wins, pcie_wins) for idx, item in enumerate(ordered)
        ]
        if next_modes == modes:
            break
        modes = next_modes
    return tuple(spans), total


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
    ideal_spans, ideal_total = simulate(graph, machine, Interval.ZERO)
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
        return Timeline(spans=ideal_spans, total=ideal_total)
    comp_spans, comp_total = simulate(graph, machine, sync_iv)
    total = comp_total + spill_iv
    gap = max(0.0, total.midpoint.microseconds - ideal_total.midpoint.microseconds)
    return Timeline(spans=comp_spans, total=total, compiler_gap=Duration(gap))
