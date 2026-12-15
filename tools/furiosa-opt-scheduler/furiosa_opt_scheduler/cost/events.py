"""Coordinate-indexed hardware event graphs expanded from `ScheduleIr` and `VisaIr`."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from ..ir import work
from ..ir.schedule import Branch, Each, Run, ScheduleIr, Step, method_tu
from ..ir.visa import VisaIr

__all__ = ["Coord", "Event", "EventGraph", "Shape", "branch_levels", "expand"]

Coord = tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Shape:
    """One concrete axis-extent point inside an `Envelope`."""

    axes: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Event:
    """One lowered hardware work item at an exact loop-iteration coordinate."""

    origin: str
    coord: Coord
    item: work.Item


@dataclass(frozen=True, slots=True)
class EventGraph:
    """Expanded DAG of coordinate-indexed events, exact index edges, and allocations."""

    events: tuple[Event, ...]
    edges: tuple[tuple[int, int], ...]
    allocations: tuple[work.Allocation, ...] = ()

    @classmethod
    def from_work(cls, graph: work.Graph) -> EventGraph:
        """Lifts a flat `work.Graph` into an `EventGraph` with empty loop coordinates."""
        events = tuple(Event(origin=item.origin, coord=(), item=item) for item in graph.items)
        by_origin: dict[str, list[int]] = defaultdict(list)
        for index, event in enumerate(events):
            by_origin[event.origin].append(index)
        edge_set: set[tuple[int, int]] = set()
        edges: list[tuple[int, int]] = []
        for edge in graph.edges:
            if edge.source == edge.target:
                continue
            for src_index in by_origin.get(edge.source, ()):
                for dst_index in by_origin.get(edge.target, ()):
                    pair = (src_index, dst_index)
                    if src_index != dst_index and pair not in edge_set:
                        edge_set.add(pair)
                        edges.append(pair)
        return cls(events=events, edges=tuple(edges), allocations=graph.allocations)


def expand(schedule: ScheduleIr, visa: VisaIr, shape: Shape) -> EventGraph:
    """Expands `schedule` at `shape` into an exact coordinate-indexed `EventGraph`."""
    extents = dict(shape.axes)
    events: list[Event] = []
    edge_set: set[tuple[int, int]] = set()
    edges: list[tuple[int, int]] = []
    producers: dict[str, tuple[int, ...]] = {}
    by_origin: dict[str, list[int]] = defaultdict(list)

    def add_edge(src_index: int, dst_index: int) -> None:
        pair = (src_index, dst_index)
        if src_index != dst_index and pair not in edge_set:
            edge_set.add(pair)
            edges.append(pair)

    def walk(steps: tuple[Step, ...], coord: Coord) -> None:
        for step in steps:
            match step:
                case Run():
                    leaves = visa.by_origin(step.named) or visa.by_origin(step.bind)
                    unit = (
                        method_tu(step.method)
                        if (step.tu is not None or step.exec_method is not None)
                        else None
                    )
                    start_index = len(events)
                    for leaf in leaves:
                        item = (
                            replace(leaf, unit=unit)
                            if unit is not None and isinstance(leaf, work.Dpe | work.Ve)
                            else leaf
                        )
                        events.append(Event(origin=step.named, coord=coord, item=item))
                    created = tuple(range(start_index, len(events)))
                    if created:
                        base_origin = leaves[0].origin
                        by_origin[base_origin].extend(created)
                        if step.named != base_origin:
                            by_origin[step.named].extend(created)
                        for operand in step.operands:
                            if (src_indices := producers.get(operand.name)) is not None:
                                for src_index in src_indices:
                                    for dst_index in created:
                                        add_edge(src_index, dst_index)
                        for output in step.all_outputs():
                            producers[output] = created
                case Each():
                    extent = extents.get(step.axis, 1)
                    trips = (
                        (extent + step.tile - 1) // step.tile
                        if step.tile and step.tile > 0
                        else extent
                    )
                    for iteration in range(max(0, trips)):
                        walk(step.body, (*coord, (step.axis, iteration)))
                case Branch():
                    chosen = (
                        step.then_body
                        if extents.get(step.axis, 0) <= step.threshold
                        else step.else_body
                    )
                    walk(chosen, coord)

    walk(schedule.body, ())

    for edge in visa.graph.edges:
        if edge.source == edge.target:
            continue
        src_indices = by_origin.get(edge.source, ())
        dst_indices = by_origin.get(edge.target, ())
        if not src_indices or not dst_indices:
            continue
        src_by_depth: dict[int, list[int]] = defaultdict(list)
        dst_by_depth: dict[int, list[int]] = defaultdict(list)
        for src_index in src_indices:
            src_by_depth[len(events[src_index].coord)].append(src_index)
        for dst_index in dst_indices:
            dst_by_depth[len(events[dst_index].coord)].append(dst_index)
        for src_depth, src_group in src_by_depth.items():
            for dst_depth, dst_group in dst_by_depth.items():
                prefix_len = min(src_depth, dst_depth)
                dst_by_prefix: dict[Coord, list[int]] = defaultdict(list)
                for dst_index in dst_group:
                    dst_by_prefix[events[dst_index].coord[:prefix_len]].append(dst_index)
                for src_index in src_group:
                    prefix = events[src_index].coord[:prefix_len]
                    for dst_index in dst_by_prefix.get(prefix, ()):
                        add_edge(src_index, dst_index)

    return EventGraph(
        events=tuple(events),
        edges=tuple(edges),
        allocations=visa.graph.allocations,
    )


def branch_levels(schedule: ScheduleIr, shape: Shape) -> int:
    """Counts active runtime `Branch` dispatch levels executed at `shape`."""
    extents = dict(shape.axes)

    def walk(steps: tuple[Step, ...]) -> int:
        total = 0
        for step in steps:
            if isinstance(step, Each):
                ext, tile = extents.get(step.axis, 1), step.tile
                trips = (ext + tile - 1) // tile if tile and tile > 0 else ext
                total += max(0, trips) * walk(step.body)
            elif isinstance(step, Branch):
                arm = (
                    step.then_body
                    if extents.get(step.axis, 0) <= step.threshold
                    else step.else_body
                )
                total += 1 + walk(arm)
        return total

    return walk(schedule.body)
