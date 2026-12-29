from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from ..ir import OpId, work
from ..ir.visa.program_tree import ProgCmd
from ..result import Err, Ok, Result

__all__ = ["Coord", "Event", "EventGraph"]
Coord = tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Event:
    op_id: OpId | None
    coord: Coord
    item: work.Item
    scopes: tuple[str, ...] = ()
    release: float = 0.0
    command: ProgCmd | None = None
    inputs: tuple[int, ...] = ()
    outputs: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class EventGraph:
    """Expanded DAG of coordinate-indexed events, exact RAW/WAR edges, and peak memory."""

    events: tuple[Event, ...]
    edges: tuple[tuple[int, int], ...]
    memory: work.Memory = work.Memory()

    def check_acyclic(self) -> Result[EventGraph, str]:
        order = TopologicalSorter[int]()
        for src, dst in self.edges:
            order.add(dst, src)
        try:
            order.prepare()
        except CycleError:
            return Err("cycle in EventGraph")
        return Ok(self)
