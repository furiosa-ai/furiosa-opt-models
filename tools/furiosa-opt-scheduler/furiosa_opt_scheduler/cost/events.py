from dataclasses import dataclass

from ..ir import OpId, work

__all__ = ["Coord", "Event", "EventGraph"]
Coord = tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Event:
    op_id: OpId | None
    coord: Coord
    item: work.Item
    scopes: tuple[str, ...] = ()
    release: float = 0.0


@dataclass(frozen=True, slots=True)
class EventGraph:
    """Expanded DAG of coordinate-indexed events, exact RAW/WAR edges, and peak memory."""

    events: tuple[Event, ...]
    edges: tuple[tuple[int, int], ...]
    memory: work.Memory = work.Memory()
