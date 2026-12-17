"""Physical lower bounds, block duration formulas, and five-engine timeline estimation."""

from __future__ import annotations

from ..ir.work import Engine
from .duration import duration
from .events import (
    FOLD_THRESHOLD,
    Coord,
    Event,
    EventGraph,
    Shape,
    TileScale,
    dm_bytes,
    expand,
    fold_trips,
    parse_op_id,
)
from .floor import Floor, FloorScope, Resource, WorkTotals, floor
from .timeline import Convergence, Timeline, TimelineSpan, branch_levels, estimate, simulate

__all__ = [
    "FOLD_THRESHOLD",
    "Convergence",
    "Coord",
    "Engine",
    "Event",
    "EventGraph",
    "Floor",
    "FloorScope",
    "Resource",
    "Shape",
    "TileScale",
    "Timeline",
    "TimelineSpan",
    "WorkTotals",
    "branch_levels",
    "dm_bytes",
    "duration",
    "estimate",
    "expand",
    "floor",
    "fold_trips",
    "parse_op_id",
    "simulate",
]
