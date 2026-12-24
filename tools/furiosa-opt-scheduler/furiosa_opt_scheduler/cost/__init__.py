"""Physical lower bounds, block duration formulas, and five-engine timeline estimation."""

from __future__ import annotations

from ..ir.work import Engine
from .duration import duration
from .events import (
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
from .fabric import CycleError, Fabric, estimate_fluid, simulate_fluid
from .floor import Floor, FloorScope, Resource, WorkTotals, floor
from .timeline import Convergence, Timeline, TimelineSpan, branch_levels, estimate, simulate

__all__ = [
    "Convergence",
    "Coord",
    "CycleError",
    "Engine",
    "Event",
    "EventGraph",
    "Fabric",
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
    "estimate_fluid",
    "expand",
    "floor",
    "fold_trips",
    "parse_op_id",
    "simulate",
    "simulate_fluid",
]
