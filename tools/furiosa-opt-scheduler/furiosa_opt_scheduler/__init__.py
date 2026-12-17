"""Top-level namespace for `furiosa-opt-scheduler`."""

from __future__ import annotations

from . import cli, cost, ir, machine, optimization, refine, result, search, space, structures
from .ir.schedule import ScheduleIr, emit_rust
from .ir.visa import VisaIr
from .machine import Duration, Machine
from .search import AxisRange, Envelope, Target, certify, solve

__all__ = [
    "AxisRange",
    "Duration",
    "Envelope",
    "Machine",
    "ScheduleIr",
    "Target",
    "VisaIr",
    "certify",
    "cli",
    "cost",
    "emit_rust",
    "ir",
    "machine",
    "optimization",
    "refine",
    "result",
    "search",
    "solve",
    "space",
    "structures",
]
