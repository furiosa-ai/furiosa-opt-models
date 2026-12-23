"""Top-level namespace for `furiosa-opt-scheduler` (solver-free on import)."""

from __future__ import annotations

import importlib
from types import ModuleType

from . import cost, ir, machine, refine, result, search, space, structures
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
    "cost",
    "emit_rust",
    "ir",
    "machine",
    "refine",
    "result",
    "search",
    "solve",
    "space",
    "structures",
]


def __getattr__(name: str) -> ModuleType:
    if name in ("cli", "optimization"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
