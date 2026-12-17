"""Axis 1 (`Sequence`) unified dispatcher over all 10 sequence rewrite primitives."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ....machine import Machine
from ....result import Result
from ..ir import ScheduleIr, Violation
from .sequence_fuse import Fuse, Hoist, Reorder, apply_fuse, apply_hoist, apply_reorder
from .sequence_nest import (
    Elide,
    Fission,
    Interchange,
    apply_elide,
    apply_fission,
    apply_interchange,
)
from .sequence_pipe import CaseSplit, Shift, apply_case_split, apply_shift
from .sequence_tile import Split, Tile, apply_split, apply_tile

__all__ = [
    "CaseSplit",
    "Elide",
    "Fission",
    "Fuse",
    "Hoist",
    "Interchange",
    "Reorder",
    "SequenceRewrite",
    "Shift",
    "Split",
    "Tile",
    "apply_sequence",
]

SequenceRewrite = (
    Tile | Split | Fuse | Fission | Interchange | Elide | Reorder | Hoist | Shift | CaseSplit
)


def apply_sequence(
    ir: ScheduleIr,
    rule: SequenceRewrite,
    target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[ScheduleIr, Violation]:
    """Applies one Axis-1 `SequenceRewrite` exhaustively to `ir`."""
    match rule:
        case Tile():
            return apply_tile(ir, rule, target, bounds)
        case Split():
            return apply_split(ir, rule)
        case Fuse():
            return apply_fuse(ir, rule)
        case Fission():
            return apply_fission(ir, rule)
        case Interchange():
            return apply_interchange(ir, rule)
        case Elide():
            return apply_elide(ir, rule, bounds)
        case Reorder():
            return apply_reorder(ir, rule)
        case Hoist():
            return apply_hoist(ir, rule)
        case Shift():
            return apply_shift(ir, rule)
        case CaseSplit():
            return apply_case_split(ir, rule)
