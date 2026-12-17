"""`OpId`-keyed physical conservation diffs and silicon trace comparison."""

from __future__ import annotations

from . import compare, diff
from .compare import CompareError, Comparison, OpResidual
from .diff import (
    BarrierExcess,
    CodeOverflow,
    DiffError,
    HbmExcess,
    StructuralDiff,
    TransferChange,
    diff_stages,
)

__all__ = [
    "BarrierExcess",
    "CodeOverflow",
    "CompareError",
    "Comparison",
    "DiffError",
    "HbmExcess",
    "OpResidual",
    "StructuralDiff",
    "TransferChange",
    "compare",
    "diff",
    "diff_stages",
]
