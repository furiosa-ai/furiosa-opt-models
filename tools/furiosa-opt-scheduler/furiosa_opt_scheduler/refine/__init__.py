"""`OpId`-keyed physical conservation diffs and silicon trace comparison."""

from __future__ import annotations

from . import compare, diagnose, diff
from .compare import CompareError, Comparison, OpResidual
from .diagnose import (
    BlameLayer,
    Diagnosis,
    Diagnostic,
    ErrorCode,
    OverlapWitness,
    diagnose_schedule,
    diagnose_trace,
)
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
    "BlameLayer",
    "CodeOverflow",
    "CompareError",
    "Comparison",
    "Diagnostic",
    "Diagnosis",
    "DiffError",
    "ErrorCode",
    "HbmExcess",
    "OpResidual",
    "OverlapWitness",
    "StructuralDiff",
    "TransferChange",
    "compare",
    "diagnose",
    "diagnose_schedule",
    "diagnose_trace",
    "diff",
    "diff_stages",
]
