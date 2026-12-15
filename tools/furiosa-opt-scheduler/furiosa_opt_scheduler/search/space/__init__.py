"""Application search-space layer built on root `Space[T, Proof]` and `Proof` monoid."""

from __future__ import annotations

from ...space import Space
from . import dominance, ops, proof, switch, transfer
from .proof import (
    Bounded,
    Dominated,
    FoldResult,
    Funnel,
    HasLive,
    Infeasible,
    Invalid,
    Nogood,
    Proof,
    Pruned,
    Solved,
    StepOutcome,
)
from .transfer import Storage, Transfer, TransferKind, TransferPlan, alternatives, derive_transfer

__all__ = [
    "Bounded", "Dominated", "FoldResult", "Funnel", "HasLive", "Infeasible", "Invalid",
    "Nogood", "Proof", "Pruned", "Solved", "Space", "StepOutcome", "Storage", "Transfer",
    "TransferKind", "TransferPlan", "alternatives", "derive_transfer", "dominance",
    "ops", "proof", "switch", "transfer",
]  # fmt: skip
