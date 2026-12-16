"""Application search-space layer built on root `Space[T, Proof]` and `Proof` monoid."""

from __future__ import annotations

from ...space import Space
from . import dominance, layout_space, ops, proof, switch, transfer
from .layout_space import (
    LayoutSpec,
    TensorLayoutChoice,
    scored_slice_layouts,
    slice_factor_space,
)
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
    "LayoutSpec", "Nogood", "Proof", "Pruned", "Solved", "Space", "StepOutcome",
    "Storage", "TensorLayoutChoice", "Transfer", "TransferKind", "TransferPlan",
    "alternatives", "derive_transfer", "dominance", "layout_space", "ops", "proof",
    "scored_slice_layouts", "slice_factor_space", "switch", "transfer",
]  # fmt: skip
