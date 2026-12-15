"""Thin compatibility re-export of `search.space.transfer`."""

from __future__ import annotations

from ...space.transfer import (
    Storage,
    Transfer,
    TransferKind,
    TransferPlan,
    alternatives,
    derive_transfer,
)

__all__ = ["Storage", "Transfer", "TransferKind", "TransferPlan", "alternatives", "derive_transfer"]
