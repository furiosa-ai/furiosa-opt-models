"""Mapping algebra and scalar element types mirroring device tensor layouts."""

from __future__ import annotations

from ..scalar import DpePrecision, Scalar
from ..schema import STRICT, StrictModel
from .algebra import coalesced_run, contiguous_run
from .factors import (
    Factor,
    FactorKind,
    MoveRule,
    factor_to_mapping,
    factors_to_mapping,
    merge_factors,
    move_factors,
    permute_factors,
    shards,
    split_factor,
    to_factors,
)
from .nodes import (
    At,
    Broadcast,
    Mapping,
    MappingDoc,
    MappingLeaf,
    MappingNode,
    Modulo,
    Padding,
    PaddingKind,
    Pair,
    Resize,
    Shift,
    Stride,
    Symbol,
    UnaryMapping,
    size,
)
from .syntax import parse

__all__ = [
    "STRICT", "At", "Broadcast", "DpePrecision", "Factor", "FactorKind", "Mapping", "MappingDoc",
    "MappingLeaf", "MappingNode", "Modulo", "MoveRule", "Padding", "PaddingKind", "Pair",
    "Resize", "Scalar", "Shift", "Stride", "StrictModel", "Symbol", "UnaryMapping",
    "coalesced_run", "contiguous_run", "factor_to_mapping", "factors_to_mapping", "merge_factors",
    "move_factors", "parse", "permute_factors", "shards", "size", "split_factor", "to_factors",
]  # fmt: skip
