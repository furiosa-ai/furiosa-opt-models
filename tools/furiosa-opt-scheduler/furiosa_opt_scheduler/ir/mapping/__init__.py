"""Mapping algebra and scalar element types mirroring device tensor layouts."""

from __future__ import annotations

from ..scalar import DpePrecision, Scalar
from ..schema import STRICT, StrictModel
from .algebra import coalesced_run, contiguous_run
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
from .syntax import parse, render

__all__ = [
    "STRICT", "At", "Broadcast", "DpePrecision", "Mapping", "MappingDoc", "MappingLeaf",
    "MappingNode", "Modulo", "Padding", "PaddingKind", "Pair", "Resize", "Scalar", "Shift",
    "Stride", "StrictModel", "Symbol", "UnaryMapping", "coalesced_run", "contiguous_run", "parse",
    "render", "size",
]  # fmt: skip
