"""Neutral solver-free 3-axis `Solution` witness ADTs with executable shared 1D ranks."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from ...ir.schedule.ir import ValueType
from ...ir.schedule.method import ExecMethod

__all__ = [
    "BlockPath",
    "EMPTY_EDGE_STARTS",
    "EMPTY_RANKS",
    "EMPTY_SELECTED_LAYOUTS",
    "EMPTY_SELECTED_METHODS",
    "MethodSol",
    "SequenceSol",
    "ShapeTiming",
    "Solution",
    "TensorSol",
    "TimingLike",
    "WitnessLike",
]

BlockPath = tuple[tuple[int, int], ...]
EMPTY_EDGE_STARTS: PyMapping[int, int] = MappingProxyType({})
EMPTY_RANKS: PyMapping[BlockPath, tuple[int, ...]] = MappingProxyType({})
EMPTY_SELECTED_LAYOUTS: PyMapping[int, ValueType] = MappingProxyType({})
EMPTY_SELECTED_METHODS: PyMapping[int, ExecMethod] = MappingProxyType({})


class TimingLike(Protocol):
    """Structural timing record produced by any backend for one corner shape."""

    @property
    def shape(self) -> int: ...
    @property
    def period(self) -> int: ...
    @property
    def starts(self) -> PyMapping[int, int]: ...
    @property
    def ends(self) -> PyMapping[int, int]: ...
    @property
    def edge_starts(self) -> PyMapping[int, int]: ...


class WitnessLike(Protocol):
    """Structural raw witness returned by a backend before binding typed domain choices."""

    @property
    def tiles(self) -> PyMapping[int, int]: ...
    @property
    def hoists(self) -> PyMapping[int, bool]: ...
    @property
    def shifts(self) -> PyMapping[int, int]: ...
    @property
    def timings(self) -> Sequence[TimingLike]: ...
    @property
    def ranks(self) -> PyMapping[BlockPath, tuple[int, ...]]: ...
    @property
    def edge_ranks(self) -> PyMapping[int, int]: ...
    @property
    def edge_shifts(self) -> PyMapping[int, int]: ...
    @property
    def layouts(self) -> PyMapping[int, int]: ...
    @property
    def edges(self) -> PyMapping[int, int]: ...
    @property
    def methods(self) -> PyMapping[int, int]: ...


@dataclass(frozen=True, slots=True)
class ShapeTiming:
    """Solved integer period, per-operation `[start, end]` ticks, and active edge starts."""

    shape: int
    period: int
    starts: PyMapping[int, int]
    ends: PyMapping[int, int]
    edge_starts: PyMapping[int, int] = field(default_factory=lambda: EMPTY_EDGE_STARTS)


@dataclass(frozen=True, slots=True)
class SequenceSol:
    """Solved sequence decisions: tiles, hoists, shifts, shared ranks, and per-shape timings."""

    tiles: PyMapping[int, int]
    hoists: PyMapping[int, bool]
    shifts: PyMapping[int, int]
    timings: tuple[ShapeTiming, ...]
    ranks: PyMapping[BlockPath, tuple[int, ...]] = field(default_factory=lambda: EMPTY_RANKS)
    edge_ranks: PyMapping[int, int] = field(default_factory=lambda: EMPTY_EDGE_STARTS)
    edge_shifts: PyMapping[int, int] = field(default_factory=lambda: EMPTY_EDGE_STARTS)


@dataclass(frozen=True, slots=True)
class TensorSol:
    """Solved tensor decisions: per-op layout index, active edge plans, and typed bindings."""

    layouts: PyMapping[int, int]
    edges: PyMapping[int, int]
    selected_layouts: PyMapping[int, ValueType] = field(
        default_factory=lambda: EMPTY_SELECTED_LAYOUTS
    )
    selected_edge_methods: PyMapping[int, ExecMethod] = field(
        default_factory=lambda: EMPTY_SELECTED_METHODS
    )
    selected_out_layouts: PyMapping[int, ValueType] = field(
        default_factory=lambda: EMPTY_SELECTED_LAYOUTS
    )


@dataclass(frozen=True, slots=True)
class MethodSol:
    """Solved execution method index and typed binding per operation."""

    methods: PyMapping[int, int]
    selected_methods: PyMapping[int, ExecMethod] = field(
        default_factory=lambda: EMPTY_SELECTED_METHODS
    )


@dataclass(frozen=True, slots=True)
class Solution:
    """Direct 3-axis solution `(sequence, tensor, method)` with zero flat choice indices."""

    sequence: SequenceSol
    tensor: TensorSol
    method: MethodSol
