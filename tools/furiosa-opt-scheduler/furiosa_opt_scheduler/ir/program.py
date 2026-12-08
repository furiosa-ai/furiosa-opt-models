"""Single frozen schedule IR: shapes, cuts, operators, hierarchy, and immutable maps."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeVar

if sys.version_info >= (3, 11):
    from enum import StrEnum as _BaseStrEnum
else:

    class _BaseStrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


StrEnum = _BaseStrEnum

K = TypeVar("K")
V = TypeVar("V")


class SsaError(ValueError):
    """Boundary validation error for vISA, SSA, RLIR, or config inputs."""


class FrozenMapping(Mapping[K, V]):
    """Strictly immutable mapping whose mutation attempts raise TypeError."""

    __slots__ = ("_data", "_hash")

    def __init__(self, data: Mapping[K, V] | None = None) -> None:
        self._data: dict[K, V] = dict(data) if data is not None else {}
        self._hash: int | None = None

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenMapping({self._data!r})"

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(tuple(sorted(self._data.items(), key=lambda kv: repr(kv[0]))))
        return self._hash

    def to_dict(self) -> dict[K, V]:
        return dict(self._data)


class Space(StrEnum):
    HBM = "HBM"
    DM = "DM"
    TRF = "TRF"
    VRF = "VRF"
    UNKNOWN = "UNKNOWN"


class Engine(StrEnum):
    MAIN = "Main"
    DMA = "DMA"
    SUB = "Sub"
    COLLECTIVE = "Collective"
    SYNC = "Sync"


class OpRole(StrEnum):
    PROJ = "proj"
    NORM = "norm"
    ACT = "act"
    ADD = "add"
    VE = "ve"
    ATTEND = "attend"
    WY = "wy"
    QUANT = "quant"
    GATHER = "gather"
    MULTICAST = "multicast"
    PCIE = "pcie"
    SYNC = "sync"
    OTHER = "other"


class FetchTopology(StrEnum):
    NOOP = "noop"
    DIRECT_TU = "direct_tu"
    SLICE_SWITCH = "slice_switch"
    DMA_TRANSFER = "dma_transfer"
    COLLECTIVE = "collective"
    INVALID = "invalid"


def dtype_bytes(dtype: str) -> float:
    low = dtype.lower().strip()
    if low in ("fp4", "f4", "e2m1", "int4", "i4", "u4"):
        return 0.5
    if low in ("fp8", "f8", "e4m3", "e5m2", "int8", "i8", "u8"):
        return 1.0
    if low in ("fp32", "f32", "i32", "u32", "int32"):
        return 4.0
    return 2.0


@dataclass(frozen=True, slots=True)
class AxisCut:
    axis: str
    factor: int
    level: str = "slice"

    def __post_init__(self) -> None:
        if not self.axis or self.factor < 1:
            raise ValueError("AxisCut requires non-empty axis and factor >= 1")
        if self.level not in ("chip", "cluster", "pe", "slice", "in_slice", "time"):
            raise ValueError(f"unknown AxisCut level: {self.level}")


@dataclass(frozen=True, slots=True)
class ShapeTemplate:
    space: Space
    dtype: str = "bf16"
    dims: tuple[tuple[str, int], ...] = ()
    cuts: tuple[AxisCut, ...] = ()
    active_slices: int = 512
    run_bytes: int = 256
    persistent_dm: bool = False
    nbytes_override: int | None = None

    @property
    def nbytes(self) -> int:
        if self.nbytes_override is not None:
            return self.nbytes_override
        elems = 1
        for _, size in self.dims:
            elems *= max(1, size)
        return max(1, math.ceil(elems * dtype_bytes(self.dtype))) if self.dims else 0

    @property
    def chip(self) -> tuple[AxisCut, ...]:
        return tuple(c for c in self.cuts if c.level == "chip")

    def canonical_key(self) -> tuple[Any, ...]:
        return (self.space, self.dtype, self.dims, self.cuts, self.active_slices, self.run_bytes)


@dataclass(frozen=True, slots=True)
class ContractionShape:
    m: int
    k: int
    n: int
    groups: int = 1
    fp8: bool = False
    fp4: bool = False
    fp32: bool = False
    sharded: bool = True

    def __post_init__(self) -> None:
        if min(self.m, self.k, self.n, self.groups) < 1:
            raise ValueError("ContractionShape dimensions must be >= 1")


@dataclass(frozen=True, slots=True)
class TensorSpec:
    vid: int
    name: str
    space: Space
    dtype: str
    axes: FrozenMapping[str, int]
    nbytes: int
    weight_bytes: int = 0
    contraction: ContractionShape | None = None
    macs: int = 0
    restore_elems: int = 0
    fp8: bool = False
    fp4: bool = False
    comm_chips: int | None = None
    sharded: bool | None = None


@dataclass(frozen=True, slots=True)
class Op:
    name: str
    op_type: str
    role: OpRole
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    effectful: bool = False
    shape: ContractionShape | None = None
    attrs: FrozenMapping[str, Any] = field(default_factory=lambda: FrozenMapping())


@dataclass(frozen=True, slots=True)
class Fold:
    name: str
    axis: str
    count: int
    init: tuple[int, ...]
    carry_in: tuple[int, ...]
    carry_out: tuple[int, ...]
    outputs: tuple[int, ...]
    body: tuple[Node, ...]
    max_back_edge_pages: int = 0

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError("Fold count must be >= 1")
        if not (len(self.init) == len(self.carry_in) == len(self.carry_out) == len(self.outputs)):
            raise ValueError("Fold carry arities must match")


@dataclass(frozen=True, slots=True)
class BranchArm:
    name: str
    body: tuple[Node, ...]
    outputs: tuple[int, ...]
    active: bool = True


@dataclass(frozen=True, slots=True)
class Branch:
    name: str
    arms: tuple[BranchArm, ...]
    outputs: tuple[int, ...]
    active_arm: int | None = None

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError("Branch must have at least one arm")


@dataclass(frozen=True, slots=True)
class Window:
    name: str
    depth: int
    prologue: tuple[Node, ...]
    body: tuple[Node, ...]
    epilogue: tuple[Node, ...]
    outputs: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("Window depth must be >= 1")


Node = Op | Fold | Branch | Window


@dataclass(frozen=True, slots=True)
class Program:
    name: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    nodes: tuple[Node, ...]
    tensors: FrozenMapping[int, TensorSpec]
    counts: FrozenMapping[str, int] = field(default_factory=lambda: FrozenMapping())
    source_kind: str = "ssa"
    chips_hint: int = 1

    def all_ops(self) -> tuple[Op, ...]:
        out: list[Op] = []
        _collect_ops(self.nodes, out)
        return tuple(out)

    def has_hierarchy(self) -> bool:
        return any(not isinstance(n, Op) for n in self.nodes)

    def is_rlir_unshaped(self) -> bool:
        return self.source_kind == "rlir" and any(
            op.shape is None and op.attrs.get("from_rlir", False) for op in self.all_ops()
        )


def _collect_ops(nodes: tuple[Node, ...], out: list[Op]) -> None:
    for node in nodes:
        if isinstance(node, Op):
            out.append(node)
        elif isinstance(node, Fold):
            _collect_ops(node.body, out)
        elif isinstance(node, Branch):
            for arm in node.arms:
                _collect_ops(arm.body, out)
        elif isinstance(node, Window):
            _collect_ops(node.prologue, out)
            _collect_ops(node.body, out)
            _collect_ops(node.epilogue, out)
