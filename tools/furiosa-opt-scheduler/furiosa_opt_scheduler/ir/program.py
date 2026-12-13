"""Single frozen schedule IR: shapes, cuts, operators, hierarchy, and immutable maps."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class SsaError(ValueError):
    """Boundary validation error for vISA, SSA, RLIR, or config inputs."""


class FrozenMapping(Mapping[K, V]):
    __slots__ = ("entries", "cached_hash")

    def __init__(self, data: Mapping[K, V] | None = None) -> None:
        self.entries: dict[K, V] = dict(data) if data is not None else {}
        self.cached_hash: int | None = None

    def __getitem__(self, key: K) -> V:
        return self.entries[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return f"FrozenMapping({self.entries!r})"

    def __hash__(self) -> int:
        if self.cached_hash is None:
            self.cached_hash = hash(tuple(sorted(self.entries.items(), key=lambda kv: repr(kv[0]))))
        return self.cached_hash

    def to_dict(self) -> dict[K, V]:
        return dict(self.entries)


class Space(StrEnum):
    HBM, DM, TRF, VRF, UNKNOWN = "HBM", "DM", "TRF", "VRF", "UNKNOWN"


class Engine(StrEnum):
    MAIN, DMA, SUB, COLLECTIVE, SYNC = "Main", "DMA", "Sub", "Collective", "Sync"


class OpRole(StrEnum):
    PROJ, NORM, ACT, ADD, VE = "proj", "norm", "act", "add", "ve"
    ATTEND, WY, QUANT, GATHER = "attend", "wy", "quant", "gather"
    MULTICAST, PCIE, SYNC, OTHER = "multicast", "pcie", "sync", "other"


class FetchTopology(StrEnum):
    NOOP, DIRECT_TU, SLICE_SWITCH = "noop", "direct_tu", "slice_switch"
    DMA_TRANSFER, COLLECTIVE, INVALID = "dma_transfer", "collective", "invalid"


def dtype_bytes(dtype: str) -> float:
    low = dtype.lower().strip()
    if low in ("fp4", "f4", "e2m1", "f4e2m1", "nvfp4", "float4", "int4", "i4", "u4"):
        return 0.5
    if low in ("fp8", "f8", "e4m3", "e5m2", "f8e4m3", "f8e5m2", "float8", "int8", "i8", "u8"):
        return 1.0
    return 4.0 if low in ("fp32", "f32", "i32", "u32", "int32") else 2.0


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
class ShapeKey:
    space: Space
    dtype: str
    dims: tuple[tuple[str, int], ...]
    cuts: tuple[AxisCut, ...]
    active_slices: int
    run_bytes: int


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
        if not self.dims:
            return 0
        prod = math.prod(max(1, s) for _, s in self.dims) * dtype_bytes(self.dtype)
        return max(1, math.ceil(prod))

    @property
    def chip(self) -> tuple[AxisCut, ...]:
        return tuple(c for c in self.cuts if c.level == "chip")

    def canonical_key(self) -> ShapeKey:
        oid = id(self)
        if (hit := SHAPE_KEY_CACHE.get(oid)) is not None and hit[0] is self:
            return hit[1]
        res = ShapeKey(
            self.space, self.dtype, self.dims, self.cuts, self.active_slices, self.run_bytes
        )
        if len(SHAPE_KEY_CACHE) > 200_000:
            SHAPE_KEY_CACHE.clear()
        SHAPE_KEY_CACHE[oid] = (self, res)
        return res


SHAPE_KEY_CACHE: dict[int, Any] = {}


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
    dynamic_bound: bool = False

    def __post_init__(self) -> None:
        lens = {len(self.init), len(self.carry_in), len(self.carry_out), len(self.outputs)}
        if self.count < 0 or len(lens) != 1:
            raise ValueError("invalid Fold count or carry arity")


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
    attrs: Mapping[str, Any] = field(default_factory=lambda: FrozenMapping())

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError("Branch must have at least one arm")
        if not isinstance(self.attrs, FrozenMapping):
            object.__setattr__(self, "attrs", FrozenMapping(self.attrs))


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


def child_blocks(node: Node, *, active_only: bool = False) -> tuple[tuple[Node, ...], ...]:
    if isinstance(node, Fold):
        return (node.body,)
    if isinstance(node, Branch):
        arms = (node.arms[node.active_arm or 0],) if active_only else node.arms
        return tuple(a.body for a in arms if not active_only or a.active)
    if isinstance(node, Window):
        return (node.prologue, node.body, node.epilogue)
    return ()


def collect_ops(nodes: Sequence[Node], *, active_only: bool = False) -> tuple[Op, ...]:
    out: list[Op] = []
    for n in nodes:
        if isinstance(n, Op):
            out.append(n)
        else:
            for blk in child_blocks(n, active_only=active_only):
                out.extend(collect_ops(blk, active_only=active_only))
    return tuple(out)


def collect_op_runs(nodes: Sequence[Node]) -> tuple[tuple[Op, ...], ...]:
    runs: list[tuple[Op, ...]] = []
    cur: list[Op] = []
    for n in nodes:
        if isinstance(n, Op):
            cur.append(n)
            continue
        if cur:
            runs.append(tuple(cur))
            cur.clear()
        for blk in child_blocks(n):
            runs.extend(collect_op_runs(blk))
    if cur:
        runs.append(tuple(cur))
    return tuple(runs)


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
        return collect_ops(self.nodes)

    def active_ops(self) -> tuple[Op, ...]:
        return collect_ops(self.nodes, active_only=True)

    def op_runs(self) -> tuple[tuple[Op, ...], ...]:
        return collect_op_runs(self.nodes)

    def has_hierarchy(self) -> bool:
        return any(not isinstance(n, Op) for n in self.nodes)

    def contains_branch(self) -> bool:
        stack = list(self.nodes)
        while stack:
            n = stack.pop()
            if isinstance(n, Branch):
                return True
            for blk in child_blocks(n):
                stack.extend(blk)
        return False

    def is_rlir_unshaped(self) -> bool:
        return self.source_kind == "rlir" and any(
            op.shape is None and op.attrs.get("from_rlir", False) for op in self.all_ops()
        )
