"""VISA vector-unit (`VAU`) and cross-chip redistribution wire schemas."""

from __future__ import annotations

import math

from pydantic import Field

from ..schema import InputModel

__all__ = [
    "RawAlias",
    "RawConstInt",
    "RawConstVal",
    "RawLaunchConfig",
    "RawPhi",
    "RawRedistPlacement",
    "RawRedistSource",
    "RawResultRef",
    "RawReturn",
    "RawScalarExpr",
    "RawScalarFromTensor",
    "RawVauArgs",
    "RawVauAxisMeta",
    "RawVauAxisWrap",
    "RawVauNode",
    "RawVauOp",
    "RawVauPackWrap",
    "RawVauShape",
    "RawVauSubShape",
    "RawWriteView",
    "SFU_OPS",
    "is_cross_chip_redist",
]

SFU_OPS = frozenset({
    "Exp", "NegExp", "Sigmoid", "Sqrt", "Rsqrt", "DivF", "Recip", "Log", "Tanh", "Silu",
})  # fmt: skip
VAU_IN_SLICE_LEVELS = frozenset({"InSlice", "Element", "Packet", "Time", "Lane", "TrfMacRows"})
VAU_SLICE_LEVELS = frozenset({"Cluster", "Partitioning", "Slice"})


class RawRedistPlacement(InputModel):
    """Target or source `(chip, cluster)` placement inside a redistribution descriptor."""

    chip: int = 0
    cluster: int = 0


class RawRedistSource(InputModel):
    """One source placement entry of a `TensorDmaSramRedistribute` op."""

    placement: RawRedistPlacement | None = None


def is_cross_chip_redist(sources: tuple[RawRedistSource, ...], chips: int) -> bool:
    """Returns `True` iff any redistribution source crosses chip boundaries."""
    if chips <= 1 or len(sources) < chips:
        return False
    per_chip = max(1, len(sources) // chips)
    return any(
        src.placement is not None and src.placement.chip != idx // per_chip
        for idx, src in enumerate(sources)
    )


class RawVauAxisMeta(InputModel):
    """Axis extent inside a `VAU` packed shape node."""

    size: int = 1


class RawVauAxisWrap(InputModel):
    """Wrapper around one `Axis` entry inside a `VAU` shape."""

    axis: RawVauAxisMeta | None = None


class RawVauSubShape(InputModel):
    """Packed sub-shape inside a `VAU` `Pack` node."""

    axes: tuple[RawVauNode, ...] = ()


class RawVauPackWrap(InputModel):
    """Wrapper around one `Pack` entry inside a `VAU` shape."""

    sub_shape: RawVauSubShape | None = None


class RawVauNode(InputModel):
    """Either an `Axis` or `Pack` shape node inside `ve_args.vau.input_shape`."""

    axis: RawVauAxisWrap | None = Field(default=None, alias="Axis")
    pack: RawVauPackWrap | None = Field(default=None, alias="Pack")

    def size(self) -> int:
        if self.axis is not None and self.axis.axis is not None:
            return max(1, self.axis.axis.size)
        if self.pack is not None and self.pack.sub_shape is not None:
            return math.prod(ax.size() for ax in self.pack.sub_shape.axes)
        return 1


class RawVauShape(InputModel):
    """Level-grouped `VAU` input shape encoding per-slice and active-slice extents."""

    shape: tuple[tuple[str, tuple[RawVauNode, ...]], ...] = ()

    def elements(self) -> tuple[int, int]:
        if not self.shape:
            return (0, 0)
        in_slice, slices = 1, 1
        for level, nodes in self.shape:
            prod = math.prod(node.size() for node in nodes)
            if level in VAU_IN_SLICE_LEVELS:
                in_slice *= prod
            elif level in VAU_SLICE_LEVELS:
                slices *= prod
        return (slices * in_slice, in_slice)


class RawVauOp(InputModel):
    """One scalar/vector ALU or SFU node inside `ve_args.vau`."""

    op: str | InputModel | None = None

    def op_name(self) -> str:
        if isinstance(self.op, str):
            return self.op
        if isinstance(self.op, InputModel) and self.op.model_extra:
            return next(iter(self.op.model_extra))
        return ""


class RawVauArgs(InputModel):
    """Parsed `ve_args.vau` pipeline stages: linear clusters, SFU/dividers, and reductions."""

    input_shape: RawVauShape | None = None
    fp_div: RawVauOp | None = None
    float_cluster: tuple[RawVauOp, ...] = ()
    clip_cluster: tuple[RawVauOp, ...] = ()
    fxp_cluster: tuple[RawVauOp, ...] = ()
    logic_cluster: tuple[RawVauOp, ...] = ()
    local_reduce: RawVauOp | None = None

    def profile(self) -> tuple[int, int, int, int, int]:
        """Returns `(total_ops, slice_ops, sfu_ops, reduce_stages, linear_stages)`."""
        total_ops, slice_ops = self.input_shape.elements() if self.input_shape else (0, 0)
        sfu = int(self.fp_div is not None)
        linear = len(self.clip_cluster) + len(self.fxp_cluster) + len(self.logic_cluster)
        for node in self.float_cluster:
            if node.op_name() in SFU_OPS:
                sfu += 1
            else:
                linear += 1
        red = int(self.local_reduce is not None)
        return (total_ops, slice_ops, sfu, red, max(1, linear))


class RawResultRef(InputModel):
    result: int | None = None


class RawWriteView(InputModel):
    target: int | None = None
    result: int | None = None


class RawAlias(InputModel):
    src: int | None = None
    var: int | None = None


class RawScalarFromTensor(InputModel):
    tensor: int | None = None


class RawReturn(InputModel):
    values: tuple[int, ...] = ()


class RawPhi(InputModel):
    lhs: int | None = None
    rhs1: int | None = None
    rhs2: int | None = None


class RawLaunchConfig(InputModel):
    chip: int = 1


class RawConstInt(InputModel):
    u64: int | None = Field(default=None, alias="U64")
    usize: int | None = Field(default=None, alias="Usize")
    i64: int | None = Field(default=None, alias="I64")
    i32: int | None = Field(default=None, alias="I32")
    u32: int | None = Field(default=None, alias="U32")

    def value(self) -> int | None:
        return next(
            (v for v in (self.u64, self.usize, self.i64, self.i32, self.u32) if v is not None), None
        )


class RawConstVal(InputModel):
    int_val: RawConstInt | int | None = Field(default=None, alias="Int")


class RawScalarExpr(InputModel):
    const: RawConstVal | int | None = Field(default=None, alias="Const")

    def const_int(self) -> int | None:
        if isinstance(self.const, int) or self.const is None:
            return self.const
        val = self.const.int_val
        return val if isinstance(val, int) or val is None else val.value()


for model in (RawVauSubShape, RawVauPackWrap, RawVauNode, RawVauShape):
    model.model_rebuild()
