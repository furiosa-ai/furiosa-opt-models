"""VISA vector-unit (`VAU`) and cross-chip redistribution wire schemas."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field

from ..schema import InputModel
from .control import RawExpr, RawIntConst, RawTile
from .scalars import (
    RawOtherStmt,
    RawPhi,
    RawReturn,
    RawScalarExpr,
    RawScalarFromTensor,
    RawScalarLoad,
    RawScalarPhi,
)

__all__ = [
    "RawAlias",
    "RawExpr",
    "RawForBound",
    "RawIntConst",
    "RawLaunchConfig",
    "RawOtherStmt",
    "RawOutputSpec",
    "RawPhi",
    "RawRedistPlacement",
    "RawRedistSource",
    "RawResultRef",
    "RawReturn",
    "RawScalarExpr",
    "RawScalarFromTensor",
    "RawScalarLoad",
    "RawScalarPhi",
    "RawTile",
    "RawVauArgs",
    "RawVauAxisMeta",
    "RawVauAxisWrap",
    "RawVauLabel",
    "RawVauLabelStride",
    "RawVauNode",
    "RawVauOp",
    "RawVauPackWrap",
    "RawVauShape",
    "RawVauSubShape",
    "RawVauTag",
    "RawWriteView",
    "SFU_OPS",
    "crosses_chip",
    "crosses_cluster",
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


def crosses_chip(sources: tuple[RawRedistSource, ...], chips: int) -> bool:
    """Returns `True` iff any redistribution source crosses chip boundaries."""
    if chips <= 1 or len(sources) < chips:
        return False
    per_chip = max(1, len(sources) // chips)
    return any(
        src.placement is not None and src.placement.chip != idx // per_chip
        for idx, src in enumerate(sources)
    )


def crosses_cluster(sources: tuple[RawRedistSource, ...], chips: int) -> bool:
    """Returns `True` iff any redistribution source crosses cluster boundaries within a chip."""
    if len(sources) < 2:
        return False
    per_chip = max(1, len(sources) // max(1, chips))
    if per_chip <= 1:
        return False
    return any(
        src.placement is not None and src.placement.cluster != idx % per_chip
        for idx, src in enumerate(sources)
    )


class RawVauLabel(InputModel):
    inner: str = ""


class RawVauLabelStride(InputModel):
    label: RawVauLabel | None = None


class RawVauTag(InputModel):
    label_stride: RawVauLabelStride | None = Field(default=None, alias="LabelStride")


class RawVauAxisMeta(InputModel):
    """Axis extent inside a `VAU` packed shape node."""

    size: int = 1
    tag: RawVauTag | str | None = None

    def label(self) -> str:
        if isinstance(self.tag, RawVauTag) and (ls := self.tag.label_stride) and ls.label:
            return ls.label.inner
        return self.tag if isinstance(self.tag, str) else ""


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

    def labeled_axes(self) -> tuple[tuple[str, int], ...]:
        if self.axis is not None and self.axis.axis is not None:
            return ((self.axis.axis.label(), max(1, self.axis.axis.size)),)
        if self.pack is not None and self.pack.sub_shape is not None:
            return tuple(pair for ax in self.pack.sub_shape.axes for pair in ax.labeled_axes())
        return ()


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

    def in_slice_axes(self) -> tuple[tuple[str, int], ...]:
        levels = VAU_IN_SLICE_LEVELS | {"Access"}
        return tuple(
            pair
            for level, nodes in self.shape
            if level in levels
            for node in nodes
            for pair in node.labeled_axes()
        )


class RawVauOp(InputModel):
    """One scalar/vector ALU or SFU node inside `ve_args.vau`."""

    op: str | InputModel | None = None
    reduce_axes: tuple[RawVauLabel, ...] = ()

    def op_name(self) -> str:
        if isinstance(self.op, str):
            return self.op
        if isinstance(self.op, InputModel) and self.op.model_extra:
            return next(iter(self.op.model_extra))
        return ""

    def reduce_labels(self) -> frozenset[str]:
        return frozenset(ax.inner for ax in self.reduce_axes if ax.inner)


class RawVauArgs(InputModel):
    """Parsed `ve_args.vau` pipeline stages: linear clusters, SFU/dividers, and reductions."""

    input_shape: RawVauShape | None = None
    input_element_type: str = ""
    split_layer: str | None = None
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


class RawOutputSpec(InputModel):
    fresh: int | RawResultRef | None = Field(default=None, alias="Fresh")
    write_view: RawWriteView | None = Field(default=None, alias="WriteView")
    var: int | None = None

    def output_id(self) -> int | None:
        if isinstance(self.fresh, int):
            return self.fresh
        if self.fresh is not None:
            return self.fresh.result
        if self.write_view is not None:
            return self.write_view.result
        return self.var

    def write_view_target(self) -> int | None:
        return self.write_view.target if self.write_view is not None else None


RawForBound = RawExpr


class RawAlias(InputModel):
    kind: Literal["Alias", "AliasMut"] = "Alias"
    src: int | None = None
    var: int | None = None
    tiles: tuple[RawTile, ...] = ()


class RawLaunchConfig(InputModel):
    chip: int = 1


for model in (RawVauSubShape, RawVauPackWrap, RawVauNode, RawVauShape):
    model.model_rebuild()
