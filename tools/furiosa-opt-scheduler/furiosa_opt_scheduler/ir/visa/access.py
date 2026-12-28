from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never

from pydantic import AliasChoices, Field, NonNegativeInt, PositiveInt

from ..mapping import At, Broadcast, Pair, Shift, Symbol, UnaryMapping
from ..schema import InputModel, StrictModel

if TYPE_CHECKING:
    from .program_tree import Roots
    from .schema import RawTensorOp, RawVisaShape

__all__ = ["Access", "Indirect", "Layout", "Region", "Views"]


class Region(StrictModel):
    buffer: int | str = Field(validation_alias=AliasChoices("buffer", "tensor"))
    offset: NonNegativeInt = 0
    size: PositiveInt


class Access(InputModel):
    reads: tuple[Region, ...] = ()
    writes: tuple[Region, ...] = ()
    waits: tuple[NonNegativeInt, ...] | None = None
    deps: tuple[NonNegativeInt, ...] | None = None
    after: tuple[NonNegativeInt, ...] | None = None
    waitees: tuple[NonNegativeInt, ...] | None = None

    def order(self) -> tuple[int, ...] | None:
        groups = (self.waits, self.deps, self.after, self.waitees)
        if all(g is None for g in groups):
            return None
        return tuple(i for group in groups if group is not None for i in group)


@dataclass(frozen=True, slots=True)
class Layout:
    stride: int | None = None
    rows: int | None = None

    @classmethod
    def of(cls, shape: RawVisaShape | None, stride: int | None = None) -> Layout:
        mapping = shape.mappings.get("InSlice") if shape else None
        match mapping:
            case Pair(left=outer, right=Pair(left=inner)):
                return cls(stride or inner.allocated(), outer.allocated() * inner.allocated())
            case Pair(left=outer):
                return cls(stride, outer.allocated())
            case Symbol(size=n):
                return cls(stride, n)
            case At() | Broadcast() | Shift() | UnaryMapping() | None:
                return cls(stride)
        assert_never(mapping)


@dataclass(frozen=True, slots=True)
class Indirect:
    table: int
    indices: int
    strides: frozenset[int]
    rows: int | None
    first: int
    last: int | None


@dataclass(slots=True)
class Views:
    layouts: dict[int, Layout] = field(default_factory=dict)

    def record(self, op: RawTensorOp, roots: Roots) -> Indirect | None:
        args, out = op.args, op.output_id()
        shape = op.output_shape or args.output_shape
        if out is not None and shape is not None and shape.region == "Dram":
            layout = Layout.of(shape, args.row_stride)
            self.layouts[out] = layout
            if (target := op.write_view_target()) is not None:
                for root in roots.get(target, (target,)):
                    self.layouts[root] = layout
        if op.table is None or op.indices is None:
            return None
        tables = (*roots.get(op.table, ()), op.table)
        layouts = [self.layouts[t] for t in tables if t in self.layouts]
        layouts.append(Layout.of(args.table_shape, args.row_stride))
        strides = {v.stride for v in layouts if v.stride is not None}
        if args.index_stride is not None:
            strides.add(args.index_stride)
        for key in roots.get(op.indices, (op.indices,)):
            if key in self.layouts and (stride := self.layouts[key].stride) is not None:
                strides.add(stride)
        rows = min((v.rows for v in layouts if v.rows is not None), default=None)
        last = args.index_max
        if last is None and args.table_extent == "Tensor" and isinstance(args.indexed_axis, Symbol):
            last = args.indexed_axis.size - 1
        return Indirect(op.table, op.indices, frozenset(strides), rows, args.index_min, last)
