from __future__ import annotations

from collections.abc import Iterator
from typing import Self

from pydantic import Field, PositiveInt, model_validator

from .plan import Factors, Kind, Layout, Name, Op, Plan, PlanError, Tensor, Undecided
from .scalar import Scalar
from .schema import StrictModel
from .work import MemorySpace

__all__ = ["Graph", "Order", "Scan"]
Order = tuple[Op[Undecided], ...]


class Scan(StrictModel):
    """A fold over consecutive segments, with seed -> update edges between segments."""

    extent: PositiveInt
    state: dict[Name, Name] = Field(min_length=1)


class Value(StrictModel):
    id: Name
    axes: tuple[Name, ...] | Factors = Field(min_length=1)
    dtype: Scalar
    memory: MemorySpace | None = None
    space: Layout | None = None


class Node(StrictModel):
    id: Name
    kind: Kind
    inputs: tuple[Name, ...] = Field(min_length=1)
    outputs: tuple[Name, ...] = Field(min_length=1)
    reduce_axes: tuple[Name, ...] = ()
    dtype: Scalar
    linear: PositiveInt = 1
    sfu: int = Field(default=0, ge=0)


class Graph(StrictModel):
    chips: PositiveInt
    axes: dict[Name, PositiveInt | tuple[PositiveInt, ...] | Scan] = Field(min_length=1)
    tensors: tuple[Value, ...] = Field(min_length=1)
    ops: tuple[Node, ...] = Field(min_length=1)

    @property
    def extents(self) -> Factors:
        return {
            a: max(n) if isinstance(n, tuple) else n.extent if isinstance(n, Scan) else n
            for a, n in self.axes.items()
        }

    @property
    def runtime(self) -> dict[str, tuple[int, ...]]:
        return {a: n for a, n in self.axes.items() if isinstance(n, tuple)}

    @property
    def scans(self) -> dict[str, Scan]:
        return {a: n for a, n in self.axes.items() if isinstance(n, Scan)}

    def orders(self) -> Iterator[Order]:
        nodes = sorted(self.ops, key=lambda o: o.id)
        ops = tuple(Op[Undecided](**o.model_dump(), method=None, sequence=None) for o in nodes)

        def visit(rest: Order) -> Iterator[Order]:
            if not rest:
                yield ()
                return
            pending = {n for o in rest for n in o.outputs}
            for i, op in enumerate(rest):
                if pending.isdisjoint(op.inputs):
                    for tail in visit(rest[:i] + rest[i + 1 :]):
                        yield (op, *tail)

        yield from visit(ops)

    def bind(self, point: Factors) -> Plan[Undecided]:
        sizes = self.extents | point
        internal = {n for o in self.ops for n in o.outputs} & {
            n for o in self.ops for n in o.inputs
        }
        tensors = tuple(
            Tensor[Undecided](
                id=t.id,
                axes={a: sizes[a] for a in t.axes},
                dtype=t.dtype,
                memory=t.memory if t.id in internal else t.memory or MemorySpace.HBM,
                space=t.space,
            )
            for t in self.tensors
        )
        order = next(self.orders(), None)
        if order is None:
            raise PlanError("cyclic dataflow")
        return Plan[Undecided](chips=self.chips, tensors=tensors, ops=order)

    @model_validator(mode="after")
    def validate_graph(self) -> Self:
        if len(self.runtime) > 1 or any(
            not sizes or tuple(sorted(set(sizes))) != sizes for sizes in self.runtime.values()
        ):
            raise PlanError("expected one strictly increasing runtime axis")
        if {a for t in self.tensors for a in t.axes} != self.axes.keys() or "_" in self.axes:
            raise PlanError("unknown, reserved or unused axis")
        sizes = self.extents
        inputs = {n for op in self.ops for n in op.inputs}
        written = {n for op in self.ops for n in op.outputs}
        for t in self.tensors:
            if len(set(t.axes)) != len(t.axes) or (
                isinstance(t.axes, dict) and any(sizes[a] != n for a, n in t.axes.items())
            ):
                raise PlanError(f"{t.id}: inconsistent tensor axes")
            if t.id in written & inputs and (t.memory or t.space):
                raise PlanError(f"{t.id}: intermediate placement must be undecided")
        tensors = {t.id: t for t in self.bind({}).tensors}
        for op in self.ops:
            axes = {a for n in op.inputs for a in tensors[n].axes} - set(op.reduce_axes)
            if op.kind not in (Kind.INDEX, Kind.VIEW) and any(
                tensors[n].axes.keys() != axes for n in op.outputs
            ):
                raise PlanError(f"{op.id}: incompatible output axes")
            if op.kind == Kind.CONTRACT and len(op.inputs) != 2:
                raise PlanError(f"{op.id}: expected two contraction inputs")
        for axis, scan in self.scans.items():
            if not any(axis in op.reduce_axes for op in self.ops):
                raise PlanError(f"{axis}: scan requires a reduction")
            for seed, update in scan.state.items():
                if seed not in inputs - written or update not in written:
                    raise PlanError(f"{axis}: unknown seed or update")
                a, b = tensors[seed], tensors[update]
                if axis in a.axes or a.axes != b.axes or a.dtype != b.dtype:
                    raise PlanError(f"{axis}: incompatible state")
        return self
