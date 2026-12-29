from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, PositiveInt, model_validator

from .algebra import Mask, Monoid, Pricing, Stage
from .plan import Factors, Kind, Layout, Method, Name, Op, Plan, PlanError, Tensor, Undecided
from .scalar import Scalar
from .schema import StrictModel
from .work import MemorySpace

__all__ = [
    "Graph", "Order", "Map", "ZipWith", "Contramap", "Fold", "Scan", "FlatMap", "Monoid", "Stage",
]  # fmt: skip
Order = tuple[Op[Undecided], ...]


class Value(StrictModel):
    id: Name
    axes: tuple[Name, ...] | Factors = Field(min_length=1)
    dtype: Scalar
    memory: Annotated[MemorySpace, BeforeValidator(MemorySpace.coerce)] | None = None
    space: Layout | None = None


class Operation(Pricing):
    id: Name
    inputs: tuple[Name, ...] = Field(min_length=1)
    outputs: tuple[Name, ...] = Field(min_length=1)
    dtype: Scalar


class Vector(Operation):
    # Masks authorize ordered fusion; counts price work. An SFU bit implies at least one use.
    stages: Mask | None = None
    fused: tuple[Name, ...] = ()


class Map(Vector):
    kind: Literal["Map"]
    inputs: tuple[Name, ...] = Field(min_length=1, max_length=1)


class ZipWith(Vector):
    kind: Literal["ZipWith"]
    inputs: tuple[Name, ...] = Field(min_length=2)


class Contramap(Operation):
    kind: Literal["Contramap"]
    mapping: Literal["View", "Transfer", "Transpose", "Window"]
    windows: dict[Name, Name] = Field(default_factory=dict)
    offsets: dict[Name, int] = Field(default_factory=dict)


class Fold(Vector):
    kind: Literal["Fold"]
    monoid: Monoid
    reduce_axes: tuple[Name, ...] = Field(min_length=1)
    product: Literal["mul", "scatter"] | None = None
    methods: tuple[Method, ...] = ()
    weight_dtype: Scalar | None = None


class FlatMap(Operation):
    kind: Literal["FlatMap"]
    mapping: Literal["Route", "Gather"] = "Route"
    inputs: tuple[Name, ...] = Field(min_length=2)


Step = Annotated[Map | ZipWith | Contramap | Fold | FlatMap, Field(discriminator="kind")]


class Scan(StrictModel):
    """Unlike associative Fold, s[t] = step(s[t-1], x[t]) preserves order and emits each state.
    A distinct variant, not a keep flag, lets the step compose without a root repeat."""

    kind: Literal["Scan"]
    id: Name
    count: PositiveInt
    feedback: dict[Name, Name] = Field(min_length=1)
    body: tuple[Step, ...] = Field(min_length=1)
    emit: dict[Name, tuple[Name, ...]] = Field(default_factory=dict)

    @property
    def inputs(self) -> tuple[str, ...]:
        written = {n for op in self.body for n in op.outputs}
        return tuple(dict.fromkeys(n for op in self.body for n in op.inputs if n not in written))

    @property
    def outputs(self) -> tuple[str, ...]:
        used = {n for op in self.body for n in op.inputs}
        return tuple(n for op in self.body for n in op.outputs if n not in used)


Node = Annotated[Step | Scan, Field(discriminator="kind")]


class Graph(StrictModel):
    chips: PositiveInt
    axes: dict[Name, PositiveInt | tuple[PositiveInt, ...]] = Field(min_length=1)
    tensors: tuple[Value, ...] = Field(min_length=1)
    ops: tuple[Node, ...] = Field(min_length=1)

    @property
    def scan(self) -> Scan | None:
        if len(self.ops) == 1 and isinstance(self.ops[0], Scan) and not self.ops[0].emit:
            return self.ops[0]
        return None

    @property
    def steps(self) -> tuple[Step, ...]:
        return tuple(x for op in self.ops for x in (op.body if isinstance(op, Scan) else (op,)))

    @property
    def extents(self) -> Factors:
        return {a: max(n) if isinstance(n, tuple) else n for a, n in self.axes.items()}

    @property
    def runtime(self) -> dict[str, tuple[int, ...]]:
        return {a: n for a, n in self.axes.items() if isinstance(n, tuple)}

    @property
    def carries(self) -> dict[str, dict[str, str]]:
        return {
            op.reduce_axes[0]: {f"{op.id}_seed_{n}": n for n in op.outputs}
            for op in self.steps
            if isinstance(op, Fold) and op.monoid.op == "OnlineSoftmax"
        }

    def expand(self) -> tuple[list[Value], Order]:
        values = {t.id: t for t in self.tensors}
        rows: list[Op[Undecided]] = []
        for node in self.steps:
            kind = Kind.POINTWISE
            axes: tuple[str, ...] = ()
            monoid = None
            offsets: dict[str, int] = {}
            match node:
                case Fold() if node.monoid.op == "OnlineSoftmax":
                    if (len(node.inputs), len(node.outputs), len(node.reduce_axes)) != (2, 3, 1):
                        raise PlanError("online fold requires scores, values and three outputs")
                    if node.methods or node.product:
                        raise PlanError("online fold expands into multiple operations")
                    if not set((*node.inputs, *node.outputs)) <= values.keys():
                        raise PlanError("unknown online operand")
                    scores, data = node.inputs
                    m, norm, o = node.outputs
                    seeds = self.carries[node.reduce_axes[0]]
                    if len(seeds) != 3 or seeds.keys() & values.keys():
                        raise PlanError("ambiguous online state")
                    for seed, target in seeds.items():
                        values[seed] = values[target].model_copy(
                            update={"id": seed, "memory": MemorySpace.DM, "space": None}
                        )
                    sm, sl, so = seeds
                    names = ("decay", "weights", "total", "part")
                    decay, weights, total, part = (f"{node.id}_{n}" for n in names)
                    sources = {decay: m, weights: scores, total: norm, part: o}
                    for name, src in sources.items():
                        if name in values:
                            raise PlanError(f"reserved fold temporary {name}")
                        dtype = node.weight_dtype if name == weights else None
                        v = values[src]
                        values[name] = Value(id=name, axes=v.axes, dtype=dtype or v.dtype)
                    exp = Stage.ALU.then(Stage.SFU)
                    maximum = Stage.REDUCE.then(Stage.CLIP)
                    assert exp and maximum
                    for name, k, args, dst, linear, mask in (
                        ("max", Kind.REDUCE, (scores, sm), m, 1, maximum),
                        ("decay", Kind.POINTWISE, (m, sm), decay, 1, exp),
                        ("exp", Kind.POINTWISE, (scores, m), weights, 1, exp),
                        ("sum", Kind.REDUCE, (weights,), total, 1, Stage.REDUCE),
                        ("normalizer", Kind.POINTWISE, (total, decay, sl), norm, 2, Stage.ALU),
                        ("weighted", Kind.CONTRACT, (weights, data), part, 1, None),
                        ("output", Kind.POINTWISE, (part, decay, so), o, 2, Stage.ALU),
                    ):
                        rows.append(
                            Op[Undecided](
                                id=f"{node.id}_combine_{name}",
                                kind=k,
                                inputs=args,
                                outputs=(dst,),
                                dtype=values[dst].dtype,
                                reduce_axes=() if k == Kind.POINTWISE else node.reduce_axes,
                                linear=linear,
                                stages=mask,
                                sfu=int(bool(mask and mask & Stage.SFU)),
                                monoid=node.monoid,
                                method=None,
                                sequence=None,
                            )
                        )
                    continue
                case Fold():
                    if node.weight_dtype:
                        raise PlanError("weight precision requires an online fold")
                    axes, monoid = node.reduce_axes, node.monoid
                    kind = Kind.CONTRACT if node.product == "mul" else Kind.REDUCE
                    if node.product == "scatter":
                        if len(node.inputs) < 2 or monoid.op != "+":
                            raise PlanError("scatter requires indices and additive reduction")
                        kind = Kind.SCATTER
                    if node.product == "mul" and monoid.op != "+":
                        raise PlanError("contraction requires additive reduction")
                case Contramap():
                    offsets = node.offsets
                    kind = Kind.ROUTE if node.mapping == "Window" else Kind(node.mapping)
                    if (node.mapping == "Window") != bool(node.windows):
                        raise PlanError("window mapping requires storage and view")
                    if not node.windows and len(node.inputs) != 1:
                        raise PlanError("invalid coordinate mapping arity")
                case FlatMap():
                    kind = Kind(node.mapping)
                    if kind == Kind.GATHER and len(node.inputs) != 2:
                        raise PlanError("gather requires a table and indices")
                case Map() | ZipWith():
                    pass
            stages = node.stages if isinstance(node, Vector) else None
            rows.append(
                Op[Undecided](
                    id=node.id,
                    fused=node.fused if isinstance(node, Vector) else (),
                    kind=kind,
                    inputs=node.inputs,
                    outputs=node.outputs,
                    dtype=node.dtype,
                    stages=stages,
                    linear=node.linear,
                    sfu=node.sfu or int(bool(stages and stages & Stage.SFU)),
                    reduce_axes=axes,
                    monoid=monoid,
                    offsets=offsets,
                    windows=node.windows if isinstance(node, Contramap) else {},
                    methods=node.methods if isinstance(node, Fold) else (),
                    method=None,
                    sequence=None,
                )
            )
        return list(values.values()), tuple(rows)

    def orders(self) -> Iterator[Order]:
        ops = tuple(sorted(self.expand()[1], key=lambda o: o.id))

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
        values, ops = self.expand()
        internal = {n for o in ops for n in o.outputs} & {n for o in ops for n in o.inputs}
        tensors = tuple(
            Tensor[Undecided](
                id=t.id,
                axes={a: sizes[a] for a in t.axes},
                dtype=t.dtype,
                memory=t.memory if t.id in internal else t.memory or MemorySpace.HBM,
                space=t.space,
            )
            for t in values
        )
        order = next(self.orders(), None)
        if order is None:
            raise PlanError("cyclic dataflow")
        return Plan[Undecided](chips=self.chips, tensors=tensors, ops=order)

    @model_validator(mode="after")
    def validate_graph(self) -> Self:
        from .dataflow import compose, validate

        if any(isinstance(o, Vector) and o.fused for o in self.steps):
            raise PlanError("fusion is a plan decision")
        if any(isinstance(o, Scan) for o in self.ops) and not self.scan:
            return compose(self)
        validate(self)
        return self
