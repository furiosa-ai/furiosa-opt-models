import json
from math import prod
from pathlib import Path
from typing import NamedTuple

import pytest
from pydantic import JsonValue

from furiosa_opt_scheduler.ir.fusion import variants
from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.mapping import At, Scalar
from furiosa_opt_scheduler.ir.plan import (
    Decided,
    Kind,
    Method,
    Op,
    Partition,
    Plan,
    Tensor,
    Undecided,
)
from furiosa_opt_scheduler.ir.work import MemorySpace, Ve
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.operands import Shard, operand
from furiosa_opt_scheduler.search.space.ports import replicate
from furiosa_opt_scheduler.search.space.tiles import Block, Table
from furiosa_opt_scheduler.search.synthesis import Search


def test_replica_work() -> None:
    axes = dict(M=2048, K=512)
    part = Partition(chip={"M": 2, "_": 2}, cluster={"M": 2}, slice={"M": 256})
    space = Limits(Machine(chips=4)).partition(axes, part)
    assert space
    tensors = [
        dict(id=n, axes=list(axes), dtype="bf16", memory="Dm", space=space.model_dump(mode="json"))
        for n in "xwy"
    ]
    op = dict(id="zip", kind="ZipWith", inputs=["x", "w"], outputs=["y"], dtype="bf16", linear=16)
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=4, axes=axes, tensors=tensors, ops=[op]))
    )
    result = solve(graph)
    assert isinstance(result, Certificate)
    Certificate.model_validate_json(result.model_dump_json()).verify(graph)
    assert result.proof.upper_us >= 2.048
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    (item,) = Table.of(fixed).groups[0][0].rows[0].items
    assert isinstance(item, Ve) and item.slice_ops == 1024 and item.packets == 128


class Operand(NamedTuple):
    axes: str
    slices: dict[str, int]


def join(axes: dict[str, int], operands: dict[str, Operand], order: str, reduced: str) -> Graph:
    """Joins pinned operands into `y`, fusing a reduction over `reduced` when present."""
    limits = Limits(Machine(chips=1))
    tensors: list[dict[str, str | list[str] | dict[str, JsonValue]]] = []
    if reduced:
        tensors.append(dict(id="t", axes=list(axes), dtype="f32"))
    for name, spec in operands.items():
        shape = {a: axes[a] for a in spec.axes}
        space = limits.partition(shape, Partition(slice=spec.slices))
        assert space
        layout = space.model_dump(mode="json")
        tensors.append(dict(id=name, axes=list(shape), memory="Dm", dtype="f32", space=layout))
    add = dict(id="add", kind="ZipWith", inputs=list(order), dtype="f32", stages=1)
    fold = dict(
        id="sum",
        kind="Fold",
        inputs=["t"],
        outputs=["y"],
        dtype="f32",
        stages=4,
        reduce_axes=list(reduced),
        monoid=dict(op="+", identity=0),
    )
    ops = [add | dict(outputs=["t"]), fold] if reduced else [add | dict(outputs=["y"])]
    data = dict(chips=1, axes=axes, tensors=tensors, ops=ops)
    return tuple(variants(Graph.model_validate_json(json.dumps(data))))[-1]


def winner(graph: Graph) -> list[Block]:
    return Search(graph, {}, Limits(Machine(chips=1)), {}).winner(1 << 60)


@pytest.mark.parametrize("order", ["xw", "wx"])
@pytest.mark.parametrize(
    "axes,x,w,y",
    [
        (dict(M=512, K=4096), {"M": 64}, {"K": 256}, {"M": 64}),
        (dict(M=512, B=64, K=128), {"M": 256}, {"K": 64}, {"M": 64}),
        (dict(M=128, B=128, K=128), {"M": 64}, {"K": 64}, {"B": 64}),
        (dict(M=512, K=256), {"M": 64}, {"M": 4, "K": 16}, {"M": 64}),
    ],
)
def test_fused_owners(
    order: str, axes: dict[str, int], x: dict[str, int], w: dict[str, int], y: dict[str, int]
) -> None:
    """A fused reduction checks operands without the reduced axis in either order."""
    names = "".join(axes)
    kept = names.replace("K", "")
    operands = dict(x=Operand("M", x), w=Operand(names, w), y=Operand(kept, y))
    assert not winner(join(axes, operands, order, "K"))


@pytest.mark.parametrize("order", ["xw", "wx"])
@pytest.mark.parametrize(
    "x,w,owners",
    [
        (Operand("MK", {"M": 4, "K": 16}), Operand("ML", {"M": 4, "L": 16}), None),
        (Operand("MK", {"M": 8, "K": 8}), Operand("ML", {"M": 8, "L": 8}), None),
        (Operand("MK", {"K": 16, "_": 16}), Operand("ML", {"_": 16, "L": 16}), None),
        (Operand("MK", {"K": 8, "_": 8}), Operand("ML", {"_": 8, "L": 8}), 64),
        (Operand("MKL", {"K": 8, "L": 8}), Operand("MK", {"K": 8, "_": 8}), 64),
        (Operand("MK", {"M": 4, "K": 16}), Operand("ML", {"M": 4, "_": 16}), 16),
    ],
)
def test_joint_owners(order: str, x: Operand, w: Operand, owners: int | None) -> None:
    """Axes on separate slice positions multiply owners; axes on one position collide."""
    operands = dict(x=x, w=w, y=Operand("M", {"M": 64}))
    graph = join(dict(M=512, K=64, L=64), operands, order, "KL")
    if owners is None:
        assert not winner(graph)
        return
    result = solve(graph)
    assert isinstance(result, Certificate)
    Certificate.model_validate_json(result.model_dump_json()).verify(graph)
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    (item,) = Table.of(fixed).groups[0][0].rows[0].items
    assert isinstance(item, Ve) and item.owners == item.dwell == owners


@pytest.mark.parametrize("order", ["xw", "wx"])
@pytest.mark.parametrize(
    "x,w,legal",
    [
        ({"M": 256}, {"M": 64}, False),
        ({"M": 64}, {"B": 64}, False),
        ({"_": 64}, {"M": 256}, False),
        ({"M": 16, "_": 4}, {"B": 4, "M": 16}, False),
        ({"_": 4, "M": 16}, {"B": 4, "M": 16}, True),
        ({"_": 64}, {"B": 64}, True),
        ({"M": 64}, {"M": 64}, True),
    ],
)
def test_broadcast_slices(order: str, x: dict[str, int], w: dict[str, int], legal: bool) -> None:
    """A broadcast operand must hold the coordinates that each result slice stores."""
    operands = dict(x=Operand("M", x), w=Operand("MB", w), y=Operand("MB", w))
    assert bool(winner(join(dict(M=512, B=64), operands, order, ""))) == legal


def test_replica_positions() -> None:
    """Replicas stay at the slice positions of the axes that an operand lacks."""
    parts = replicate(dict(M=4, B=2, C=4, K=8), "MK")
    assert parts and list(parts.items()) == [("M", 4), ("_", 8), ("K", 8)]
    assert replicate(dict(B=2, M=4, C=4), "M") is None


def test_replicated_floor() -> None:
    """Chip replicas repeat array work instead of sharing it."""
    axes = dict(M=2048, K=512, N=512)
    limits = Limits(Machine(chips=4))
    chip = {"M": 2, "_": 2}
    parts = dict(
        x=Partition(chip=chip, slice={"M": 256}),
        w=Partition(slice={"_": 256}),
        y=Partition(chip=chip, slice={"M": 256}),
    )
    tensors: list[Tensor[Decided]] = []
    for (name, part), names in zip(parts.items(), ("MK", "KN", "MN"), strict=True):
        shape = {a: axes[a] for a in names}
        space = limits.partition(shape, part)
        assert space
        tensors.append(
            Tensor[Decided](
                id=name, axes=shape, dtype=Scalar.BF16, memory=MemorySpace.DM, space=space
            )
        )
    dot = Op[Decided](
        id="dot",
        kind=Kind.CONTRACT,
        inputs=("x", "w"),
        outputs=("y",),
        reduce_axes=("K",),
        dtype=Scalar.BF16,
        method=Method.MAIN,
        sequence=At(index=0),
    )
    plan = Plan[Decided](chips=4, tensors=tuple(tensors), ops=(dot,))
    assert Certificate.array_floor(plan) == pytest.approx(2.048)


def contract(x: Operand, w: Operand, y: Operand, order: str = "xw") -> Graph:
    """Multiplies pinned operands into `y`, reducing the axes that `y` lacks."""
    axes = dict(M=256, H=1024, F=256)
    limits = Limits(Machine(chips=1))
    tensors: list[dict[str, str | list[str] | dict[str, JsonValue]]] = []
    for name, spec, dtype in (("x", x, "f8e4m3"), ("w", w, "f8e4m3"), ("y", y, "bf16")):
        shape = {a: axes[a] for a in spec.axes}
        space = limits.partition(shape, Partition(cluster={"_": 2}, slice=spec.slices))
        assert space
        layout = space.model_dump(mode="json")
        tensors.append(dict(id=name, axes=list(shape), memory="Dm", dtype=dtype, space=layout))
    dot = dict(
        id="dot",
        kind="Fold",
        product="mul",
        inputs=list(order),
        outputs=["y"],
        dtype="bf16",
        reduce_axes=sorted({*x.axes, *w.axes} - {*y.axes}),
        monoid=dict(op="+", identity=0),
    )
    data = dict(chips=1, axes=axes, tensors=tensors, ops=[dot])
    return Graph.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("order", ["xw", "wx"])
@pytest.mark.parametrize(
    "x,w,y,legal",
    [
        ({"M": 32, "H": 8}, {"F": 256}, {"M": 32, "F": 8}, False),
        ({"M": 32, "H": 8}, {"F": 32, "H": 8}, {"F": 32, "M": 8}, False),
        ({"H": 64, "M": 4}, {"H": 64, "_": 4}, {"M": 4, "F": 64}, False),
        ({"M": 4, "H": 64}, {"_": 4, "H": 64}, {"F": 256}, False),
        ({"_": 32, "H": 8}, {"F": 32, "H": 8}, {"M": 256}, False),
        ({"_": 256}, {"_": 256}, {"F": 256}, False),
        ({"_": 32, "H": 8}, {"F": 32, "H": 8}, {"F": 32, "M": 8}, True),
        ({"_": 4, "H": 64}, {"F": 4, "H": 64}, {"F": 256}, True),
        ({"M": 4, "H": 64}, {"_": 4, "H": 64}, {"M": 4, "F": 64}, True),
        ({"M": 256}, {"_": 256}, {"M": 256}, True),
    ],
)
def test_contraction_slices(
    order: str, x: dict[str, int], w: dict[str, int], y: dict[str, int], legal: bool
) -> None:
    """Operands meet on every slice, reduce inside one PE and divide only the reduced slices."""
    graph = contract(Operand("MH", x), Operand("HF", w), Operand("MF", y), order)
    assert bool(winner(graph)) == legal
    if legal:
        result = solve(graph)
        assert isinstance(result, Certificate)
        Certificate.model_validate_json(result.model_dump_json()).verify(graph)


@pytest.mark.parametrize(
    "x,y,legal",
    [
        ({"K": 64, "M": 4}, {"M": 256}, False),
        ({"M": 4, "K": 64}, {"M": 256}, True),
        ({"M": 4, "K": 64}, {"M": 64}, False),
    ],
)
def test_reduction_span(x: dict[str, int], y: dict[str, int], legal: bool) -> None:
    """A reduction joins the consecutive slices of one PE, and rows keep their PE."""
    axes = dict(M=2048, K=256)
    limits = Limits(Machine(chips=1))
    tensors: list[dict[str, str | list[str] | dict[str, JsonValue]]] = []
    for name, names, part in (("x", "MK", x), ("y", "M", y)):
        space = limits.partition({a: axes[a] for a in names}, Partition(slice=part))
        assert space
        layout = space.model_dump(mode="json")
        tensors.append(dict(id=name, axes=list(names), memory="Dm", dtype="f32", space=layout))
    fold = dict(
        id="sum",
        kind="Fold",
        inputs=["x"],
        outputs=["y"],
        dtype="f32",
        reduce_axes=["K"],
        monoid=dict(op="+", identity=0),
    )
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=axes, tensors=tensors, ops=[fold]))
    )
    assert bool(winner(graph)) == legal
    if legal:
        result = solve(graph)
        assert isinstance(result, Certificate)
        Certificate.model_validate_json(result.model_dump_json()).verify(graph)


@pytest.mark.parametrize("name", ["attention", "mlp"])
def test_chain_slices(name: str) -> None:
    """Every slice pair of a solved chain forms each product once and reduces it in one PE."""
    graph = Graph.model_validate_json(Path(__file__).with_name(f"{name}.json").read_bytes())
    result = solve(graph)
    assert isinstance(result, Certificate)
    plan = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    rows = [r for group in Table.of(plan).groups for r in group[0].rows]
    limits = Limits(Machine(chips=1))
    checked = 0
    for row in rows:
        if row.op.kind != Kind.CONTRACT:
            continue
        checked += 1
        out = row.outputs[0]
        places = [operand(row.op, p, out, limits) for p in row.inputs]
        shards = [Shard.of(p) for p in places if p]
        assert len(shards) == 2
        reduced = {d for s in shards for d in s.slice if d.axis in row.op.reduce_axes}
        assert all(d.stop <= 64 for d in reduced)
        seen: set[tuple[tuple[str, int, int], ...]] = set()
        extents: dict[tuple[str, int], int] = {}
        for index in range(256):
            held: dict[tuple[str, int], int] = {}
            for d in (d for s in shards for d in s.slice):
                key, value = (d.axis, d.stride), index // d.start % (d.stop // d.start)
                assert held.setdefault(key, value) == value
                extents[key] = d.stop // d.start
            seen.add(tuple(sorted((*k, v) for k, v in held.items())))
        assert len(seen) == prod(extents.values())
    assert checked >= 2
