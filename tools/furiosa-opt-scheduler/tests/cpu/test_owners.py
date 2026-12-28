import json

import pytest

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
from furiosa_opt_scheduler.search.space.tiles import Table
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


@pytest.mark.parametrize("order", ["xw", "wx"])
def test_fused_owners(order: str) -> None:
    axes = dict(M=512, K=4096)
    limits = Limits(Machine(chips=1))
    x = limits.partition(dict(M=512), Partition(slice={"M": 64}))
    w = limits.partition(axes, Partition(slice={"K": 256}))
    assert x and w
    tensors = [
        dict(
            id=n,
            axes=list(axes) if n == "w" else ["M"],
            memory="Dm",
            dtype="f32",
            space=(w if n == "w" else x).model_dump(mode="json"),
        )
        for n in "xwy"
    ]
    tensors.append(dict(id="t", axes=list(axes), dtype="f32"))
    ops = [
        dict(id="add", kind="ZipWith", inputs=list(order), outputs=["t"], dtype="f32", stages=1),
        dict(
            id="sum",
            kind="Fold",
            inputs=["t"],
            outputs=["y"],
            dtype="f32",
            stages=4,
            reduce_axes=["K"],
            monoid=dict(op="+", identity=0),
        ),
    ]
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=axes, tensors=tensors, ops=ops))
    )
    _, fused = variants(graph)
    assert not Search(fused, {}, limits, {}).winner(1 << 60)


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
