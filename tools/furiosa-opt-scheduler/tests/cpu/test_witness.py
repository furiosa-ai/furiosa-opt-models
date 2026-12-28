import json
from pathlib import Path

import pytest

from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.plan import Method, Partition, PlanError, Tensor, Undecided
from furiosa_opt_scheduler.ir.work import MemorySpace
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.curve import Curve, Point
from furiosa_opt_scheduler.search.partitions import Partitions
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.geometry import Geometry
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.sequence import Frontier, Policy
from furiosa_opt_scheduler.search.space.topology import Region
from furiosa_opt_scheduler.search.space.transitions import Path as Route
from furiosa_opt_scheduler.search.synthesis import Search, synthesize


def witness(graph: Graph) -> Certificate:
    result = solve(graph)
    assert isinstance(result, Certificate)
    fixed = Certificate.model_validate_json(result.model_dump_json())
    fixed.verify(graph)
    return fixed


@pytest.mark.parametrize("memory", ["Dm", "Hbm"])
def test_scan_binding(memory: str) -> None:
    body = [
        dict(id=i, kind="Map", inputs=[s], outputs=[d], dtype="bf16") for i, s, d in ("fxy", "hzw")
    ]
    scan = dict(kind="Scan", id="step", count=3, feedback=dict(x="y", z="w"), body=body)
    tensors = [dict(id=n, axes=["M"], dtype="bf16", memory=memory) for n in "xyzw"]
    data = dict(chips=1, axes=dict(M=512), tensors=tensors, ops=[scan])
    result = witness(Graph.model_validate_json(json.dumps(data)))
    scan["feedback"] = dict(x="w", z="y")
    with pytest.raises(PlanError):
        result.verify(Graph.model_validate_json(json.dumps(data)))


def test_identity_scan() -> None:
    step = dict(
        id="copy", kind="Contramap", mapping="Transfer", inputs=["x"], outputs=["y"], dtype="bf16"
    )
    scan = dict(kind="Scan", id="step", count=3, feedback=dict(x="y"), body=[step])
    tensors = [dict(id=n, axes=["M"], dtype="bf16") for n in "xy"]
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=512), tensors=tensors, ops=[scan]))
    )
    assert witness(graph).plan.ops[0].carry == {"x": "y"}


def test_remote_broadcast() -> None:
    limits = Limits(Machine(chips=2))
    axes = dict(M=512, K=16)

    def tensor(name: str, owner: int) -> dict[str, str | list[str] | mp.At | dict[str, object]]:
        shape = dict(M=512) if name == "x" else axes
        space = limits.partition(shape, Partition(slice={"M": 64}))
        assert space
        pinned = space.model_copy(update={"chip": mp.At(index=owner)})
        return dict(
            id=name,
            axes=list(shape),
            dtype="bf16",
            memory="Dm",
            space=pinned.model_dump(mode="json"),
        )

    op = dict(id="add", kind="ZipWith", inputs=["x", "w"], outputs=["y"], dtype="bf16")
    tensors = [tensor("x", 0), tensor("w", 1), tensor("y", 1)]
    data = dict(chips=2, axes=axes, tensors=tensors, ops=[op])
    remote = witness(Graph.model_validate_json(json.dumps(data)))
    tensors[0] = tensor("x", 1)
    local = witness(Graph.model_validate_json(json.dumps(data)))
    assert remote.plan.ops[0].routes["x"] in (Method.TDMA, Method.PDMA)
    assert remote.proof.upper_us > local.proof.upper_us


def test_window_budget() -> None:
    tensors = [
        dict(id="x", axes=["N"], dtype="bf16"),
        dict(id="y", axes=["M"], memory="Dm", dtype="bf16"),
    ]
    op = dict(
        id="read",
        kind="Contramap",
        mapping="Window",
        windows=dict(x="y"),
        inputs=["x"],
        outputs=["y"],
        dtype="bf16",
    )
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(N=1048576, M=512), tensors=tensors, ops=[op]))
    )
    result = witness(graph)
    assert result.proof.lower_us <= result.proof.upper_us
    search = Search(graph, {}, Limits(Machine(chips=1)), {})
    plan = graph.bind({})
    partitions = Partitions(graph, {}, search.limits, search.frontier)
    (block,) = partitions.best(plan, 1 << 60, search.transition)
    assert partitions.best(plan, block.cost + 1, search.transition) == [block]
    inverted = result.proof.model_copy(update={"lower_us": result.proof.upper_us + 1})
    with pytest.raises(PlanError, match="inverted"):
        result.model_copy(update={"proof": inverted}).verify(graph)


def test_window_consumer() -> None:
    tensors = [
        dict(id="x", axes=["N"], dtype="bf16"),
        dict(id="v", axes=["M"], dtype="bf16"),
        dict(id="y", axes=["M"], dtype="bf16", memory="Dm"),
    ]
    ops = [
        dict(
            id="read",
            kind="Contramap",
            mapping="Window",
            windows=dict(x="v"),
            inputs=["x"],
            outputs=["v"],
            dtype="bf16",
        ),
        dict(id="f", kind="Map", inputs=["v"], outputs=["y"], dtype="bf16"),
    ]
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=512, N=1048576), tensors=tensors, ops=ops))
    )
    result = witness(graph)
    assert next(t.memory for t in result.plan.tensors if t.id == "v") == MemorySpace.DM
    assert Search(graph, {}, Limits(Machine(chips=1)), {}).winner(
        round(result.proof.upper_us * 1e6) + 1
    )


def test_padded_extent() -> None:
    tensors = [dict(id=n, axes=["M"], dtype="bf16", memory="Dm") for n in "xy"]
    op = dict(id="f", kind="Map", inputs=["x"], outputs=["y"], dtype="bf16", linear=16)
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=2, axes=dict(M=[4095, 4096]), tensors=tensors, ops=[op]))
    )
    curve = solve(graph)
    assert isinstance(curve, Curve)
    assert [p.count for p in curve.points] == [4095, 4096]
    for p in curve.points:
        assert all(t.axes["M"] == p.count for t in p.plan.tensors)
        Point.model_validate_json(p.model_dump_json()).verify(graph)


def test_generated_carry() -> None:
    data = json.loads(Path(__file__).with_name("mlp.json").read_bytes())
    data["axes"]["F"] = 12288
    data["ops"] = data["ops"][-7:]
    data["tensors"] = [t for t in data["tensors"] if t["id"] not in ("scale", "rms")]
    graph = Graph.model_validate_json(json.dumps(data))
    plan = graph.bind({})
    limits = Limits(Machine(chips=1))
    frontier = Frontier(policy=Policy.CANONICAL)
    search = Search(graph, {}, limits, {}, frontier=frontier)
    partitions = Partitions(graph, {}, limits, frontier)
    (edge,) = partitions.edges(plan, frozenset(o.id for o in plan.ops))
    lower = edge.lower
    root = Route(0, [], {})
    assert edge.extend(root, frozenset(), lower + 1, search.transition) is None
    assert edge.lower == lower
    step = edge.extend(root, frozenset(), 2650000000, search.transition)
    assert step and step.cost <= 2621954529
    assert edge.lower == lower
    (block,) = step.blocks
    assert any(r.op.carry == {"down_identity": "down"} for r in block.rows)


@pytest.mark.parametrize("linear", [1, 16, 128])
def test_packet_work(linear: int) -> None:
    tensors = [dict(id=n, axes=["M", "K"], dtype="bf16", memory="Dm") for n in "xwy"]
    op = dict(
        id="add", kind="ZipWith", inputs=["x", "w"], outputs=["y"], dtype="bf16", linear=linear
    )
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=512, K=512), tensors=tensors, ops=[op]))
    )
    proof = witness(graph).proof
    assert proof.upper_us >= proof.lower_us >= 0.064 * linear


def test_reduction_work() -> None:
    tensors = [
        dict(id=n, axes=list(a), dtype="f32", memory="Dm") for n, a in (("x", "MK"), ("y", "M"))
    ]
    op = dict(
        id="sum",
        kind="Fold",
        inputs=["x"],
        outputs=["y"],
        dtype="f32",
        linear=4,
        reduce_axes=["K"],
        monoid=dict(op="+", identity=0),
    )
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=512, K=4096), tensors=tensors, ops=[op]))
    )
    proof = witness(graph).proof
    assert proof.upper_us >= proof.lower_us >= 4.096


@pytest.mark.parametrize("owners", [64, 256])
def test_reduction_scope(owners: int) -> None:
    limits = Limits(Machine(chips=1))
    src = Tensor[Undecided](
        id="x",
        axes={"M": 512, "H": 5376},
        dtype=mp.Scalar.BF16,
        memory=MemorySpace.DM,
        space=None,
        partitions=(Partition(slice={"H": owners}),),
    )
    dst = src.model_copy(
        update={"id": "y", "axes": {"M": 512}, "partitions": (Partition(slice={"M": 64}),)}
    )
    assert limits.reduces(limits.places(src)[0], limits.places(dst)[0], ("H",)) == (owners <= 64)


def test_runtime_extent() -> None:
    tensors = [dict(id=n, axes=["M", "K"], dtype="bf16") for n in "xy"]
    op = dict(id="f", kind="Map", inputs=["x"], outputs=["y"], dtype="bf16")
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=[8, 16], K=64), tensors=tensors, ops=[op]))
    )
    result = synthesize(graph, {"M": 16})
    synthesize(graph, {"M": 12}).verify(graph)
    with pytest.raises(PlanError):
        Point(count=8, plan=result.plan, proof=result.proof).verify(graph)
    wider = graph.model_copy(update={"axes": {"M": (8, 16, 32), "K": 64}})
    invalid = synthesize(wider, {"M": 32})
    with pytest.raises(PlanError):
        Certificate.model_validate_json(invalid.model_dump_json()).verify(graph)


@pytest.mark.parametrize("rows", [2048, 4096])
def test_short_span(rows: int) -> None:
    data = json.loads(Path(__file__).with_name("attention.json").read_bytes())
    data["axes"].update(QTile=rows, KSpan=128)
    graph = Graph.model_validate_json(json.dumps(data))
    region = Region.cut(graph, graph.bind({}).ops, Limits(Machine(chips=graph.chips)), {})
    assert region
    assert any(
        loop.tile["QTile"] == rows and loop.tile["KSpan"] == 128
        for loop in Geometry(region, graph.extents, None).ranked()
    )
