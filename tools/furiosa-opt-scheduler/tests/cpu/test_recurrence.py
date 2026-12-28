import json

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.optimization.csp.benders import SearchError
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.period import dependencies
from furiosa_opt_scheduler.search.space.pipeline import Pipeline
from furiosa_opt_scheduler.search.space.projection import Projection
from furiosa_opt_scheduler.search.space.sequence import Frontier
from furiosa_opt_scheduler.search.space.tiles import blocks
from furiosa_opt_scheduler.search.space.topology import Region
from furiosa_opt_scheduler.search.synthesis import Search


@pytest.mark.parametrize("count", [1, 2])
def test_scan_sources(count: int) -> None:
    """Only the next step reads the corresponding previous tile."""
    body = [
        dict(id=i, kind="Map", inputs=[s], outputs=[d], dtype="bf16") for i, s, d in ("fxy", "hzw")
    ]
    scan = dict(kind="Scan", id="step", count=count, feedback=dict(x="y", z="w"), body=body)
    tensors = [
        dict(id=n, axes=["M"], dtype="bf16", memory="Dm" if count == 1 and n in "xy" else "Hbm")
        for n in "xyzw"
    ]
    data = dict(chips=1, axes=dict(M=512), tensors=tensors, ops=[scan])
    graph = Graph.model_validate_json(json.dumps(data))
    limits = Limits(Machine(chips=1))
    region = Region.cut(graph, graph.bind({}).ops, limits, {})
    assert region
    loop = next(t for t in region.tiles(graph.extents) if t.tile == {"M": 256})
    block = next(
        b
        for stage in region.stages(loop)
        for plan in Projection(stage, limits, region.common, {}).layouts()
        for b in blocks(plan, loop, limits, Frontier())
    )
    readers = {n: r.op for r in block.rows for n in r.op.inputs if n in ("x", "z")}
    assert all(bool(op.carry) == (count > 1) for op in readers.values())
    pipe = Pipeline(block.rows, count * 2, limits, tiles=2 if count > 1 else 1)
    edges = dependencies(pipe)
    assert edges
    for n, update in (("x", "y"), ("z", "w")):
        op = readers[n]
        assert [pipe.source(op, n, trip) for trip in range(pipe.trips)] == [n, n] + [
            update,
            update,
        ] * (count - 1)
        assert list(edges[op.id].deps.values()) == ([2] if count > 1 else [])
    scan["feedback"] = dict(x="z")
    with pytest.raises(ValidationError, match="feedback"):
        Graph.model_validate_json(json.dumps(data))


def test_independent_tiles() -> None:
    """A one-step resident state has no feedback dependency."""
    tensors = [dict(id=n, axes=["M", "K"], dtype="bf16", memory="Dm") for n in "xy"]
    body = [dict(id="f", kind="Map", inputs=["x"], outputs=["y"], dtype="bf16")]
    scan = dict(kind="Scan", id="step", count=1, feedback=dict(x="y"), body=body)
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=8192, K=8192), tensors=tensors, ops=[scan]))
    )
    limits = Limits(Machine(chips=1))
    (block,) = Search(graph, {}, limits, {}).winner(1 << 60)
    edges = dependencies(Pipeline(block.rows, 2, limits))
    assert edges and not edges["f"].deps


def test_external_view() -> None:
    """An external alias cannot supply a periodic writer."""
    tensors = [dict(id=n, axes=["M"], dtype="bf16", memory="Dm") for n in "xyzw"]
    body = [
        dict(id="f", kind="Map", inputs=["x"], outputs=["z"], dtype="bf16"),
        dict(
            id="alias", kind="Contramap", mapping="View", inputs=["w"], outputs=["y"], dtype="bf16"
        ),
    ]
    scan = dict(kind="Scan", id="step", count=3, feedback=dict(x="y"), body=body)
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=512), tensors=tensors, ops=[scan]))
    )
    with pytest.raises(SearchError):
        solve(graph)


def test_unknown_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    tensors = [dict(id=n, axes=["M"], dtype="bf16", memory="Dm") for n in "xy"]
    op = dict(id="f", kind="Map", inputs=["x"], outputs=["y"], dtype="bf16")
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=512), tensors=tensors, ops=[op]))
    )
    search = Search(graph, {}, Limits(Machine(chips=1)), {})
    region = Region.cut(graph, graph.bind({}).ops, search.limits, {})
    assert region
    monkeypatch.setattr(search.frontier, "policy", "unknown")
    with pytest.raises(AssertionError):
        search.price(region, 0)


def test_overlapping_prologue() -> None:
    """An independent load can overlap work in the first trip."""
    tensors = [
        dict(id=n, axes=list(a), dtype="bf16", memory=m)
        for n, a, m in (
            ("x", "MK", "Dm"),
            ("z", "MK", None),
            ("w", "K", "Hbm"),
            ("v", "MK", None),
            ("y", "M", "Dm"),
        )
    ]
    ops = [
        dict(id="f", kind="Map", inputs=["x"], outputs=["z"], dtype="bf16", linear=16),
        dict(id="add", kind="ZipWith", inputs=["z", "w"], outputs=["v"], dtype="bf16"),
        dict(
            id="sum",
            kind="Fold",
            inputs=["v"],
            outputs=["y"],
            dtype="bf16",
            reduce_axes=["K"],
            monoid=dict(op="+", identity=0),
        ),
    ]
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=8192, K=8192), tensors=tensors, ops=ops))
    )
    result = solve(graph)
    assert isinstance(result, Certificate)
    Certificate.model_validate_json(result.model_dump_json()).verify(graph)
    budget = round(result.proof.upper_us * 1e6) + 1
    limits = Limits(Machine(chips=1))
    region = Region.cut(graph, graph.bind({}).ops, limits, {})
    assert region and Search(graph, {}, limits, {}).price(region, budget)
    assert Search(graph, {}, limits, {}).winner(budget)
