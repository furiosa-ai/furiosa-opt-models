import json
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cli import ExitCode, run_cli
from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.mapping import Broadcast
from furiosa_opt_scheduler.ir.plan import Method, Partition, Plan, PlanError, Undecided
from furiosa_opt_scheduler.ir.work import MemorySpace
from furiosa_opt_scheduler.optimization.csp.benders import SearchError
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.curve import Curve
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.domain import Domain
from furiosa_opt_scheduler.search.space.sequence import Frontier
from furiosa_opt_scheduler.search.synthesis import synthesize


def diamond() -> str:
    return json.dumps(
        {
            "chips": 1,
            "axes": {"rows": 512, "width": 128},
            "tensors": [{"id": n, "axes": ["rows", "width"], "dtype": "bf16"} for n in "xabz"],
            "ops": [
                {
                    "id": name,
                    "inputs": list(src),
                    "outputs": [dst],
                    "kind": "Map" if len(src) == 1 else "ZipWith",
                    "dtype": "bf16",
                }
                for name, src, dst in [("join", "ab", "z"), ("right", "x", "b"), ("left", "x", "a")]
            ],
        }
    )


def test_ready_orders() -> None:
    graph = Graph.model_validate_json(diamond())
    assert [[o.id for o in order] for order in graph.orders()] == [
        ["left", "right", "join"],
        ["right", "left", "join"],
    ]


def test_scan_outputs() -> None:
    data = json.loads(diamond())
    data["ops"] = [dict(kind="Scan", id="step", count=3, feedback={"x": "z"}, body=data["ops"])]
    graph = Graph.model_validate_json(json.dumps(data))
    assert len(graph.bind({}).ops) == 3
    assert graph.scan and graph.scan.count == 3
    data["ops"][0]["emit"] = {"z": ["first", "second", "z"]}
    emitted = Graph.model_validate_json(json.dumps(data)).bind({})
    assert [op.outputs[0] for op in emitted.ops if op.id.endswith("join")] == [
        "first",
        "second",
        "z",
    ]
    assert next(op for op in emitted.ops if op.id == "step_2_left").inputs == ("second",)
    data["ops"][0]["feedback"] = {"x": "a"}
    with pytest.raises(ValidationError):
        Graph.model_validate_json(json.dumps(data))


def test_register_capacity() -> None:
    """Register inputs share the usable slice capacity, including in independent replay."""
    data = json.loads(diamond())
    data["axes"] = {"rows": 8, "width": 128}
    data["tensors"][0]["memory"] = "Vrf"
    graph = Graph.model_validate_json(json.dumps(data))
    result = synthesize(graph, {})
    result.verify(graph)
    assert result.proof.vrf_per_slice > 0
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    assert solve(fixed).proof.vrf_per_slice == result.proof.vrf_per_slice
    fake = result.proof.model_copy(update={"vrf_per_slice": 0})
    with pytest.raises(PlanError):
        result.model_copy(update={"proof": fake}).verify(graph)
    plan = graph.bind({})
    tensors = tuple(
        t.model_copy(update={"memory": MemorySpace.VRF, "partitions": (Partition(),)})
        for t in plan.tensors
    )
    with pytest.raises(SearchError):
        solve(plan.model_copy(update={"tensors": tensors}))


def test_vector_choices() -> None:
    """Independent vector operations admit the Cartesian product of their legal contexts."""
    graph = Graph.model_validate_json(diamond().replace("bf16", "f32").replace("128", "8192"))
    plan = graph.bind({})
    part = Partition(cluster={"rows": 2}, slice={"rows": 256})
    tensors = tuple(
        t.model_copy(update={"memory": MemorySpace.DM, "partitions": (part,)}) for t in plan.tensors
    )
    domain = Domain.of(plan.model_copy(update={"tensors": tensors}))
    pairs = {(a.op.method, b.op.method) for a, b in Frontier().sequences(list(domain.rows[:2]))}
    assert pairs == {(a, b) for a in (Method.MAIN, Method.SUB) for b in (Method.MAIN, Method.SUB)}
    assert all(row.resources.sub >= 4.096 for row in domain.rows[0] if row.op.method == Method.SUB)


def test_window_mapping() -> None:
    graph = Graph.model_validate_json(
        json.dumps(
            {
                "chips": 1,
                "axes": {"N": 8192, "M": 512},
                "tensors": [
                    dict(id="x", axes=["N"], dtype="bf16"),
                    dict(id="y", axes=["M"], dtype="bf16", memory="Dm"),
                ],
                "ops": [
                    dict(
                        id="read",
                        kind="Contramap",
                        mapping="Window",
                        windows={"x": "y"},
                        inputs=["x"],
                        outputs=["y"],
                        dtype="bf16",
                    )
                ],
            }
        )
    )
    result = synthesize(graph, {})
    result.verify(graph)
    assert result.plan.ops[0].windows == {"x": "y"}
    assert result.plan.ops[0].method == Method.TDMA


@pytest.mark.parametrize("rows, split", [(512, False), (2048, True)])
def test_chip_split(rows: int, split: bool) -> None:
    data = json.loads(diamond())
    data["chips"] = 2
    data["axes"]["rows"] = rows
    result = solve(Graph.model_validate_json(json.dumps(data)))
    assert isinstance(result, Certificate)
    assert all(t.space and bool(t.space.chip.axes()) == split for t in result.plan.tensors)
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    assert solve(fixed).proof.upper_us == result.proof.upper_us


def test_cut_cost() -> None:
    graph = Graph.model_validate_json(diamond())
    result = synthesize(graph, {})
    assert len(result.plan.loops) == 1
    assert result.counts["bounded"] > 0
    result.verify(graph)


@pytest.mark.parametrize("change", ["cycle", "pin", "unknown", "duplicate"])
def test_invalid_graph(change: Literal["cycle", "pin", "unknown", "duplicate"]) -> None:
    data = json.loads(diamond())
    match change:
        case "cycle":
            data["ops"][1]["inputs"] = ["z"]
        case "pin":
            data["tensors"][1]["memory"] = "Dm"
        case "unknown":
            data["tensors"][1]["axes"] = ["typo"]
        case "duplicate":
            data["ops"][1]["outputs"] = ["a"]
    with pytest.raises(ValidationError):
        Graph.model_validate_json(json.dumps(data))


def test_graph_cli(tmp_path: Path) -> None:
    source, out = tmp_path / "dag.json", tmp_path / "result.json"
    source.write_text(diamond())
    assert run_cli(["solve", "--in", str(source), "--out", str(out)]) == ExitCode.OK
    result = json.loads(out.read_bytes())
    assert len(result["plan"]["loops"]) == 1
    assert [o["id"] for o in result["plan"]["ops"] if o["kind"] == "Pointwise"][-1] == "join"
    assert 0 < result["proof"]["lower_us"] < result["proof"]["upper_us"]
    checked = Certificate.model_validate_json(out.read_bytes())
    graph = Graph.model_validate_json(source.read_bytes())
    checked.verify(graph)
    with pytest.raises(PlanError):
        checked.model_copy(
            update={"proof": checked.proof.model_copy(update={"lower_us": 0.0})}
        ).verify(graph)


@pytest.mark.parametrize("name", ["attention", "mlp"])
def test_fused_pipeline(name: str) -> None:
    graph = Graph.model_validate_json(Path(__file__).with_name(f"{name}.json").read_bytes())
    result = solve(graph)
    assert isinstance(result, Certificate)
    assert not result.counts.get("unresolved")
    loop = next(loop for loop in result.plan.loops if loop.clock)
    ops = {o.id: o for o in result.plan.ops}
    memory = {t.id: t.memory for t in result.plan.tensors}
    if name == "attention":
        assert result.plan.loops == (loop,) and loop.axis == "KSpan"
        assert all(0 < (loop.tile[a] or 0) < graph.extents[a] for a in ("QTile", "KSpan"))
        assert ops["Score"].method in (Method.SWITCH_MAIN, Method.SWITCH_SUB)
        assert ops["Attention_combine_exp"].method in (Method.MAIN, Method.SUB)
        assert result.proof.upper_us <= 446.171439
        assert {name for o in ops.values() for name in o.carry.values()} == {
            next(o.outputs[0] for o in ops.values() if o.id == f"Attention_combine_{name}")
            for name in ("max", "normalizer", "output")
        }
    else:
        assert 0 < (loop.tile[loop.axis] or 0) < graph.extents[loop.axis]
        assert loop.clock and loop.clock.ii > 0
        assert all(
            memory[n] == MemorySpace.DM for n in ("rms", "norm", "gate", "up", "act", "down")
        )
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    assert solve(fixed).proof.upper_us == result.proof.upper_us
    assert loop.clock
    result.verify(graph)
    invalid = loop.clock.model_copy(update={"ii": 1})
    broken = loop.model_copy(update={"clock": invalid})
    loops = tuple(broken if x is loop else x for x in result.plan.loops)
    with pytest.raises(PlanError):
        solve(fixed.model_copy(update={"loops": loops}))


def test_integer_crossings() -> None:
    graph = Graph.model_validate_json(Path(__file__).with_name("curve.json").read_bytes())
    curve = solve(graph)
    assert isinstance(curve, Curve)
    points = {p.count: p for p in curve.points}
    assert set(graph.runtime["M"]) <= points.keys()
    assert 9 in curve.crossings
    assert points[8].plan.loops[0].tile != points[9].plan.loops[0].tile
    assert points[1024].proof.lower_us == pytest.approx(196.608)
    assert points[1].proof.lower_us < points[8].proof.lower_us
    assert points[9].proof == synthesize(graph, {"M": 9}).proof
    for point in points.values():
        fixed = Plan[Undecided].model_validate_json(point.plan.model_dump_json())
        assert solve(fixed).proof.upper_us == point.proof.upper_us


def test_multichip_replicated_broadcast_and_dram_depth() -> None:
    data = json.loads(diamond())
    data["chips"] = 2
    data["axes"]["rows"] = 512
    data["axes"]["Depth"] = 2
    data["tensors"][0]["memory"] = "Dram"
    for t in data["tensors"]:
        t["axes"] = ["Depth", "rows", "width"]
    graph = Graph.model_validate_json(json.dumps(data))
    assert graph.tensors[0].memory == MemorySpace.HBM
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    for t in result.plan.tensors:
        assert t.space is not None
        if not t.space.chip.axes():
            assert t.space.chip == Broadcast(size=2)
