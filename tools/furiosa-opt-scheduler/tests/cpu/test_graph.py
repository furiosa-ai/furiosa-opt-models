import json
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cli import ExitCode, run_cli
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.plan import Method, Partition, Plan, PlanError, Undecided
from furiosa_opt_scheduler.ir.work import MemorySpace
from furiosa_opt_scheduler.optimization.csp.partition import Arc, partition
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.curve import Curve
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.domain import Domain
from furiosa_opt_scheduler.search.space.sequence import sequences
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
                    "kind": "Pointwise",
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


def test_vector_choices() -> None:
    """Independent vector operations admit the Cartesian product of their legal contexts."""
    graph = Graph.model_validate_json(diamond().replace("bf16", "f32").replace("128", "8192"))
    plan = graph.bind({})
    part = Partition(cluster={"rows": 2}, slice={"rows": 256})
    tensors = tuple(
        t.model_copy(update={"memory": MemorySpace.DM, "partitions": (part,)}) for t in plan.tensors
    )
    domain = Domain.of(plan.model_copy(update={"tensors": tensors}))
    pairs = {(a.op.method, b.op.method) for a, b in sequences(list(domain.rows[:2]))}
    assert pairs == {(a, b) for a in (Method.MAIN, Method.SUB) for b in (Method.MAIN, Method.SUB)}
    assert all(row.resources.sub >= 4.096 for row in domain.rows[0] if row.op.method == Method.SUB)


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
    costs = {Arc(0, 1): 5, Arc(1, 2): 3, Arc(0, 2): 10}
    assert partition(dict.fromkeys(costs, 0), costs.get, 2) == [Arc(0, 1), Arc(1, 2)]
    del costs[Arc(0, 1)]
    assert partition({Arc(0, 1): 0, Arc(1, 2): 0, Arc(0, 2): 1}, costs.get, 2) == [Arc(0, 2)]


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
    (loop,) = result.plan.loops
    ops = {o.id: o for o in result.plan.ops}
    memory = {t.id: t.memory for t in result.plan.tensors}
    if name == "attention":
        assert loop.axis == "KSpan"
        assert all(0 < (loop.tile[a] or 0) < graph.extents[a] for a in ("QTile", "KSpan"))
        assert ops["Score"].method == Method.SWITCH_MAIN
        for n in ("RaiseMax", "Decay", "ShiftExp"):
            assert ops[n].method == Method.SUB and isinstance(ops[n].sequence, mp.Shift)
        assert ops["RaiseMax"].carry and ops["Accumulate"].carry
    else:
        assert 0 < (loop.tile["M"] or 0) < graph.extents["M"]
        assert {Method.MAIN, Method.SUB} <= {o.method for o in ops.values()}
        assert all(
            memory[n] == MemorySpace.DM
            for n in ("rms", "norm", "q", "gate", "up", "act", "quant", "down")
        )
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    assert solve(fixed).proof.upper_us == result.proof.upper_us
    serial = tuple(
        o.model_copy(update={"sequence": o.sequence.axis})
        if isinstance(o.sequence, mp.Shift)
        else o
        for o in fixed.ops
    )
    assert result.proof.upper_us < solve(fixed.model_copy(update={"ops": serial})).proof.upper_us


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
