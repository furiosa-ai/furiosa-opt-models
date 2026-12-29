import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cli import ExitCode, run_cli
from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.plan import (
    Decided,
    Partition,
    Plan,
    PlanError,
    Undecided,
)
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.certificate import Certificate, certify
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.pipeline import Pipeline
from furiosa_opt_scheduler.search.space.tiles import Table


def test_decides_slots(tmp_path: Path) -> None:
    """A partial plan preserves fixed storage and its optimum survives replay."""
    source, out = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(
        json.dumps(
            {
                "chips": 1,
                "tensors": [
                    {
                        "id": name,
                        "axes": {"row": 512, "k": 128},
                        "dtype": "bf16",
                        "memory": "Hbm" if name == "x" else None,
                        "space": None,
                    }
                    for name in ["x", "y"]
                ],
                "ops": [
                    {
                        "id": "scale",
                        "kind": "Pointwise",
                        "inputs": ["x"],
                        "outputs": ["y"],
                        "dtype": "bf16",
                        "reduce_axes": [],
                        "method": None,
                        "sequence": None,
                    }
                ],
            }
        )
    )
    assert run_cli(["solve", "--in", str(source), "--out", str(out)]) == ExitCode.OK
    result = json.loads(out.read_text())
    source_plan = Plan[Undecided].model_validate_json(source.read_bytes())
    embedded: dict[str, str | dict[str, int]] = {"visa": "{}", "params": {}, "bindings": {}}
    with pytest.raises(ValidationError):
        Plan[Undecided].model_validate_json(
            json.dumps(json.loads(source.read_text()) | {"capture": embedded})
        )
    with pytest.raises(ValidationError):
        Plan[Decided].model_validate_json(source.read_bytes())
    checked = Certificate.model_validate_json(out.read_bytes())
    checked.verify(source_plan)
    fake = checked.proof.model_copy(update={"lower_us": 0.0})
    with pytest.raises(PlanError):
        checked.model_copy(update={"proof": fake}).verify(source_plan)
    with pytest.raises(PlanError):
        certify(source_plan, (999,))
    assert result["plan"]["tensors"][0]["memory"] == "Hbm"
    assert all(t["memory"] and t["space"] for t in result["plan"]["tensors"])
    assert result["plan"]["ops"][0]["sequence"] and result["plan"]["ops"][0]["method"]
    assert 0 < result["proof"]["lower_us"] == result["proof"]["upper_us"]
    source.write_text(json.dumps(result["plan"]))
    assert run_cli(["solve", "--in", str(source), "--out", str(out)]) == ExitCode.OK
    assert json.loads(out.read_text())["proof"]["upper_us"] == result["proof"]["upper_us"]


def test_pipeline_optimum() -> None:
    """A shared tile is chosen globally, with a second buffer only for a shifted writer."""
    graph = {
        "chips": 1,
        "capture": None,
        "loops": [{"id": "stream", "sizes": {"m": [512, 1024]}, "tile": {"m": None}, "axis": "m"}],
        "tensors": [
            {
                "id": name,
                "axes": {"m": 4096, "k": 128},
                "dtype": "bf16",
                "memory": mem,
                "space": None,
                "partitions": [parts],
            }
            for name, mem, parts in [
                ("x", "Hbm", {}),
                ("a", "Dm", {"cluster": {"m": 2}, "slice": {"m": 256}}),
                ("y", "Hbm", {}),
            ]
        ],
        "ops": [
            {
                "id": name,
                "kind": kind,
                "inputs": [src],
                "outputs": [dst],
                "dtype": "bf16",
                "reduce_axes": [],
                "loop": "stream",
                "stage": "one",
                "method": None,
                "sequence": seq,
            }
            for name, kind, src, dst, seq in [
                ("load", "Transfer", "x", "a", None),
                ("scale", "Pointwise", "a", "y", {"kind": "At", "index": 1}),
            ]
        ],
    }
    plan = Plan[Undecided].model_validate_json(json.dumps(graph))
    best = solve(plan)
    best.verify(plan)
    fixed = Plan[Undecided].model_validate_json(best.plan.model_dump_json())
    assert solve(fixed).proof.upper_us == best.proof.lower_us
    assert best.proof.feasible == 8
    assert best.proof.events in (12, 24)
    assert best.proof.peak_dm >= 2 * 512 * 128 * 2
    fake = best.proof.model_copy(update={"lower_us": 0.0})
    with pytest.raises(PlanError):
        best.model_copy(update={"proof": fake}).verify(plan)


def stream(groups: int, *, view: bool = False) -> Plan[Undecided]:
    axes = {"m": groups, "k": 256}
    ops: list[dict[str, str | list[str] | dict[str, str] | dict[str, int] | None]] = [
        dict(id="load", kind="Transfer", inputs=["x"], outputs=["a"], method="Tdma"),
        dict(
            id="sum",
            kind="Pointwise",
            inputs=["a", "seed"],
            outputs=["b"],
            method="Main",
            carry={"seed": "b"},
        ),
        dict(
            id="finish", kind="Pointwise", inputs=["b"], outputs=["y"], method="Main", phase="after"
        ),
    ]
    shapes = {name: axes for name in ("x", "a", "seed", "b", "y")}
    if view:
        shapes["a"] = shapes["x"] = {"part": 2, **axes}
        shapes["slice"] = axes
        ops[1]["inputs"] = ["slice", "seed"]
        ops.insert(
            1,
            dict(
                id="alias",
                kind="View",
                inputs=["a"],
                outputs=["slice"],
                offsets={"part": 1},
                method=None,
            ),
        )
    return Plan[Undecided].model_validate_json(
        json.dumps(
            {
                "chips": 1,
                "loops": [
                    dict(
                        id="loop",
                        axis="k",
                        sizes={"m": [1], "k": [128]},
                        tile={"m": 1, "k": 128},
                        boundary="Pipeline",
                    )
                ],
                "tensors": [
                    dict(
                        id=n,
                        axes=s,
                        memory="Hbm" if n == "x" else "Dm",
                        dtype="bf16",
                        space=None,
                        partitions=[Partition().model_dump()],
                    )
                    for n, s in shapes.items()
                ],
                "ops": [
                    dict(
                        **op,
                        dtype="bf16",
                        loop="loop",
                        reduce_axes=[],
                        sequence=dict(kind="At", index=i),
                    )
                    for i, op in enumerate(ops)
                ],
            }
        )
    )


def test_group_overlap() -> None:
    """A fresh group can load early but cannot overwrite a pending epilogue's input."""
    plan = stream(7)
    best = solve(plan)
    best.verify(plan)
    assert best.proof.events == 35
    assert best.proof.us < 7 * solve(stream(1)).proof.us
    assert best.proof.peak_dm == 4 * 256
    rows = Table.of(plan).groups[0][0].rows
    graph, priorities = Pipeline(rows, 2, Limits(Machine())).graph(work.Memory(), 7)
    assert (4, 5) not in graph.edges and (4, 6) in graph.edges
    replay = simulate_fluid(graph, Machine(), priorities)
    assert isinstance(replay, Ok)
    assert best.proof.us == pytest.approx(replay.value[1].midpoint.microseconds)


def test_view_lifetime() -> None:
    """The parent slot remains live through a slice read, with no extra copy or allocation."""
    plan = stream(2, view=True)
    rows = Table.of(plan).groups[0][0].rows
    pipeline = Pipeline(rows, 2, Limits(Machine()))
    memory = pipeline.memory()
    assert memory and memory.dm == 5 * 256
    graph, _ = pipeline.graph(memory)
    assert len(graph.events) == 5 and (0, 1) in graph.edges and (1, 2) in graph.edges
    assert sum(isinstance(e.item, work.Hbm) for e in graph.events) == 2
    solve(plan).verify(plan)


def test_invalid_view() -> None:
    """A view must fit its parent and be contiguous in each slice."""
    data = json.loads(stream(2, view=True).model_dump_json())
    data["ops"][1]["offsets"] = {"part": 2}
    with pytest.raises(ValidationError):
        Plan[Undecided].model_validate_json(json.dumps(data))
    data["ops"][1]["offsets"] = {"part": 0}
    for tensor in data["tensors"][:2]:
        tensor["partitions"] = [{"order": ["m", "k", "part"]}]
    with pytest.raises(PlanError):
        solve(Plan[Undecided].model_validate_json(json.dumps(data)))


def test_view_recurrence() -> None:
    """The next trip cannot overwrite a carried view before its consumer reads it."""
    data = json.loads(stream(2, view=True).model_dump_json())
    data["ops"][2]["carry"] = {"seed": "slice"}
    plan = Plan[Undecided].model_validate_json(json.dumps(data))
    with pytest.raises(PlanError):
        solve(plan)
    data["ops"][0]["sequence"] = None
    buffered = Plan[Undecided].model_validate_json(json.dumps(data))
    assert solve(buffered).proof.peak_dm == 7 * 256
