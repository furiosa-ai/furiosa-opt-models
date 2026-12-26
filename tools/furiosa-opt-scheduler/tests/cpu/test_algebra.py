import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.graph import Graph, Monoid
from furiosa_opt_scheduler.ir.plan import Collective, Plan, Undecided
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.pipeline import Pipeline
from furiosa_opt_scheduler.search.space.tiles import Table


def test_neutral_element() -> None:
    for op, identity in [("+", "-inf"), ("max", 0), ("OnlineSoftmax", [0, 0, 0])]:
        with pytest.raises(ValidationError):
            Monoid.model_validate_json(json.dumps(dict(op=op, identity=identity)))


def test_runtime_gather() -> None:
    graph = Graph.model_validate_json(
        json.dumps(
            {
                "chips": 1,
                "axes": {"N": 1048576, "M": 128, "H": 256},
                "tensors": [
                    dict(id=n, axes=list(a), dtype=d)
                    for n, a, d in [
                        ("src", "NH", "bf16"),
                        ("ids", "M", "i32"),
                        ("out", "MH", "bf16"),
                    ]
                ],
                "ops": [
                    dict(
                        id="read",
                        kind="Contramap",
                        mapping="Gather",
                        inputs=["src", "ids"],
                        outputs=["out"],
                        dtype="bf16",
                    )
                ],
            }
        )
    )
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    block = Table.of(fixed).groups[0][0]
    gathers = [
        item
        for row in block.rows
        for item in row.items
        if isinstance(item, work.Hbm) and item.direction == work.HbmDirection.GATHER
    ]
    assert [(g.requests, g.bytes_count) for g in gathers] == [(128, 128 * 256 * 2)]


@pytest.mark.parametrize("size", [7, 9])
def test_weight_streaming(size: int) -> None:
    data = json.loads(Path(__file__).with_name("mlp.json").read_bytes())
    data["axes"]["F"] = 12288
    data["ops"] = data["ops"][-size:]
    if size == 7:
        data["tensors"] = [t for t in data["tensors"] if t["id"] not in ("scale", "rms")]
    graph = Graph.model_validate_json(json.dumps(data))
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    (loop,) = result.plan.loops
    assert loop.clock and loop.axis == "F" and 0 < (loop.tile["F"] or 0) < 12288
    assert result.proof.upper_us < 2588 and result.proof.peak_dm <= 224 * 1024**2
    assert result.counts["bounded"] and result.counts["cut_bound"]
    assert all(
        t.memory == work.MemorySpace.DM
        for t in result.plan.tensors
        if t.id in {"q", "gate", "up", "act", "quant", "down"}
    )
    assert {o.inputs[0] for o in result.plan.ops if o.phase == "body"} >= {"wg", "wu", "wd"}
    assert any("down" in o.carry.values() for o in result.plan.ops)
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    assert solve(fixed).proof.upper_us == result.proof.upper_us


def test_layer_prefetch() -> None:
    data = json.loads(Path(__file__).with_name("mlp.json").read_bytes())
    data["axes"]["M"] = 256
    data.update(chips=2, layers=dict(count=36, feedback={"x": "out"}))
    data["tensors"].extend(
        dict(id=name, axes=list(axes), dtype=dtype)
        for name, axes, dtype in [
            ("w_qkv", "HF", "f8e4m3"),
            ("w_o", "FH", "f8e4m3"),
            ("qkv", "MF", "f8e4m3"),
            ("proj", "MH", "bf16"),
            ("input", "MH", "f8e4m3"),
        ]
    )
    data["ops"][0]["inputs"] = ["proj"]
    data["ops"][1]["inputs"][0] = "proj"
    data["ops"][:0] = [
        dict(id="Cast", kind="Map", inputs=["x"], outputs=["input"], dtype="f8e4m3"),
        dict(data["ops"][3], id="Qkv", inputs=["input", "w_qkv"], outputs=["qkv"], dtype="f8e4m3"),
        dict(data["ops"][7], id="O", inputs=["qkv", "w_o"], outputs=["proj"]),
    ]
    graph = Graph.model_validate_json(json.dumps(data))
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    (loop,) = result.plan.loops
    assert loop.clock and loop.repeat == 36 and loop.shard == "F"
    assert sum(o.collective == Collective.ALL_REDUCE for o in result.plan.ops) == 2
    assert all(
        t.space and t.space.chip.axes() == {"F"} for t in result.plan.tensors if "F" in t.axes
    )
    load = next(o.id for o in result.plan.ops if o.inputs == ("w_qkv",))
    clock = loop.clock
    down = clock.positions["Down"].start(clock.ii)
    prefetch = clock.positions[load].start(clock.ii) + clock.ii
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    block = Table.of(fixed).groups[0][0]
    machine = Machine(chips=2)
    pipe = Pipeline(block.rows, loop.repeat, Limits(machine), clock=clock)
    memory = pipe.memory()
    assert memory
    events, priority = pipe.graph(memory)
    assert any(isinstance(e.item, work.Link) for e in events.events)
    replay = simulate_fluid(events, machine, priority)
    assert isinstance(replay, Ok)
    spans, total = replay.value
    assert total.midpoint.microseconds == pytest.approx(result.proof.upper_us)
    times = {
        (event.item.origin, dict(event.coord)["trip"]): span
        for event, span in zip(events.events, spans, strict=True)
    }
    assert down == prefetch
    for i in range(loop.repeat - 1):
        a, b = times["Down", i], times[load, i + 1]
        assert max(a.start.midpoint, b.start.midpoint) < min(a.end.midpoint, b.end.midpoint)
