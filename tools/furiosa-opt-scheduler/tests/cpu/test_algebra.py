import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.graph import Contramap, Graph, Monoid
from furiosa_opt_scheduler.ir.mapping import At, Broadcast, MappingNode, Modulo, Symbol
from furiosa_opt_scheduler.ir.plan import Collective, Method, Plan, Undecided
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.pipeline import Pipeline
from furiosa_opt_scheduler.search.space.projection import Projection
from furiosa_opt_scheduler.search.space.sequence import Frontier
from furiosa_opt_scheduler.search.space.tiles import Block, Table, blocks
from furiosa_opt_scheduler.search.space.topology import Region


def test_neutral_element() -> None:
    for op, identity in [("+", "-inf"), ("max", 0), ("OnlineSoftmax", [0, 0, 0])]:
        with pytest.raises(ValidationError):
            Monoid.model_validate_json(json.dumps(dict(op=op, identity=identity)))


def test_unknown_mapping() -> None:
    """An extent never defaults for a mapping node that the algebra does not define."""

    class Opaque(MappingNode):
        pass

    for extent in (Opaque().allocated, Opaque().trips, Opaque().logical):
        with pytest.raises(TypeError, match="unsupported mapping node: Opaque"):
            extent()
    symbol = Symbol(symbol="M", size=8)
    for leaf in (At(index=3), Broadcast(size=4), Modulo(inner=symbol, modulo=4)):
        assert leaf.trips() == 1


def test_static_mapping() -> None:
    """Runtime indices cannot enter a static coordinate map."""
    with pytest.raises(ValidationError):
        Contramap.model_validate_json(
            '{"id":"read","kind":"Contramap","mapping":"Gather",'
            '"inputs":["src","ids"],"outputs":["out"],"dtype":"bf16"}'
        )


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
                        kind="FlatMap",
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


def test_cyclic_overlap() -> None:
    """Free engine selection must recover the faster cycle even when its exponential is slower."""
    data = json.loads(Path(__file__).with_name("attention.json").read_bytes())
    data["tensors"][3]["dtype"] = data["ops"][0]["dtype"] = "f32"
    graph = Graph.model_validate_json(json.dumps(data))
    limits = Limits(Machine())
    region = Region.cut(graph, graph.bind({}).ops, limits, {})
    assert region
    loop = next(
        tile
        for tile in region.tiles(graph.extents)
        if tile.tile == {"Heads": 2, "QTile": 4096, "KSpan": 1024}
    )
    separate = next(s for s in region.stages(loop) if all(len(o.outputs) == 1 for o in s.ops))
    plan = next(Projection(separate, limits, region.common, {}).layouts())
    main, sub, load = Method.MAIN, Method.SUB, Method.TDMA
    frontier = Frontier()

    def best(maximum: Method | None, exp: Method | None) -> Block:
        score = (load, load, main, Method.SWITCH_MAIN)
        weights = (maximum, sub, exp, main, sub)
        methods = (*score, *weights, load, sub, main, main, load, load)
        ops = tuple(
            op.model_copy(update={"method": method, "routes": {"maximum": Method.SWITCH_SUB}})
            if "scores" in op.inputs and "maximum" in op.inputs
            else op.model_copy(update={"method": method})
            for op, method in zip(plan.ops, methods, strict=True)
        )
        choices = blocks(plan.model_copy(update={"ops": ops}), loop, limits, frontier)
        return min(choices, key=lambda b: b.cost)

    winner = best(main, sub)
    clock = winner.loop.clock
    assert clock
    pipe = Pipeline(winner.rows, 4, limits, clock=clock)
    events, priorities = pipe.graph(work.Memory(), 2)
    issues = [e.release for e in events.events if e.item.origin == winner.rows[4].op.id]
    assert issues[1] - issues[0] == pytest.approx(clock.ii / 1e6)
    assert issues[4] - issues[0] == pytest.approx(4 * clock.ii / 1e6)
    replay = simulate_fluid(events, limits.machine, priorities)
    assert isinstance(replay, Ok)
    spans, _ = replay.value
    for engine in work.Engine:
        order = sorted(
            (e.release, i)
            for i, e in enumerate(events.events)
            if e.release and e.item.engine == engine
        )
        for (_, i), (_, j) in zip(order, order[1:], strict=False):
            assert spans[i].end.upper <= spans[j].start.upper
            assert spans[i].end.lower <= spans[j].start.lower
    serial = best(main, main)
    assert winner.rows[6].commands[-1].ps > serial.rows[6].commands[-1].ps
    assert winner.cost < min(serial.cost, best(sub, main).cost, best(sub, sub).cost)
    assert best(None, None).cost == winner.cost


@pytest.mark.parametrize("size,budget", [(7, 2588), (9, 2600.753222)])
def test_weight_streaming(size: int, budget: float) -> None:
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
    assert result.proof.upper_us <= budget and result.proof.peak_dm <= 224 * 1024**2
    assert result.counts["bounded"] and result.counts["cut_bound"]
    assert not result.counts.get("unresolved")
    assert all(
        t.memory == work.MemorySpace.DM
        for t in result.plan.tensors
        if t.id in {"q", "gate", "up", "act", "quant", "down"}
    )
    assert {o.inputs[0] for o in result.plan.ops if o.phase == "body"} >= {"wg", "wu", "wd"}
    assert any("down" in o.carry.values() for o in result.plan.ops)
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    dots = [
        item
        for row in Table.of(fixed).groups[0][0].rows
        for item in row.items
        if isinstance(item, work.Dpe)
    ]
    assert len(dots) == 3 and all(d.rows and d.rows % 16 == 0 for d in dots)
    assert solve(fixed).proof.upper_us == result.proof.upper_us


@pytest.mark.parametrize("rows", [256, 512])
def test_layer_prefetch(rows: int) -> None:
    data = json.loads(Path(__file__).with_name("mlp.json").read_bytes())
    data["axes"]["M"] = rows
    data["chips"] = 2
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
    data["ops"] = [
        dict(kind="Scan", id="layers", count=36, feedback={"x": "out"}, body=data["ops"])
    ]
    graph = Graph.model_validate_json(json.dumps(data))
    machine = Machine(chips=2)
    limits = Limits(machine)
    region = Region.cut(graph, graph.bind({}).ops, limits, {})
    assert region
    layout = next(loop for loop in region.tiles(graph.extents, "F") if loop.tile["M"] == 256)
    frontier = Frontier()
    block: Block | None = None

    def ceiling() -> int:
        return block.cost if block else 1 << 60

    for stage in region.stages(layout):
        if not any(o.collective == Collective.ALL_REDUCE for o in stage.ops):
            continue
        for plan in Projection(stage, limits, region.common, {"F": 2}).layouts():
            for candidate in blocks(plan, layout, limits, frontier, ceiling):
                if candidate.cost < ceiling():
                    block = candidate
    assert block
    assert not frontier.counts["unresolved"]
    loop = block.loop
    assert loop.clock and loop.repeat == 36 and loop.shard == "F"
    assert sum(r.op.collective == Collective.ALL_REDUCE for r in block.rows) == 2
    assert all(
        t.space and t.space.chip.axes() == {"F"} for t in block.tensors.values() if "F" in t.axes
    )
    load = next(r.op.id for r in block.rows if r.op.inputs == ("w_qkv",))
    clock = loop.clock
    tiles = rows // 256
    pipe = Pipeline(block.rows, loop.repeat * tiles, limits, clock=clock, tiles=tiles)
    memory = pipe.memory()
    assert memory
    events, priority = pipe.graph(memory)
    assert any(isinstance(e.item, work.Link) for e in events.events)
    replay = simulate_fluid(events, machine, priority)
    assert isinstance(replay, Ok)
    spans, total = replay.value
    assert total.midpoint.microseconds == pytest.approx(block.timing.us)
    times = {
        (event.item.origin, dict(event.coord)["trip"]): span
        for event, span in zip(events.events, spans, strict=True)
    }
    for i in range(loop.repeat - 1):
        boundary = (i + 1) * tiles
        a, b = times["Down", boundary - 1], times[load, boundary]
        assert max(a.start.midpoint, b.start.midpoint) < min(a.end.midpoint, b.end.midpoint)
    first = next(r.op.id for r in block.rows if r.op.inputs == ("x",))
    store = next(r.op.id for r in block.rows if r.op.outputs == ("out",))
    for trip in range(tiles, loop.repeat * tiles):
        assert times[store, trip - tiles].end.midpoint <= times[first, trip].start.midpoint
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    assert result.proof.upper_us <= block.timing.us + 1e-6
    assert not result.counts.get("unresolved")
