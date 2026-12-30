import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.ir.fusion import variants
from furiosa_opt_scheduler.ir.graph import Graph, Stage
from furiosa_opt_scheduler.ir.plan import Method, Plan, PlanError, Undecided
from furiosa_opt_scheduler.ir.work import Ve
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.projection import Projection
from furiosa_opt_scheduler.search.space.tiles import Table, blocks
from furiosa_opt_scheduler.search.space.topology import Region


def chain(first: int, second: int, kind: str) -> Graph:
    fold = kind == "Fold"
    source = dict(id="Square" if fold else "FmaF", kind="Map", inputs=["x"], outputs=["tmp"])
    target = dict(id="Sum" if fold else "NegExp", kind=kind, inputs=["tmp"], outputs=["y"])
    reduction = dict(monoid=dict(op="+", identity=0), reduce_axes=["K"]) if fold else {}
    return Graph.model_validate_json(
        json.dumps(
            dict(
                chips=1,
                axes=dict(M=512, K=7 if fold else 8),
                tensors=[
                    dict(id=n, axes=["M"] if fold and n == "y" else ["M", "K"], dtype="f32")
                    for n in ("x", "tmp", "y")
                ],
                ops=[
                    dict(source, dtype="f32", stages=first),
                    dict(target, dtype="f32", stages=second, **reduction),
                ],
            )
        )
    )


@pytest.mark.parametrize("kind,second", [("Map", 2), ("Fold", 4)])
def test_one_command(kind: str, second: int) -> None:
    graph = chain(1, second, kind)
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    assert result.counts["variants"] == 2
    assert [o.fused for o in result.plan.ops if o.fused] == [(graph.ops[0].id,)]
    assert "tmp" not in {t.id for t in result.plan.tensors}
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    (block,) = Table.of(fixed).groups[0]
    commands = [i for row in block.rows for i in row.items if isinstance(i, Ve)]
    assert len(commands) == 1
    assert bool(commands[0].reduce_stages) == (kind == "Fold")
    with pytest.raises(PlanError):
        result.verify(chain(2, 1, "Map"))


@pytest.mark.parametrize("first,second", [(2, 1), (1, 1), (1 | 4, 2)])
def test_order_conflict(first: int, second: int) -> None:
    graph = chain(first, second, "Map")
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    assert result.counts["variants"] == 1
    assert len([op for op in result.plan.ops if op.method in (Method.MAIN, Method.SUB)]) == 2


def test_shared_value() -> None:
    data = json.loads(chain(Stage.ALU, Stage.SFU, "Map").model_dump_json())
    data["tensors"].append(dict(data["tensors"][-1], id="z"))
    data["ops"].append(dict(data["ops"][-1], id="other", outputs=["z"]))
    graph = Graph.model_validate_json(json.dumps(data))
    assert list(variants(graph)) == [graph]


def test_online_passes() -> None:
    """Each shifted exponential occupies one ordered pass, not two vector commands."""
    graph = Graph.model_validate_json(Path(__file__).with_name("attention.json").read_bytes())
    ops = {o.id.removeprefix("Attention_combine_"): o for o in graph.expand()[1]}
    for name in ("decay", "exp"):
        op = ops[name]
        assert (op.stages, op.linear, op.sfu) == (Stage.ALU | Stage.SFU, 1, 1)
    assert ops["max"].stages == Stage.REDUCE | Stage.CLIP
    assert ops["sum"].stages == Stage.REDUCE
    assert ops["weighted"].stages is None
    for name in ("normalizer", "output"):
        assert (ops[name].stages, ops[name].linear) == (Stage.ALU, 2)


def test_mask_pricing() -> None:
    """An explicit mask must include every priced special function."""
    data = json.loads(chain(Stage.ALU, Stage.SFU, "Map").model_dump_json())
    data["ops"][0]["sfu"] = 1
    with pytest.raises(ValidationError):
        Graph.model_validate_json(json.dumps(data))


def test_split_engines() -> None:
    graph = chain(Stage.ALU, Stage.SFU, "Map")
    limits = Limits(Machine())
    region = Region.cut(graph, graph.bind({}).ops, limits, {})
    assert region
    loop = next(region.tiles(graph.extents))
    plan = next(Projection(next(region.stages(loop)), limits, region.common, {}).layouts())
    pairs = {
        tuple(r.op.method for r in block.rows if r.op.id in {"FmaF", "NegExp"})
        for block in blocks(plan, loop, limits)
    }
    assert {(Method.MAIN, Method.SUB), (Method.SUB, Method.MAIN)} <= pairs


def test_zip_chain() -> None:
    data = json.loads(chain(Stage.ALU, Stage.SFU, "Map").model_dump_json())
    data["tensors"].extend(dict(data["tensors"][0], id=n) for n in ("b", "z"))
    data["ops"][0].update(kind="ZipWith", inputs=["x", "b"])
    data["ops"].append(dict(data["ops"][1], id="clip", inputs=["y"], outputs=["z"], stages=8))
    graph = Graph.model_validate_json(json.dumps(data))
    choices = list(variants(graph))
    assert sorted(len(g.ops) for g in choices) == [1, 2, 2, 3]
    (op,) = next(g for g in choices if len(g.ops) == 1).bind({}).ops
    assert (op.inputs, op.fused, op.sfu) == (("x", "b"), ("FmaF", "NegExp"), 1)


@pytest.mark.parametrize("mask", [-1, 0, 16])
def test_invalid_mask(mask: int) -> None:
    with pytest.raises(ValidationError):
        chain(mask, Stage.SFU, "Map")


def test_small_row_monotonicity() -> None:
    """Single-row gated feed-forward must not cost more than an eight-row batch."""
    monoid = dict(op="+", identity=0)

    def ff_graph(rows: int) -> Graph:
        tensors = [
            dict(id=i, axes=list(a), dtype=d, **({"memory": "Hbm"} if h else {}))
            for i, a, d, h in (
                ("x", "RH", "bf16", True),
                ("wg", "IH", "f8e4m3", True),
                ("wu", "IH", "f8e4m3", True),
                ("wd", "HI", "f8e4m3", True),
                ("g", "RI", "bf16", False),
                ("u", "RI", "bf16", False),
                ("p", "RI", "bf16", False),
                ("y", "RH", "bf16", True),
            )
        ]
        ops = [
            *[
                dict(
                    id=i,
                    kind="Fold",
                    inputs=[a, b],
                    outputs=[c],
                    dtype="bf16",
                    monoid=monoid,
                    reduce_axes=[r],
                    product="mul",
                )
                for i, a, b, c, r in (("gate", "x", "wg", "g", "H"), ("up", "x", "wu", "u", "H"))
            ],
            dict(id="act", kind="ZipWith", inputs=["g", "u"], outputs=["p"], dtype="bf16"),
            dict(
                id="down",
                kind="Fold",
                inputs=["p", "wd"],
                outputs=["y"],
                dtype="bf16",
                monoid=monoid,
                reduce_axes=["I"],
                product="mul",
            ),
        ]
        return Graph.model_validate_json(
            json.dumps(dict(chips=1, axes=dict(R=rows, H=6656, I=19968), tensors=tensors, ops=ops))
        )

    one, eight = solve(ff_graph(1)), solve(ff_graph(8))
    assert isinstance(one, Certificate) and isinstance(eight, Certificate)
    one.verify(ff_graph(1))
    eight.verify(ff_graph(8))
    assert one.proof.upper_us <= eight.proof.upper_us <= 385.0
