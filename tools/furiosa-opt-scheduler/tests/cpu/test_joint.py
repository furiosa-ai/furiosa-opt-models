import json
from pathlib import Path

import pytest

from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.plan import Collective, Partition, Plan, PlanError, Undecided
from furiosa_opt_scheduler.ir.work import Link, LinkKind
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.optimization.csp.joint_modulo import Alternative, Joint, Task
from furiosa_opt_scheduler.optimization.csp.launch import Launch
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.projection import splits
from furiosa_opt_scheduler.search.space.topology import Region
from furiosa_opt_scheduler.search.space.transitions import Transition
from furiosa_opt_scheduler.search.synthesis import cuts, synthesize


def test_region_shards() -> None:
    data = {
        "chips": 2,
        "axes": {"a": 512, "b": 512, "k": 65536},
        "tensors": [
            dict(id=name, axes=list(axes), dtype="bf16")
            for name, axes in [("x", "ak"), ("y", "a"), ("w", "ab"), ("z", "b")]
        ],
        "ops": [
            dict(
                id=name,
                kind="Fold",
                monoid={"op": "+", "identity": 0},
                inputs=list(inputs),
                outputs=[output],
                reduce_axes=[axis],
                dtype="bf16",
            )
            for name, inputs, output, axis in [("first", "x", "y", "k"), ("last", "yw", "z", "a")]
        ],
    }
    graph = Graph.model_validate_json(json.dumps(data))
    result = synthesize(graph, {})
    result.verify(graph)
    assert result.proof.upper_us * 1e6 < result.counts["seed_ps"]
    assert [loop.shard for loop in result.plan.loops] == ["a", None, "b"]
    assert any(op.collective == Collective.ALL_GATHER for op in result.plan.ops)


def test_exchange_payload() -> None:
    limits = Limits(Machine(4))
    graph = Graph.model_validate_json(Path(__file__).with_name("h3_block.json").read_bytes())
    tensor = next(t for t in graph.bind({}).tensors if t.id == "query")
    src, dst = (limits.partition(tensor.axes, Partition(chip={a: 4})) for a in ("Q", "Heads"))
    assert src and dst
    edge = Transition(tensor, src, dst)
    block = edge.price(limits)
    assert block
    (link,) = block.rows[0].items
    assert isinstance(link, Link) and link.kind == LinkKind.ALL_TO_ALL
    assert link.bytes_count == tensor.volume * 3 // 16
    plan = Plan[Undecided].model_validate_json(edge.plan(limits).model_dump_json())
    with pytest.raises(PlanError):
        edge.check(limits, plan.loops[0].model_copy(update={"repeat": 2}), plan.ops)


def test_finite_launch() -> None:
    """Two trips favor a shorter chain even when the independent engine takes longer."""
    tasks = [
        Task("a", [Alternative(2000, 1, {"x": 0}), Alternative(500, 1, {"x": 1})], {}),
        Task("b", [Alternative(2000, 2, {})], {"a": 0}),
        Task("c", [Alternative(2000, 4, {"x": 0}), Alternative(2500, 4, {"x": 1})], {}),
    ]
    result = Joint(tasks, (), launch=Launch(2)).solve()
    assert result and result.choice == (1, 0, 1)
    assert result.clock.ii == 2500 and result.lower_ps == 5000
    assert Joint(tasks, (), launch=Launch(2)).solve(ceiling=5000) is None


def test_group_cost() -> None:
    """Drain pays each boundary per group; a pipeline overlaps adjacent boundaries."""
    tasks = [
        Task("load", [Alternative(0, 0, {}, before=400)], {}),
        Task("body", [Alternative(500, 1, {})], {}),
        Task("store", [Alternative(0, 0, {}, after=100)], {}, tail=("body",)),
    ]
    for launch, expected in [
        (Launch(2, 2, "Drain"), 3000),
        (Launch(2, 2, "Pipeline"), 2500),
        (Launch(2, 2), 2500),
    ]:
        result = Joint(tasks, (), launch=launch).solve()
        assert result and result.lower_ps == expected


def test_tied_launches() -> None:
    """Excluding equal-cost assignments preserves every remaining binding."""
    choices = [Alternative(500, 1, {"x": i}) for i in range(12)]
    joint = Joint([Task("body", choices, {})], (), launch=Launch(2, 2))
    seen: set[int] = set()
    while result := joint.solve():
        seen.add(result.choice[0])
        assert joint.exclude(result)
    assert seen == set(range(len(choices)))


def test_endpoint_backlog() -> None:
    """The slow endpoint queues behind the same lock while the fast one waits for release."""
    task = Task("body", [Alternative(1000, 1, {}, endpoints=(800, 1200))], {})
    result = Joint([task], (), launch=Launch(3)).solve()
    assert result and result.lower_ps == (2800 + 3600) // 2


def test_delayed_consumer() -> None:
    """Backlog delays the final dependent store even on a separate engine."""
    tasks = [
        Task("body", [Alternative(1000, 1, {}, endpoints=(800, 1200))], {}),
        Task("store", [Alternative(0, 0, {}, after=500)], {}, tail=("body",)),
    ]
    result = Joint(tasks, (), launch=Launch(3)).solve()
    assert result and result.lower_ps == (2800 + 3600) // 2 + 500


def test_store_contention() -> None:
    tasks = [
        Task("body", [Alternative(1000, 1, {})], {}),
        Task("a", [Alternative(0, 2, {}, after=400)], {}, tail=("body",)),
        Task("b", [Alternative(0, 2, {}, after=600)], {}, tail=("body",)),
    ]
    joint = Joint(tasks, (), launch=Launch(3))
    result = joint.solve()
    assert result and result.lower_ps == 4000
    assert joint.solve(4000) is None


def test_delayed_clique() -> None:
    tasks = [
        Task("load", [Alternative(500, 1, {})], {}),
        Task("a", [Alternative(500, 2, {}, endpoints=(300, 700))], {"load": 0}),
        Task("b", [Alternative(500, 2, {}, endpoints=(300, 700))], {"load": 0}),
    ]
    joint = Joint(tasks, (), launch=Launch(4))
    result = joint.solve()
    assert result and result.lower_ps == (4300 + 6100) // 2
    assert joint.solve(5200) is None


def test_clique_consumer() -> None:
    tasks = [
        Task("a", [Alternative(500, 2, {}, endpoints=(300, 700))], {}),
        Task("b", [Alternative(500, 2, {}, endpoints=(300, 700))], {}),
        Task("join", [Alternative(0, 0, {}, after=900)], {}, tail=("a", "b")),
    ]
    joint = Joint(tasks, (), launch=Launch(4))
    assert joint.solve(5600) is None


def test_joint_ceiling() -> None:
    tasks = [Task(n, [Alternative(ps, 1, {})], {}) for n, ps in [("a", 1000), ("b", 500)]]
    joint = Joint(tasks, (), launch=Launch(2))
    assert joint.solve(3000) is None
    assert joint.solve() is None
    with pytest.raises(PlanError):
        joint.solve(3001)
    fresh = Joint(tasks, (), launch=Launch(2)).solve(3001)
    assert fresh and fresh.lower_ps == 3000


def test_canonical_clock() -> None:
    """Tied launches issue the short job first and visit each binding once."""
    tasks = [
        Task("a", [Alternative(1000, 1, {"x": i}) for i in range(2)], {}),
        Task("b", [Alternative(500, 1, {})], {}),
    ]
    joint = Joint(tasks, (), launch=Launch(2))
    first = joint.solve()
    assert first and joint.exclude(first)
    second = joint.solve(3001)
    assert second and second.choice != first.choice
    for result in (first, second):
        assert result.clock.positions["b"].start(result.clock.ii) == 0
    assert joint.exclude(second) and joint.solve() is None


def test_joint_period() -> None:
    """Placement, live copies and shared locks constrain the best compatible engine pair."""
    producer = Task(
        "produce",
        [
            Alternative(500, 1, {"x": 0}, (5,)),
            Alternative(1000, 1, {"x": 1}, (2,)),
            Alternative(1500, 2, {"x": 1}, (2,)),
        ],
        {},
    )
    consumer = Task(
        "consume",
        [Alternative(500, 2, {"x": 0}), Alternative(1500, 1, {"x": 1})],
        {"produce": 0},
    )
    problem = Joint([producer, consumer], (4,))
    result = problem.solve()
    assert result and result.choice == (2, 1)
    assert result.clock.ii == 1500
    assert result.clock.positions["produce"].slots == 2
    assert problem.master.add_nogood(result.choice)
    second = problem.solve()
    assert second and second.clock.ii == 2500


def test_layer_feedback() -> None:
    """A renamed context axis permits a full layer, not an independent row tile."""
    graph = Graph.model_validate_json(Path(__file__).with_name("qwen3_1layer.json").read_bytes())
    region = Region.cut(graph, graph.bind({}).ops, Limits(Machine(chips=graph.chips)), {})
    assert region and graph.scan
    (loop,) = region.tiles(graph.extents)
    assert loop.repeat == graph.scan.count
    assert loop.tile[loop.axis] == graph.extents[loop.axis]
    result = synthesize(graph, {})
    result.verify(graph)
    storage = {t.id: t.space for t in result.plan.tensors}
    assert all(storage[a] == storage[b] for a, b in graph.scan.feedback.items())


def test_score_precision() -> None:
    """The online block preserves FP32 scores and separate BF16 attention weights."""
    graph = Graph.model_validate_json(Path(__file__).with_name("h3_block.json").read_bytes())
    types = {t.id: t.dtype for t in graph.bind({}).tensors}
    assert types["scores"].value == "f32"
    assert types["Attention_weights"].value == "bf16"


def test_indivisible_fold() -> None:
    """No intermediate cut can split the operations sharing a carried reduction."""
    graph = Graph.model_validate_json(Path(__file__).with_name("attention.json").read_bytes())
    order = graph.bind({}).ops
    assert cuts(graph, order) == [
        frozenset(),
        frozenset({order[0].id}),
        frozenset(op.id for op in order),
    ]


def test_shard_work() -> None:
    graph = Graph.model_validate_json(Path(__file__).with_name("h3_block.json").read_bytes())
    first = next(splits(graph, {}))
    assert first.keys() <= {"Heads", "D"} and first


def test_final_state() -> None:
    graph = Graph.model_validate_json(Path(__file__).with_name("h3_block.json").read_bytes())
    order = graph.bind({}).ops
    names = Region.members(order, "K", graph.carries["K"]) | {"Score"}
    region = Region.cut(graph, tuple(o for o in order if o.id in names), Limits(Machine(4)), {})
    assert region
    loop = next(t for t in region.tiles(graph.extents) if t.tile["K"] != graph.extents["K"])
    plan = next(region.stages(loop))
    assert next(o for o in plan.ops if o.id == "Mean").phase == "after"


def test_packet_tiles() -> None:
    graph = Graph.model_validate_json(Path(__file__).with_name("h3_block.json").read_bytes())
    order = graph.bind({}).ops
    names = Region.members(order, "K", graph.carries["K"]) | {"Score"}
    region = Region.cut(graph, tuple(o for o in order if o.id in names), Limits(Machine(4)), {})
    assert region
    first = next(region.tiles(graph.extents, "Heads"))
    assert {2560, 4096} <= set(first.sizes["K"])
    assert {56, 64} <= set(first.sizes["Heads"])
    stages = list(region.stages(first))
    assert {
        len(o.outputs) for s in stages for o in s.ops if o.id == "Attention_combine_weighted"
    } == {1, 2}
