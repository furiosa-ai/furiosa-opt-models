from pathlib import Path

from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.optimization.csp.joint_modulo import Alternative, Joint, Task
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.topology import Region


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
    assert problem.exclude(result.choice)
    second = problem.solve()
    assert second and second.clock.ii == 2500


def test_layer_feedback() -> None:
    """A renamed context axis permits a full layer, not an independent row tile."""
    graph = Graph.model_validate_json(Path(__file__).with_name("qwen3_1layer.json").read_bytes())
    region = Region.cut(graph, graph.bind({}).ops, Limits(Machine(chips=graph.chips)), {})
    assert region and graph.layers
    (loop,) = region.tiles(graph.extents)
    assert loop.repeat == graph.layers.count
    assert loop.tile[loop.axis] == graph.extents[loop.axis]


def test_score_precision() -> None:
    """The online block preserves FP32 scores and separate BF16 attention weights."""
    graph = Graph.model_validate_json(Path(__file__).with_name("h3_block.json").read_bytes())
    types = {t.id: t.dtype for t in graph.bind({}).tensors}
    assert types["scores"].value == "f32"
    assert types["Attention_weights"].value == "bf16"
