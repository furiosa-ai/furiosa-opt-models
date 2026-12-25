from test_visa_program import MAIN, Json, W, dma, document, fresh, modulo, parsed

from furiosa_opt_scheduler.cost.visa_events import build_event_graph
from furiosa_opt_scheduler.ir.visa.schema import RawTensorOp
from furiosa_opt_scheduler.ir.visa.tu import lower_tu
from furiosa_opt_scheduler.ir.work import Dpe, Engine, Link, LinkKind
from furiosa_opt_scheduler.result import Ok


def test_streamed_operand() -> None:
    """A broadcast streams one DM operand per MAC row group, with no vector operation."""
    op = RawTensorOp.model_validate(
        {
            "args": {
                "fetch_args": {
                    "sram_input_shape": MAIN,
                    "sram_input_element_type": "Bfloat16",
                    "broadcast_kind": {"Dim0Broadcast": {"dim0_volume": 1, "dim1_volume": 32}},
                },
                "contraction_args": {
                    "computation_shape": {
                        "mappings": {"TrfMacRows": modulo(W, 8), "InSlice": W},
                    },
                    "input_element_type": "Bfloat16",
                },
                "ve_args": {"vau": None, "vru": None},
            },
        }
    )
    (score,) = lower_tu(op, "score")
    assert isinstance(score, Dpe)
    assert (score.read_bytes, score.fetch_packets, score.occupies_ve) == (4096, 32, False)


def test_peer_exchange() -> None:
    """Swapping the chip and local peer axes sends only the remote shards."""
    source: Json = {"Symbol": {"symbol": "S", "size": 4}}
    target: Json = {"Symbol": {"symbol": "T", "size": 4}}

    def shard(chip: Json, peer: Json) -> Json:
        local = {"Pair": {"left": peer, "right": W}}
        return {"region": "Dram", "mappings": {"Chip": chip, "InSlice": local}}

    shapes = shard(source, target), shard(target, source)
    program = parsed(document([dma(0, fresh(1), shapes)], chip=4))
    graph = build_event_graph(program, {})
    assert isinstance(graph, Ok)
    (event,) = graph.value.events
    link = event.item
    assert isinstance(link, Link)
    assert (link.kind, link.bytes_count, link.channel) == (
        LinkKind.ALL_TO_ALL,
        3 * 8192,
        Engine.TDMA,
    )
