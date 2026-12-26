from pathlib import Path

import pytest
from test_visa_program import DRAM, MAIN, Json, W, alias, dma, document, fresh, modulo, parsed, stmt

from furiosa_opt_scheduler.cli.direct import DirectOpts
from furiosa_opt_scheduler.cost.visa_events import build_event_graph
from furiosa_opt_scheduler.ir.visa.program import ProgCmd
from furiosa_opt_scheduler.ir.visa.schema import RawTensorOp
from furiosa_opt_scheduler.ir.visa.tu import lower_tu
from furiosa_opt_scheduler.ir.work import Dpe, Engine, Hbm, Link, LinkKind
from furiosa_opt_scheduler.result import Err, Ok


@pytest.mark.parametrize(
    ("opts", "count"),
    [
        (DirectOpts(), 2048),
        (DirectOpts(param=("4=128",)), 128),
        (DirectOpts(param=("5=0",)), 0),
        (DirectOpts(scalar=("4=32",)), 32),
        (DirectOpts(param=("4=2049",)), None),
        (DirectOpts(scalar=("4=-1",)), None),
    ],
)
def test_live_gather(tmp_path: Path, opts: DirectOpts, count: int | None) -> None:
    """The launch changes gathered rows and request count, not destination capacity."""
    gather: Json = {
        "args": {"indices_shape": DRAM, "values_shape": MAIN, "element_type": "RawInt32"},
        "table": 1,
        "indices": 2,
        "output": fresh(6),
    }
    if opts.scalar:
        gather["valid_length"] = 4
    else:
        gather["prefix"] = {"lengths": 5}
    path = tmp_path / "launch.json"
    path.write_text(document([alias(5, 4), stmt({"TensorOp": {"DmaGather": gather}})]))
    loaded = opts.load(path)
    if count is None:
        assert isinstance(loaded, Err)
        return
    assert isinstance(loaded, Ok)
    (cmd,) = loaded.value[0].body
    assert isinstance(cmd, ProgCmd)
    (item,) = cmd.items
    assert isinstance(item, Hbm)
    assert (item.requests, item.bytes_count, cmd.dm_bytes) == (count, count * 4, 512 * 256)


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
