from dataclasses import replace
from pathlib import Path

import pytest
from test_fluid_contention import make_graph
from test_visa_program import (
    DRAM,
    MAIN,
    Json,
    W,
    alias,
    dma,
    document,
    fresh,
    modulo,
    parsed,
    stmt,
    write,
)

from furiosa_opt_scheduler.cli.direct import DirectOpts
from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.cost.visa_events import build_event_graph
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.visa.program import ProgCmd
from furiosa_opt_scheduler.ir.visa.schema import RawTensorOp
from furiosa_opt_scheduler.ir.visa.tu import lower_tu
from furiosa_opt_scheduler.ir.work import Dpe, Engine, Hbm, HbmDirection, Link, LinkKind, Te, Ve
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Err, Ok


def test_sparse_partition() -> None:
    digit = {"Padding": {"inner": {"Broadcast": {"size": 1}}, "padding": 16}}
    part = {"Pair": {"left": modulo(W, 16), "right": digit}}
    shape: Json = {"region": "Sram", "mappings": {"Partitioning": part, "InSlice": W}}
    graph = build_event_graph(parsed(document([dma(0, fresh(1), (DRAM, shape))])), {})
    assert isinstance(graph, Ok)
    item = graph.value.events[0].item
    assert isinstance(item, Hbm) and item.pe_mask == 0b1111


def test_disjoint_transfers() -> None:
    item = Hbm("read", 1048576, 256, HbmDirection.READ, Engine.TDMA, 1, 1, 64, pe_mask=1)
    result = simulate_fluid(make_graph((item, replace(item, pe_mask=16), item)), Machine())
    assert isinstance(result, Ok)
    (first, other, same), _ = result.value
    assert first.start.lower < other.start.lower < first.end.lower <= same.start.lower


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


def test_shuffle_payload() -> None:
    swap = {"source_chips": [1, 0], "input": 4, "result": 5, "dma_engine_type": "Pdma"}
    body = [
        stmt({"Decl": {"var": 1, "shape": DRAM, "element_type": "RawInt32"}}),
        alias(2, 1),
        dma(0, write(3, 2), (MAIN, DRAM)),
        alias(4, 3),
        stmt({"TensorOp": {"TensorDmaDramChipShuffle": swap}}),
    ]
    graph = build_event_graph(parsed(document(body, chip=2)), {})
    assert isinstance(graph, Ok)
    store, exchange = graph.value.events
    assert isinstance(store.item, Hbm) and isinstance(exchange.item, Link)
    assert exchange.item.bytes_count == 8192
    assert graph.value.edges == ((0, 1),)


def test_unique_store() -> None:
    lane = modulo(W, 64)
    source: Json = {
        "region": "Sram",
        "mappings": {"Partitioning": {"Broadcast": {"size": 32}}, "InSlice": lane},
    }
    store = dma(1, fresh(2), (source, {"region": "Dram", "mappings": {"InSlice": lane}}))
    graph = build_event_graph(parsed(document([store])), {})
    assert isinstance(graph, Ok)
    (event,) = graph.value.events
    assert isinstance(event.item, Hbm)
    assert (event.item.bytes_count, event.item.replicas) == (256, 1)


def test_transpose_access() -> None:
    shape = {"mappings": {"InSlice": W, "Access": modulo(W, 16)}}
    op = RawTensorOp.model_validate(
        {"args": {"transpose_args": {"te_input_shape": shape, "element_type": "Float8e4m3"}}}
    )
    (item,) = lower_tu(op, "transpose")
    assert isinstance(item, Te)
    assert item.slice_bytes == 2048 * 16


def test_indexed_write() -> None:
    scatter = {
        "args": {"indices_shape": DRAM, "updates_shape": MAIN, "element_type": "RawInt32"},
        "table": 1,
        "indices": 2,
        "updates": 3,
        "result": 4,
    }
    graph = build_event_graph(parsed(document([stmt({"TensorOp": {"DmaScatter": scatter}})])), {})
    assert isinstance(graph, Ok)
    (event,) = graph.value.events
    assert isinstance(event.item, Hbm)
    assert event.item.requests == 2048


@pytest.mark.parametrize(("main", "cycles"), [(True, 16384), (False, 32768)])
def test_fetch_width(main: bool, cycles: int) -> None:
    """A reduced output still requires every input packet on the selected DM port."""
    op = RawTensorOp.model_validate(
        {
            "args": {
                "fetch_args": {
                    "is_main_context": main,
                    "sram_input_shape": {
                        "region": "Sram",
                        "mappings": {"InSlice": {"Symbol": {"symbol": "N", "size": 32768}}},
                    },
                    "sram_input_element_type": "Float32",
                },
                "output_shape": MAIN,
                "output_element_type": "Float32",
                "ve_args": {"inter_slice": True},
            }
        }
    )
    result = simulate_fluid(make_graph(lower_tu(op, "reduce")), Machine())
    assert isinstance(result, Ok)
    assert result.value[1].lower.microseconds == pytest.approx(cycles / 2000)


def test_cast_width() -> None:
    op = RawTensorOp.model_validate(
        {
            "args": {
                "output_shape": MAIN,
                "output_element_type": "Bfloat16",
                "ve_args": {"vau": {"input_element_type": "Float32"}},
            }
        }
    )
    (item,) = lower_tu(op, "cast")
    assert isinstance(item, Ve)
    assert (item.dtype, item.commit_bytes) == (Scalar.F32, 8)
