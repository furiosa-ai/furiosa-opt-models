from __future__ import annotations

import math
from typing import TypeGuard

import pytest
from test_visa_program import (
    DRAM,
    DTYPE_BYTES,
    MAIN,
    PROD_ARM0,
    Json,
    branch,
    const,
    dma,
    document,
    error_of,
    fresh,
    graph_of,
    loop,
    stmt,
    tu,
)

from furiosa_opt_scheduler.cost.events import EventGraph
from furiosa_opt_scheduler.cost.visa_events import check_acyclic
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.visa.program import (
    parse_visa_program,
)
from furiosa_opt_scheduler.result import Err, Ok


@pytest.mark.parametrize(
    ("bad", "name"),
    [
        (stmt({"TensorOp": {"Teleport": {"args": {}, "input": 0, "result": 1}}}), "Teleport"),
        (stmt({"Goto": {"target": 3}}), "Goto"),
        (stmt({"TensorOp": {"DmaGather": {"args": {}, "table": 0, "indices": 1}}}), "DmaGather"),
        (stmt({"Alias": {"var": 4}}), "Alias"),
    ],
)
def test_unknown_statement(bad: Json, name: str) -> None:
    """No statement is dropped silently, including one inside an arm that may not be taken."""
    assert name in error_of(document([bad]))
    assert name in error_of(document([branch({"Var": 1}, ([], [bad]))]))


def test_invalid_document() -> None:
    """Invalid JSON and an empty function map are boundary errors, not exceptions."""
    assert isinstance(parse_visa_program("{"), Err)
    assert isinstance(parse_visa_program('{"functions": {}}'), Err)


def test_dependency_cycle() -> None:
    """A dependency cycle is an error; an acyclic graph passes through unchanged."""
    events = graph_of(PROD_ARM0, runtime={0: True}).events[:2]
    good = EventGraph(events, ((0, 1),))
    assert check_acyclic(good) == Ok(good)
    assert check_acyclic(EventGraph(events, ((0, 1), (1, 0)))) == Err("cycle in EventGraph")


def recount(body: list[Json]) -> tuple[int, int, int]:
    """Counts `(macs, vector ops, dma bytes)` straight from the JSON, without the lowering."""

    def is_map(value: object) -> TypeGuard[Json]:
        return isinstance(value, dict)

    def is_list(value: object) -> TypeGuard[list[object]]:
        return isinstance(value, list)

    def field(node: object, *keys: str) -> object:
        for key in keys:
            assert is_map(node)
            node = node[key]
        return node

    def number(node: object, *keys: str) -> int:
        value = field(node, *keys)
        assert isinstance(value, int)
        return value

    def size(node: object) -> int:
        assert is_map(node)
        ((tag, value),) = node.items()
        if tag in ("Symbol", "Broadcast"):
            return number(value, "size")
        inner = size(field(value, "inner"))
        return -(-inner // number(value, "stride")) if tag == "Stride" else number(value, "modulo")

    def elements(shape: object) -> int:
        maps = field(shape, "mappings")
        assert is_map(maps)
        return math.prod(size(node) for node in maps.values())

    macs = ops = moved = 0
    for st in body:
        kind = st["kind"]
        assert is_map(kind)
        if "For" in kind:
            trips = number(kind["For"], "end", "Const", "Int", "U64")
            statements = field(kind["For"], "inner")
            assert is_list(statements)
            inner: list[Json] = []
            for child in statements:
                assert is_map(child)
                inner.append(child)
            dots, vectors, transfers = recount(inner)
            macs += trips * dots
            ops += trips * vectors
            moved += trips * transfers
        tensors = kind.get("TensorOp", {})
        assert is_map(tensors)
        for tag, op in tensors.items():
            args = field(op, "args")
            assert is_map(args)
            if tag == "Dma":
                dtype = args["input_element_type"]
                assert isinstance(dtype, str)
                moved += elements(args["input_shape"]) * DTYPE_BYTES[dtype]
            elif args.get("contraction_args"):
                macs += elements(field(args, "contraction_args", "computation_shape"))
            else:
                levels = field(args, "ve_args", "vau", "input_shape", "shape")
                assert is_list(levels)
                factors: list[int] = []
                for level in levels:
                    assert is_list(level) and is_list(level[1])
                    factors.extend(number(ax, "Axis", "axis", "size") for ax in level[1])
                ops += math.prod(factors)
    return macs, ops, moved


def test_independent_recount() -> None:
    """MACs, vector ops, and DMA bytes over nested loops equal a recount of the raw JSON."""
    dot: Json = {
        "args": {
            "contraction_args": {"computation_shape": MAIN, "input_element_type": "Int8"},
            "output_shape": MAIN, "output_element_type": "RawInt32",
        },
        "inputs": {"sram_input": 10, "vrf_inputs": [], "scalar_inputs": []},
        "output": fresh(12),
    }  # fmt: skip
    inner = [stmt({"TensorOp": {"Tu": dot}}), tu(12, 13, main=False, line=4)]
    body = [
        dma(0, fresh(10), (DRAM, MAIN)),
        loop(1, const(3), [loop(2, const(2), inner), dma(10, fresh(14), (MAIN, DRAM))]),
    ]
    items = [ev.item for ev in graph_of(document(body)).events]
    macs = sum(it.macs for it in items if isinstance(it, wk.Dpe))
    ops = sum(it.ops for it in items if isinstance(it, wk.Ve))
    moved = sum(it.bytes_count for it in items if isinstance(it, wk.Hbm))
    assert (macs, ops, moved) == recount(body) == (6 * 2048, 6 * 2048, 4 * 8192)
