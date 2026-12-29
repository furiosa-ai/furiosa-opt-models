from pathlib import Path

import pytest
from test_visa_program import DRAM, MAIN, branch, const, dma, document, fresh, loop, parsed, stmt

from furiosa_opt_scheduler.cli import ExitCode
from furiosa_opt_scheduler.cli.direct import DirectOpts, price
from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.cost.visa_events import build_event_graph
from furiosa_opt_scheduler.cost.visa_fold import price_resolved_stmts
from furiosa_opt_scheduler.ir.visa.program import ProgCmd, ProgFor, VisaProgram
from furiosa_opt_scheduler.ir.work import Engine, Hbm, HbmDirection, Link, LinkKind
from furiosa_opt_scheduler.machine import Interval, Machine
from furiosa_opt_scheduler.result import Err, Ok


def test_last_iteration() -> None:
    """The last iteration skips a read even when earlier iterations are folded."""
    read = dma(0, fresh(10), (DRAM, MAIN))
    next_index = {"BinaryOp": ["Add", {"Var": 1}, const(1)]}
    test = {"BinaryOp": ["Lt", next_index, const(8)]}
    prog = parsed(document([loop(1, const(8), [branch(test, ([read], []))])]))
    graph = build_event_graph(prog, {})
    assert isinstance(graph, Ok)
    assert len(graph.value.events) == 7
    reference = parsed(document([loop(1, const(7), [read])]))
    got = price_resolved_stmts(prog.body, Machine())
    expected = price_resolved_stmts(reference.body, Machine())
    assert isinstance(got, Ok) and isinstance(expected, Ok)
    assert got.value.total == expected.value.total


@pytest.mark.parametrize("rows, count", [(4, 2), (6, 0)])
def test_launch_extent(tmp_path: Path, rows: int, count: int) -> None:
    """Tensor inputs determine the trip count; scalar inputs select the branch."""
    read = dma(0, fresh(10), (DRAM, MAIN))
    load = stmt({"ScalarFromTensor": {"var": 3, "tensor": 18, "limit": 8}})
    extent = {"BinaryOp": ["Div", {"Var": 3}, const(2)]}
    test = {"BinaryOp": ["Le", {"Cast": {"operand": {"Var": 3}}}, {"Var": 5}]}
    body = loop(1, const(4), [read], extent=extent)
    visa = tmp_path / "kernel.json"
    visa.write_text(document([load, branch(test, ([body], []))]))
    result = DirectOpts(param=(f"18={rows}",), scalar=("5=4",)).load(visa)
    assert isinstance(result, Ok), result
    prog, runtime = result.value
    graph = build_event_graph(prog, {}, runtime)
    assert isinstance(graph, Ok)
    assert len(graph.value.events) == count


def test_runtime_expression() -> None:
    """A false runtime input excludes the only arm."""
    read = dma(0, fresh(10), (DRAM, MAIN))
    test = {"BinaryOp": ["Eq", {"Var": 5}, const(1)]}
    graph = build_event_graph(parsed(document([branch(test, ([read], []))])), {}, {5: False})
    assert isinstance(graph, Ok)
    assert not graph.value.events


def test_dead_deletion() -> None:
    """Deleting a dead branch with nested unbound control changes neither time endpoint."""
    read = dma(0, fresh(10), (DRAM, MAIN))
    dead = branch(
        {"BinaryOp": ["Eq", {"Var": 5}, const(0)]}, ([branch({"Var": 9}, ([read], []))], [])
    )
    totals: list[Interval] = []
    for body in ([dead, read], [read]):
        graph = build_event_graph(parsed(document(body)), {}, {5: 1})
        assert isinstance(graph, Ok) and len(graph.value.events) == 1
        cost = simulate_fluid(graph.value, Machine())
        assert isinstance(cost, Ok)
        totals.append(cost.value[1])
    assert totals[0] == totals[1] != Interval.ZERO


def test_dead_extent() -> None:
    read = dma(0, fresh(10), (DRAM, MAIN))
    nested = loop(3, {"Var": 8}, [read])
    program = parsed(document([branch({"Var": 5}, ([nested], []))]))
    result = build_event_graph(program, {}, {5: 0})
    assert isinstance(result, Ok) and not result.value.events
    assert isinstance(build_event_graph(program, {}, {5: 1}), Err)


def test_trip_ambiguity(tmp_path: Path) -> None:
    """Equal trip counts need not select the same branch or require the same DM."""
    load = stmt({"ScalarFromTensor": {"var": 3, "tensor": 18, "limit": 8}})
    extent = {"BinaryOp": ["Div", {"Var": 3}, const(2)]}
    test = {"BinaryOp": ["Eq", {"Var": 3}, const(4)]}
    read = dma(0, fresh(10), (DRAM, MAIN))
    body = loop(1, const(4), [branch(test, ([], [read]))], extent=extent)
    visa = tmp_path / "kernel.json"
    visa.write_text(document([load, body]))
    missing = price(dump_visa=visa, opts=DirectOpts(trip=("1=2",)))
    assert isinstance(missing, Err) and missing.error.code is ExitCode.INPUT_ERROR
    assert "18" in missing.error.message
    for value, expected in ((4, 0), (5, 512 * 256)):
        result = DirectOpts(param=(f"18={value}",)).load(visa)
        assert isinstance(result, Ok)
        graph = build_event_graph(result.value[0], {})
        assert isinstance(graph, Ok) and graph.value.memory.dm == expected
    assert isinstance(price(dump_visa=visa, opts=DirectOpts(trip=("1=0",))), Ok)


def test_nested_extent() -> None:
    """The enclosing index bounds each inner loop, including the zero-trip prefix."""
    read = dma(0, fresh(10), (DRAM, MAIN))
    inner = loop(2, {"Var": 1}, [read])
    prog = parsed(document([loop(1, const(4), [inner])]))
    graph = build_event_graph(prog, {})
    assert isinstance(graph, Ok)
    assert [e.coord for e in graph.value.events] == [
        (("v1", i), ("v2", j)) for i in range(4) for j in range(i)
    ]


def test_empty_range() -> None:
    """A zero-width range still bounds an extent computed from an enclosing index."""
    inner = loop(2, const(0), [], extent={"Var": 1})
    prog = parsed(document([loop(1, const(2), [inner])]))
    assert isinstance(build_event_graph(prog, {}), Err)


def test_binding_precedence(tmp_path: Path) -> None:
    """An explicit trip count overrides an extent, and a scalar overrides its tensor."""
    read = dma(0, fresh(10), (DRAM, MAIN))
    load = stmt({"ScalarFromTensor": {"var": 3, "tensor": 18, "limit": 8}})
    test = {"BinaryOp": ["Eq", {"Var": 3}, const(2)]}
    body = loop(1, const(8), [read], extent={"Var": 3})
    visa = tmp_path / "kernel.json"
    visa.write_text(document([load, branch(test, ([body], []))]))
    opts = DirectOpts(param=("18=4",), scalar=("3=2",), trip=("1=1",))
    result = opts.load(visa)
    assert isinstance(result, Ok)
    graph = build_event_graph(result.value[0], {})
    assert isinstance(graph, Ok)
    assert len(graph.value.events) == 1


def test_inactive_loop() -> None:
    """Folding skips the unreachable body even when its nested loops require bindings."""
    inner = loop(2, {"Var": 1}, [dma(0, fresh(10), (DRAM, MAIN))])
    outer = loop(1, const(8), [inner])
    prog = parsed(document([loop(0, const(0), [outer])]))
    result = price_resolved_stmts(prog.body, Machine())
    assert isinstance(result, Ok)
    assert result.value.total == Interval.ZERO


def test_nested_multicast() -> None:
    """Nested transfers share the DMA channel with the enclosing loop."""
    local = Hbm("store", 655360, 1280, HbmDirection.WRITE, Engine.TDMA)
    peer = Link("peer", 655360, 2, LinkKind.ALL_GATHER, Engine.TDMA)
    send = ProgCmd(1, "send", (), (local, peer))
    read = ProgCmd(2, "read", (), (Hbm("load", 4194304, 4096, HbmDirection.READ, Engine.TDMA),))
    body = (ProgFor(0, 6, (ProgFor(1, 4, (send,)), read)),)
    machine = Machine(chips=2)
    graph = build_event_graph(VisaProgram("kernel", 2, (), body), {})
    assert isinstance(graph, Ok)
    reference = simulate_fluid(graph.value, machine)
    folded = price_resolved_stmts(body, machine)
    assert isinstance(reference, Ok) and isinstance(folded, Ok)
    assert folded.value.total.midpoint.microseconds == pytest.approx(
        reference.value[1].midpoint.microseconds
    )
