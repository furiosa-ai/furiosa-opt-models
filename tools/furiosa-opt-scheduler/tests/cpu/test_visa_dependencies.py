from __future__ import annotations

import pytest
from test_visa_program import (
    CAPTURE,
    DRAM,
    MAIN,
    PROD_ARM0,
    PROD_ARM1,
    Json,
    alias,
    branch,
    const,
    dma,
    document,
    error_of,
    flat_cmds,
    flat_items,
    fresh,
    graph_of,
    load,
    loop,
    parsed,
    phi,
    stmt,
    tu,
    write,
)

from furiosa_opt_scheduler.cost.visa_events import build_event_graph
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.visa.program import (
    ProgBranch,
    ProgCmd,
    ProgFor,
    parse_visa_program,
    resolve_program,
)
from furiosa_opt_scheduler.result import Err, Ok


def test_named_branch() -> None:
    """A scoped `ScalarLoad` names its `Branch`; the nested runtime branch stays unnamed."""
    prog = parsed(CAPTURE)
    assert (prog.function, prog.chips, prog.choices) == ("kernel", 1, ("strategy",))
    top = [st for st in prog.body if isinstance(st, ProgBranch)]
    assert [(br.choice, br.cond_var) for br in top] == [("strategy", 0)]
    for arm, unit in ((top[0].then_body, wk.ComputeUnit.MAIN), (top[0].else_body, "Sub")):
        assert [(b.choice, b.cond_var) for b in arm if isinstance(b, ProgBranch)] == [(None, 1)]
        ves = [it for it in flat_items(arm) if isinstance(it, wk.Ve)]
        assert [ve.unit for ve in ves] == [wk.ComputeUnit(unit)] * 2
    assert top[0].phis == ((36, 27, 35),)


def test_shared_choice() -> None:
    """`choices` keeps first-seen order without duplicates, whatever statement carries the tag."""
    empty: tuple[list[Json], list[Json]] = ([], [])
    tagged = branch({"Var": 9}, empty)
    tagged["metadata"] = {"operator": {"scopes": ["choice:tile", "op:3"]}}
    body = [
        load(0, 2, ("choice:strategy",)), branch({"Var": 0}, empty),
        load(1, 3, ("choice:strategy", "op:4")), branch({"Var": 1}, empty), tagged,
    ]  # fmt: skip
    prog = parsed(document(body, chip=4))
    assert (prog.chips, prog.choices) == (4, ("strategy", "tile"))
    named = [st.choice for st in prog.body if isinstance(st, ProgBranch)]
    assert named == ["strategy", "strategy", "tile"]


@pytest.mark.parametrize(("pick", "prod"), [(True, PROD_ARM0), (False, PROD_ARM1)])
def test_resolved_arm(pick: bool, prod: str) -> None:
    """Resolving a choice gives the one-arm program: same work, order, sizes, and dependencies."""
    resolved = resolve_program(parsed(CAPTURE), {"strategy": pick})
    assert isinstance(resolved, Ok)
    assert not any(isinstance(st, ProgBranch) and st.choice for st in resolved.value)
    want = parsed(prod)
    assert flat_items(resolved.value) == flat_items(want.body)
    assert [c.dm_bytes for c in flat_cmds(resolved.value) if c.items] == [
        c.dm_bytes for c in flat_cmds(want.body) if c.items
    ]
    for run in (True, False):
        got = graph_of(CAPTURE, {"strategy": pick}, {1: run})
        exact = graph_of(prod, runtime={0: run})
        assert [ev.item for ev in got.events] == [ev.item for ev in exact.events]
        assert (got.edges, got.memory) == (exact.edges, exact.memory)
        assert got.edges == tuple((i, i + 1) for i in range(len(got.events) - 1))


def test_missing_binding() -> None:
    """A partial assignment never falls back to an arm."""
    prog = parsed(CAPTURE)
    for result in (resolve_program(prog, {}), build_event_graph(prog, {"other": True})):
        assert isinstance(result, Err)
        assert "strategy" in result.error


@pytest.mark.parametrize(
    "condition",
    [{"UnaryOp": ["Not", {"Var": 0}]}, {"BinaryOp": ["Lt", {"Var": 5}, {"Var": 0}]}],
)
def test_derived_condition(condition: Json) -> None:
    """A branch that depends on a choice through an expression is not a runtime branch."""
    body = [load(0, 2, ("choice:strategy",)), branch(condition, ([], []))]
    assert "strategy" in error_of(document(body))


def test_unbound_branch() -> None:
    """A reachable predicate must identify all missing inputs instead of guessing an arm."""
    one = [dma(0, fresh(10), (DRAM, MAIN))]
    three = [loop(1, const(3), [dma(0, fresh(11), (DRAM, MAIN))])]
    computed: Json = {"BinaryOp": ["Lt", {"Var": 5}, {"Var": 7}]}
    empty: list[Json] = []
    for arms in ((empty, one), (one, empty), (one, three), (three, one)):
        result = build_event_graph(parsed(document([branch(computed, arms)])), {})
        assert isinstance(result, Err)
        assert "BindingError" in result.error and "[5, 7]" in result.error
    body = document([branch({"Var": 7}, (one, three))])
    assert [len(graph_of(body, runtime={7: run}).events) for run in (True, False)] == [1, 3]


def test_distinct_namespaces() -> None:
    """Scalar `0`, loop variable `5`, and scalar operands create no tensor dependency."""
    scalars: Json = {"reduce_depth": {"Var": 5}, "extent": {"Scalar": {"Var": 0}}}
    body = [
        load(0, 2),
        dma(7, fresh(5), (DRAM, MAIN)),
        tu(6, 8, main=True, line=2, inputs=scalars),
        branch({"Var": 0}, ([dma(0, fresh(9), (DRAM, MAIN))], [])),
    ]
    prog = parsed(document(body))
    assert [cmd.uses for cmd in flat_cmds(prog.body)] == [(2,), (7,), (6,), (0,)]
    assert graph_of(document(body), runtime={0: True}).edges == ()


def test_operand_roles() -> None:
    """VRF, TRF, scalar-SRAM, gather-table, and per-cluster count operands are tensor reads."""
    roles: Json = {
        "interleaved_input": 11, "vrf_inputs": [12, 13], "trf_input": 14,
        "scalar_inputs": [15], "gather_table": 16, "extent": {"Cluster": 17},
    }  # fmt: skip
    (cmd,) = flat_cmds(parsed(document([tu(10, 20, main=True, line=1, inputs=roles)])).body)
    assert sorted(cmd.uses) == list(range(10, 18))
    assert (cmd.defs, cmd.mutates) == ((20,), ())


def test_gather_dependency() -> None:
    """Gather waits for Scatter through the table carried out of a loop."""
    scatter: Json = {
        "args": {"updates_shape": MAIN, "element_type": "RawInt32"},
        "table": 10,
        "indices": 1,
        "updates": 2,
        "result": 11,
    }
    gather: Json = {
        "args": {"values_shape": MAIN, "element_type": "RawInt32"},
        "table": 20,
        "indices": 3,
        "output": fresh(21),
    }
    raw = document(
        [
            loop(0, const(1), [stmt({"TensorOp": {"DmaScatter": scatter}})], phi(20, 9, 11)),
            stmt({"TensorOp": {"DmaGather": gather}}),
        ]
    )
    writer, reader = flat_cmds(parsed(raw).body)
    assert writer.mutates == (10,) and 10 not in writer.uses
    assert graph_of(raw).edges == ((0, 1),)
    assert set(reader.uses) == {3, 20}


def test_mutable_alias() -> None:
    """Views share their root: a write waits for earlier readers and writers, reads for writes."""
    body = [
        dma(0, fresh(10), (DRAM, MAIN)),
        alias(11, 10), tu(11, 12, main=True, line=2),
        alias(13, 10, "AliasMut"), dma(1, write(14, 13), (DRAM, MAIN)),
        alias(15, 14, "AliasMut"), dma(2, write(16, 15), (DRAM, MAIN)),
        alias(17, 16), tu(17, 18, main=True, line=3),
    ]  # fmt: skip
    prog = parsed(document(body))
    cmds = flat_cmds(prog.body)
    assert [cmd.mutates for cmd in cmds] == [(), (), (10,), (10,), ()]
    assert [cmd.stmt_id for cmd in cmds] == [0, 2, 4, 6, 8]
    assert [ev.op_id for ev in graph_of(document(body)).events] == [0, 2, 4, 6, 8]
    assert set(graph_of(document(body)).edges) == {(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)}


def test_buffer_selection() -> None:
    """A write through a runtime selection orders against each candidate it may reach."""
    select: Json = {
        "candidates": {"Array": [1, 2]}, "index": {"Var": 0},
        "output": {"var": 3, "shape": DRAM, "element_type": "RawInt32"},
    }  # fmt: skip
    commit: Json = {"table": 2, "update": 5, "result": 6}
    body = [
        dma(1, fresh(10), (DRAM, MAIN)),
        stmt({"TensorOp": {"BufferSelect": select}}),
        alias(4, 3, "AliasMut"),
        dma(9, write(5, 4), (MAIN, DRAM)),
        stmt({"TensorOp": {"BufferWrite": commit}}),
        dma(6, fresh(11), (DRAM, MAIN)),
    ]
    assert graph_of(document(body)).edges == ((0, 1), (1, 2))


def test_loop_carry() -> None:
    """Static trips expand exactly; each iteration reads the value the previous one carried."""
    body = [
        dma(0, fresh(10), (DRAM, MAIN)),
        loop(1, const(3), [tu(11, 12, main=True, line=2)], phi(11, 10, 12)),
        dma(11, fresh(13), (MAIN, DRAM)),
    ]
    prog = parsed(document(body))
    assert [st.trips for st in prog.body if isinstance(st, ProgFor)] == [3]
    graph = graph_of(document(body))
    assert [ev.coord for ev in graph.events] == [
        (), (("v1", 0),), (("v1", 1),), (("v1", 2),), (),
    ]  # fmt: skip
    assert graph.edges == ((0, 1), (1, 2), (2, 3), (3, 4))
    one = parsed(document(body[:1])).body[0]
    assert isinstance(one, ProgCmd)
    assert one.dm_bytes == 2 * 256 * 256
    assert graph.memory.dm == 2 * one.dm_bytes


def test_parallel_phis() -> None:
    """Header phis read the old values together; a loop that never runs is transparent."""
    swap = [phi(20, 10, 21), phi(21, 11, 20)]
    reads = [dma(20, fresh(30), (MAIN, DRAM)), dma(21, fresh(31), (MAIN, DRAM))]
    heads = [dma(0, fresh(10), (DRAM, MAIN)), dma(1, fresh(11), (DRAM, MAIN))]
    for trips, edges in ((0, {(0, 2), (1, 3)}), (1, {(1, 2), (0, 3)}), (2, {(0, 2), (1, 3)})):
        assert (
            set(graph_of(document([*heads, loop(1, const(trips), [], *swap), *reads])).edges)
            == edges
        )


def test_dynamic_trip() -> None:
    """A runtime end or extent is an error until bound, and a binding stays within the range."""
    inner = [dma(0, fresh(10), (DRAM, MAIN))]
    by_extent = document([loop(1, const(4), inner, extent={"Var": 7})])
    by_end = document([loop(1, {"Var": 7}, inner)])
    for raw in (by_extent, by_end):
        assert "loop variable 1" in error_of(raw)
        (fold,) = parsed(raw, {1: 2}).body
        assert isinstance(fold, ProgFor)
        assert (fold.axis_var, fold.trips) == (1, 2)
        assert isinstance(parse_visa_program(raw, {1: -1}), Err)
    assert isinstance(parse_visa_program(by_extent, {1: 5}), Err)


def test_carried_choice() -> None:
    """A choice merge feeding a back-edge keeps the loop-carried dependency after resolution."""
    arms = ([tu(11, 12, main=True, line=2)], [tu(11, 13, main=False, line=3)])
    body = [
        load(0, 2, ("choice:unit",)),
        dma(0, fresh(10), (DRAM, MAIN)),
        loop(1, const(2), [branch({"Var": 0}, arms, phi(14, 12, 13))], phi(11, 10, 14)),
        dma(11, fresh(15), (MAIN, DRAM)),
    ]
    for pick, unit in ((True, wk.ComputeUnit.MAIN), (False, wk.ComputeUnit.SUB)):
        graph = graph_of(document(body), {"unit": pick})
        assert [ev.item.unit for ev in graph.events if isinstance(ev.item, wk.Ve)] == [unit] * 2
        assert graph.edges == ((0, 1), (1, 2), (2, 3))
