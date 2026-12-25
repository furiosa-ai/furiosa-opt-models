"""TDD tests for the choice-preserving `VisaProgram` tree and its `EventGraph` projection."""

from __future__ import annotations

import json
import math
from typing import TypeGuard

import pytest

from furiosa_opt_scheduler.cost.events import EventGraph
from furiosa_opt_scheduler.cost.visa_events import build_event_graph, check_acyclic
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.visa.program import (
    ProgBranch,
    ProgCmd,
    ProgFor,
    ProgStmt,
    VisaProgram,
    parse_visa_program,
    resolve_program,
)
from furiosa_opt_scheduler.result import Err, Ok

Json = dict[str, object]

W: Json = {"Symbol": {"symbol": "W", "size": 2048}}
CHIP: Json = {"Broadcast": {"size": 1}}
DRAM: Json = {"region": "Dram", "mappings": {"Chip": CHIP, "InSlice": W}}
DTYPE_BYTES = {"RawInt32": 4, "Int8": 1}


def stride(inner: Json, by: int) -> Json:
    return {"Stride": {"inner": inner, "stride": by}}


def modulo(inner: Json, by: int) -> Json:
    return {"Modulo": {"inner": inner, "modulo": by}}


def sram(slices: int, elements: int) -> Json:
    """`W` split over two clusters, `slices` slices each, and `elements` per slice."""
    mappings: Json = {
        "Chip": CHIP,
        "Cluster": stride(W, 1024),
        "Partitioning": modulo(stride(W, elements), slices),
        "InSlice": modulo(W, elements),
    }
    return {"region": "Sram", "mappings": mappings}


MAIN, SUB = sram(256, 4), sram(128, 8)


def stmt(kind: Json, source: str = "src/lib.rs:1:1", scopes: tuple[str, ...] = ()) -> Json:
    operator: Json = {"description": "", "source": source}
    if scopes:
        operator["scopes"] = list(scopes)
    return {"kind": kind, "metadata": {"operator": operator, "result": None}}


def fresh(var: int) -> Json:
    return {"Fresh": {"result": var}}


def write(var: int, target: int) -> Json:
    return {"WriteView": {"result": var, "target": target}}


def dma(src: int, out: Json, shapes: tuple[Json, Json], line: int = 1) -> Json:
    args: Json = {}
    for side, shape in zip(("input", "output"), shapes, strict=True):
        args[f"{side}_shape"] = shape
        args[f"{side}_element_type"] = "RawInt32"
        args[f"{side}_buffer_type"] = shape["region"]
    body: Json = {
        "args": args, "input": src, "output": out,
        "span_depth": None, "dma_engine_type": "Tdma", "extent": None,
    }  # fmt: skip
    return stmt({"TensorOp": {"Dma": body}}, f"src/lib.rs:{line}:1")


def level(label: str, size: int) -> list[object]:
    axis: Json = {"kind": "Orig", "axis": {"tag": label, "size": size}, "aliases": []}
    return [label, [{"Axis": axis}]]


def tu(src: int, out: int, *, main: bool, line: int, inputs: Json | None = None) -> Json:
    """One fixed-point add over `W`, run by the Main or the Sub context."""
    shape = MAIN if main else SUB
    slices, elements = (256, 4) if main else (128, 8)
    levels = [level("Cluster", 2), level("Partitioning", slices), level("InSlice", elements)]
    vau: Json = {
        "input_shape": {"shape": levels},
        "fxp_cluster": [{"op": {"AddFxp": "Mode01"}, "operand": None}],
    }
    args: Json = {
        "sram_input_shape": shape,
        "sram_input_element_type": "RawInt32",
        "fetch_args": {
            "sram_input_shape": shape, "sram_input_element_type": "RawInt32",
            "broadcast_kind": "Direct", "is_main_context": main,
        },
        "ve_args": {"vau": vau},
        "output_shape": shape,
        "output_element_type": "RawInt32",
    }  # fmt: skip
    slots: Json = {
        "sram_input": src, "interleaved_input": None, "vrf_inputs": [], "trf_input": None,
        "scalar_inputs": [], "extent": None, "reduce_depth": None, **(inputs or {}),
    }  # fmt: skip
    body: Json = {"args": args, "inputs": slots, "output": fresh(out)}
    return stmt({"TensorOp": {"Tu": body}}, f"src/lib.rs:{line}:1")


def alias(var: int, src: int, tag: str = "Alias") -> Json:
    return stmt({tag: {"var": var, "src": src, "tiles": []}})


def load(var: int, src: int, scopes: tuple[str, ...] = ()) -> Json:
    return stmt({"ScalarLoad": {"var": var, "src": src, "ty": "Bool"}}, scopes=scopes)


def phi(lhs: int, rhs1: int, rhs2: int) -> Json:
    return {"lhs": lhs, "rhs1": rhs1, "rhs2": rhs2}


def branch(condition: object, arms: tuple[list[Json], list[Json]], *phis: Json) -> Json:
    body: Json = {
        "condition": condition, "then_branch": arms[0], "else_branch": arms[1],
        "phi_functions": list(phis), "scalar_phis": [],
    }  # fmt: skip
    return {"kind": {"Branch": body}, "metadata": None}


def loop(var: int, end: object, inner: list[Json], *phis: Json, extent: object = None) -> Json:
    body: Json = {
        "variable": var, "variable_type": "U64", "loop_hint": None, "begin": const(0),
        "end": end, "extent": extent, "inner": inner, "phi_functions": list(phis),
    }  # fmt: skip
    return {"kind": {"For": body}, "metadata": None}


def const(value: int) -> Json:
    return {"Const": {"Int": {"U64": value}}}


def document(body: list[Json], *, name: str = "kernel", chip: int = 1) -> str:
    launches = [[name, {"chip": chip, "pe": 8}]]
    return json.dumps({"functions": {name: {"params": [], "body": body}}, "launches": launches})


def main_arm(run: int, ids: int) -> list[Json]:
    """Arm 0: read to DM, then a runtime branch over two Main additions."""
    a, b = ids, ids + 1
    arms = (
        [alias(b, a), tu(b, ids + 2, main=True, line=20)],
        [alias(ids + 3, a), tu(ids + 3, ids + 4, main=True, line=20)],
    )
    merge = phi(ids + 5, ids + 2, ids + 4)
    return [dma(0, fresh(a), (DRAM, MAIN), 51), branch({"Var": run}, arms, merge)]


def sub_arm(run: int, ids: int) -> list[Json]:
    """Arm 1: read to DM, a runtime branch over two Sub additions, spill, and reload."""
    a, b = ids, ids + 1
    arms = (
        [alias(b, a), tu(b, ids + 2, main=False, line=35)],
        [alias(ids + 3, a), tu(ids + 3, ids + 4, main=False, line=35)],
    )
    return [
        dma(0, fresh(a), (DRAM, SUB), 61),
        branch({"Var": run}, arms, phi(ids + 5, ids + 2, ids + 4)),
        dma(ids + 5, fresh(ids + 6), (SUB, DRAM), 67),
        dma(ids + 6, fresh(ids + 7), (DRAM, MAIN), 68),
    ]


def write_out(src: int, ids: int) -> list[Json]:
    """Commits `src` into output parameter `1` through a mutable view."""
    return [
        alias(ids, src),
        alias(ids + 1, 1, "AliasMut"),
        dma(ids, write(ids + 2, ids + 1), (MAIN, DRAM), 77),
        {"kind": {"Return": {"values": []}}, "metadata": None},
    ]


CAPTURE = document([
    load(0, 2, ("choice:strategy",)),
    load(1, 3),
    branch({"Var": 0}, (main_arm(1, 22), sub_arm(1, 28)), phi(36, 27, 35)),
    *write_out(36, 37),
])  # fmt: skip
PROD_ARM0 = document([load(0, 2), *main_arm(0, 12), *write_out(17, 18)])
PROD_ARM1 = document([load(0, 2), *sub_arm(0, 14), *write_out(21, 22)])


def parsed(raw: str, trips: dict[int, int] | None = None) -> VisaProgram:
    result = parse_visa_program(raw, trips)
    assert isinstance(result, Ok), result
    return result.value


def graph_of(
    raw: str, picks: dict[str, bool] | None = None, runtime: dict[int, bool] | None = None
) -> EventGraph:
    result = build_event_graph(parsed(raw), picks or {}, runtime)
    assert isinstance(result, Ok), result
    return result.value


def flat_cmds(stmts: tuple[ProgStmt, ...]) -> tuple[ProgCmd, ...]:
    out: list[ProgCmd] = []
    for st in stmts:
        match st:
            case ProgCmd():
                out.append(st)
            case ProgFor(body=body):
                out.extend(flat_cmds(body))
            case ProgBranch(then_body=then_body, else_body=else_body):
                out.extend((*flat_cmds(then_body), *flat_cmds(else_body)))
    return tuple(out)


def flat_items(stmts: tuple[ProgStmt, ...]) -> tuple[wk.Item, ...]:
    return tuple(it for cmd in flat_cmds(stmts) for it in cmd.items)


def error_of(raw: str) -> str:
    result = parse_visa_program(raw)
    assert isinstance(result, Err), result
    return result.error


def test_discovers_scoped_choice_and_keeps_both_arms() -> None:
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


def test_choice_scope_directly_on_branch_and_repeats_form_one_variable() -> None:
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
def test_resolved_choice_equals_the_separately_compiled_arm(pick: bool, prod: str) -> None:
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


def test_missing_choice_pick_is_an_error() -> None:
    """A partial assignment never falls back to an arm."""
    prog = parsed(CAPTURE)
    for result in (resolve_program(prog, {}), build_event_graph(prog, {"other": True})):
        assert isinstance(result, Err)
        assert "strategy" in result.error


@pytest.mark.parametrize(
    "condition",
    [{"UnaryOp": ["Not", {"Var": 0}]}, {"BinaryOp": ["Lt", {"Var": 5}, {"Var": 0}]}],
)
def test_condition_derived_from_a_choice_is_refused(condition: Json) -> None:
    """A branch that depends on a choice through an expression is not a runtime branch."""
    body = [load(0, 2, ("choice:strategy",)), branch(condition, ([], []))]
    assert "strategy" in error_of(document(body))


def test_unlisted_runtime_branch_takes_the_heavier_arm() -> None:
    """Work behind an unaddressable or unlisted condition is priced, never skipped."""
    one = [dma(0, fresh(10), (DRAM, MAIN))]
    three = [loop(1, const(3), [dma(0, fresh(11), (DRAM, MAIN))])]
    computed: Json = {"BinaryOp": ["Lt", {"Var": 5}, const(2)]}
    empty: list[Json] = []
    for arms, expected in (
        ((empty, one), 1),
        ((one, empty), 1),
        ((one, three), 3),
        ((three, one), 3),
    ):
        for condition in (computed, {"Var": 7}):
            assert len(graph_of(document([branch(condition, arms)])).events) == expected
    body = document([branch({"Var": 7}, (one, three))])
    assert [len(graph_of(body, runtime={7: run}).events) for run in (True, False)] == [1, 3]


def test_scalar_and_tensor_ids_never_alias() -> None:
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
    assert graph_of(document(body)).edges == ()


def test_every_tensor_operand_role_is_a_use() -> None:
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


def test_mutable_alias_orders_raw_war_and_waw() -> None:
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


def test_selection_among_buffers_aliases_every_candidate() -> None:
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


def test_loop_unrolls_with_phi_back_edges() -> None:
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


def test_loop_phis_swap_in_parallel_and_zero_trips_forward_the_initial_value() -> None:
    """Header phis read the old values together; a loop that never runs is transparent."""
    swap = [phi(20, 10, 21), phi(21, 11, 20)]
    reads = [dma(20, fresh(30), (MAIN, DRAM)), dma(21, fresh(31), (MAIN, DRAM))]
    heads = [dma(0, fresh(10), (DRAM, MAIN)), dma(1, fresh(11), (DRAM, MAIN))]
    for trips, edges in ((0, {(0, 2), (1, 3)}), (1, {(1, 2), (0, 3)}), (2, {(0, 2), (1, 3)})):
        assert (
            set(graph_of(document([*heads, loop(1, const(trips), [], *swap), *reads])).edges)
            == edges
        )


def test_runtime_loop_needs_a_trip_binding() -> None:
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


def test_choice_inside_loop_renames_the_carried_value() -> None:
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


@pytest.mark.parametrize(
    ("bad", "name"),
    [
        (stmt({"TensorOp": {"Teleport": {"args": {}, "input": 0, "result": 1}}}), "Teleport"),
        (stmt({"Goto": {"target": 3}}), "Goto"),
        (stmt({"TensorOp": {"DmaGather": {"args": {}, "table": 0, "indices": 1}}}), "DmaGather"),
        (stmt({"Alias": {"var": 4}}), "Alias"),
    ],
)
def test_unknown_or_unpriceable_statements_are_errors(bad: Json, name: str) -> None:
    """No statement is dropped silently, including one inside an arm that may not be taken."""
    assert name in error_of(document([bad]))
    assert name in error_of(document([branch({"Var": 1}, ([], [bad]))]))


def test_malformed_document_is_an_error() -> None:
    """Invalid JSON and an empty function map are boundary errors, not exceptions."""
    assert isinstance(parse_visa_program("{"), Err)
    assert isinstance(parse_visa_program('{"functions": {}}'), Err)


def test_cyclic_graph_is_refused() -> None:
    """A dependency cycle is an error; an acyclic graph passes through unchanged."""
    events = graph_of(PROD_ARM0).events[:2]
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


def test_choice_free_totals_match_an_independent_recount() -> None:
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
