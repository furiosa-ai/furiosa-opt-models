from __future__ import annotations

import pytest

from furiosa_opt_scheduler.ir import OpId, work
from furiosa_opt_scheduler.ir.trace import TraceError, parse_trace
from furiosa_opt_scheduler.ir.visa import schema as vs
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.structures.graph import (
    break_cycles,
    longest_path,
    reachability,
    reachable,
    toposort,
)


def test_memory_monoid_laws() -> None:
    """`work.Memory` satisfies monoid identity/associativity and componentwise `max`."""
    zero = work.Memory()
    a = work.Memory(dm=1024, slice_dm=128, trf=4096, vrf=256)
    b = work.Memory(dm=2048, slice_dm=64, trf=8192, vrf=512)
    c = work.Memory(dm=512, slice_dm=256, trf=2048, vrf=128)
    assert a.combine(zero) == a
    assert zero.combine(a) == a
    assert a.combine(b).combine(c) == a.combine(b.combine(c))
    assert a.max(b) == work.Memory(dm=2048, slice_dm=128, trf=8192, vrf=512)


def test_trace_parser_scopes_and_lost_hits_rejection() -> None:
    """`parse_trace` extracts `scope=op:{id}` / `scope=outer/op:7` windows and rejects drops."""
    tsv = "\n".join(
        (
            "attempted=3\tbegin_cycle=1000\tcluster=0\tdur=2000\tend_cycle=3000\tkernel=k\tkind=task\tname=Task\trecorded=3",
            "begin_cycle=1100\tcluster=0\tdur=400\tend_cycle=1500\tkernel=k\tkind=dma\tname=DMA\tscope=op:42",
            "begin_cycle=1500\tcluster=0\tdur=600\tend_cycle=2100\tkernel=k\tkind=main\tname=Main\tscope=outer/op:7",
            "begin_cycle=1200\tcluster=1\tdur=500\tend_cycle=1700\tkernel=k\tkind=dma\tname=DMA\tscopes=a/op:42",
        )
    )
    res = parse_trace(tsv, clock_hz=2.0e9)
    assert isinstance(res, Ok)
    tr = res.value
    assert tr.kernel == "k"
    assert tr.total.microseconds == pytest.approx(1.0)
    assert tr.tasks == 1
    assert len(tr.spans) == 3
    assert [w.op for w in tr.windows] == [OpId(7), OpId(42)]
    assert tr.windows[0].elapsed.microseconds == pytest.approx(0.3)
    assert tr.windows[1].elapsed.microseconds == pytest.approx(0.25)

    # Rejects lost_hits > 0 and attempted > recorded
    dropped_1 = "begin_cycle=0\tend_cycle=100\tdur=100\tkind=task\tlost_hits=2"
    dropped_2 = "attempted=10\trecorded=9\tbegin_cycle=0\tend_cycle=100\tdur=100\tkind=task"
    r1, r2 = parse_trace(dropped_1), parse_trace(dropped_2)
    assert isinstance(r1, Err) and isinstance(r1.error, TraceError)
    assert isinstance(r2, Err) and isinstance(r2.error, TraceError)


def test_visa_statement_kind_discriminated_union_variants() -> None:
    """`RawStatementKind` parses externally-tagged VISA statements into typed union variants."""
    samples: tuple[tuple[dict[str, object], type[object]], ...] = (
        ({"kind": {"Alias": {"var": 1, "src": 0}}}, vs.RawAlias),
        ({"kind": {"AliasMut": {"var": 2, "src": 1}}}, vs.RawAlias),
        ({"kind": {"Decl": {"var": 3, "element_type": "BFloat16"}}}, vs.RawDecl),
        ({"kind": {"TensorOp": {"Dma": {"output": 4}}}}, vs.RawTensorOpStmt),
        ({"kind": {"ScalarFromTensor": {"tensor": 4}}}, vs.RawScalarFromTensor),
        ({"kind": {"Return": {"values": [4]}}}, vs.RawReturn),
        ({"kind": {"For": {"count": 2, "inner": []}}}, vs.RawFor),
        ({"kind": {"Branch": {"then_branch": [], "else_branch": []}}}, vs.RawBranch),
        ({"kind": {"ScalarOp": {"op": "Add"}}}, vs.RawOtherStmt),
        ({"kind": "Nop"}, vs.RawOtherStmt),
    )
    for payload, expected in samples:
        stmt = vs.RawStatement.model_validate(payload)
        assert isinstance(stmt.kind, expected)
    alias_mut = vs.RawStatement.model_validate({"kind": {"AliasMut": {"var": 2, "src": 1}}})
    assert isinstance(alias_mut.kind, vs.RawAlias) and alias_mut.kind.kind == "AliasMut"
    load = vs.RawStatement.model_validate({"kind": {"ScalarLoad": {"var": 9}}})
    assert isinstance(load.kind, vs.RawScalarLoad) and load.kind.var == 9


def test_graph_rustworkx_deterministic_semantics() -> None:
    """`structures.graph` preserves exact DFS back-edge removal, tie-breaking, and DAG DP."""
    assert break_cycles([("a", "a"), ("a", "b"), ("a", "c"), ("b", "c"), ("c", "a")]) == (
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
    )
    assert toposort(["c", "a", "b", "d"], [("a", "d"), ("c", "b")]) == ("c", "a", "b", "d")
    assert toposort(["x", "y", "z"], [("y", "z"), ("z", "y")]) == ("x", "y", "z")
    assert reachable(["a", "solo"], [("a", "b"), ("b", "c"), ("d", "e")]) == frozenset(
        {"a", "b", "c", "solo"}
    )
    assert reachability([("a", "b"), ("b", "c"), ("d", "e")]) == {
        "a": frozenset({"a", "b", "c"}),
        "b": frozenset({"b", "c"}),
        "d": frozenset({"d", "e"}),
    }
    weights = {"a": 2.5, "b": 3.0, "c": 1.5, "d": 4.0}
    lp = longest_path(
        ["a", "b", "c", "d"], [("a", "b"), ("b", "c"), ("a", "d")], lambda n: weights[n]
    )
    assert lp == pytest.approx(7.0)
    neg = {"a": -2.0, "b": -5.0}
    assert longest_path(["a", "b"], [("a", "b")], lambda n: neg[n]) == pytest.approx(-2.0)
    assert longest_path([], [], lambda _: 1.0) == 0.0
