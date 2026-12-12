"""Unit tests for complementary sibling if-only guard folding and prefix duty scaling."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.api import SearchSpec, estimate
from furiosa_opt_scheduler.ir.rlir import audit_rlir, load_rlir
from furiosa_opt_scheduler.ir.rlir_guards import detect_exclusive_groups, is_prefix_command
from furiosa_opt_scheduler.machine.spec import Machine


def _imp_flip(out_t: int, in_t: int, then_v: int, else_v: int) -> str:
    return (
        f'Instruction(Operator {{ name: "", option: CoreImpCmd {{ inputs: [T{in_t}], '
        f"outputs: [T{out_t}], stmt: Imperative {{ consts_map: [], body: ["
        'Declare { ty: Scalar(I(B32)), name: "__scalar_tmp0", '
        'init: Some(ArrayAccess { array: "__scalar_v0", indices: [] }) }, '
        'Declare { ty: Scalar(Bool), name: "__scalar_tmp1", '
        'init: Some(Binary { op: Eq, lhs: Var("__scalar_tmp0"), '
        "rhs: Const(Int(B32, 0)) }) }, "
        'Declare { ty: Scalar(I(B32)), name: "__scalar_tmp2", init: None }, '
        'If { cond: Unary { op: Copy, operand: Var("__scalar_tmp1") }, '
        'then_body: [Assign { target: Var("__scalar_tmp2"), '
        f"value: Unary {{ op: Copy, operand: Const(Int(B32, {then_v})) }} }}], "
        'else_body: [Assign { target: Var("__scalar_tmp2"), '
        f"value: Unary {{ op: Copy, operand: Const(Int(B32, {else_v})) }} }}] "
        "} ] } } })"
    )


def _imp_lt(out_t: int, idx_t: int, lim_t: int) -> str:
    return (
        f'Instruction(Operator {{ name: "", option: CoreImpCmd {{ inputs: [T{idx_t}, T{lim_t}], '
        f"outputs: [T{out_t}], stmt: Imperative {{ body: ["
        'Declare { ty: Scalar(Bool), name: "__scalar_tmp2", '
        'init: Some(Binary { op: Lt, lhs: Var("__scalar_tmp0"), '
        'rhs: Var("__scalar_tmp1") }) }] } } })'
    )


def test_complementary_sibling_if_only_guards_fold_via_coreimpcmd_and_direct_cond() -> None:
    """Mutually exclusive sibling if-only guards fold with max while independent guards sum."""
    raw = {
        "schema": "rlir-structure/v2",
        "commands": [
            {
                "path": "root/1",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [101],
                "detail": _imp_flip(101, 10, 1, 0),
            },
            {
                "path": "root/2",
                "kind": "loop",
                "context": "control",
                "detail": "LoopInterface { limit: 1, }",
            },
            {
                "path": "root/2/1",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [201],
                "detail": _imp_lt(201, 1, 101),
            },
            {"path": "root/2/2", "kind": "branch", "context": "control", "detail": "guard=T201"},
            {
                "path": "root/2/2/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 60000,
            },
            {
                "path": "root/2/2/else/0",
                "kind": "LowLevelReshape",
                "context": "core",
                "begin": 0,
                "end": 0,
            },
            {
                "path": "root/3",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [102],
                "detail": _imp_flip(102, 10, 0, 1),
            },
            {
                "path": "root/4",
                "kind": "loop",
                "context": "control",
                "detail": "LoopInterface { limit: 1, }",
            },
            {
                "path": "root/4/1",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [202],
                "detail": _imp_lt(202, 2, 102),
            },
            {"path": "root/4/2", "kind": "branch", "context": "control", "detail": "guard=T202"},
            {
                "path": "root/4/2/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 45000,
            },
            {
                "path": "root/5",
                "kind": "branch",
                "context": "control",
                "detail": "cond: 0 < dec_rows",
            },
            {
                "path": "root/5/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 30000,
            },
            {
                "path": "root/6",
                "kind": "branch",
                "context": "control",
                "detail": "cond: dec_rows == 0",
            },
            {
                "path": "root/6/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 20000,
            },
            {
                "path": "root/7",
                "kind": "branch",
                "context": "control",
                "detail": "cond: 0 < tail_rows",
            },
            {
                "path": "root/7/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 12000,
            },
        ],
    }
    g = load_rlir(raw)
    groups = detect_exclusive_groups(g.commands)
    assert ("root/2/2", "root/4/2") in groups
    assert ("root/5", "root/6") in groups
    # Expected DMA = max(60, 45) + max(30, 20) + 12 = 102 us (not 167 us sum).
    aud = audit_rlir(g, Machine())
    assert aud.engine_us["DMA"] == pytest.approx(102.0)


def test_explicit_exclusive_groups_and_prefix_duty_scaling() -> None:
    """Explicit exclusive_groups fold sibling arms; prefix_duty scales only prefix commands."""
    raw = {
        "schema": "rlir-structure/v2",
        "commands": [
            {
                "path": "root/10/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 40000,
                "detail": "to_trf_prefix",
            },
            {
                "path": "root/11/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 25000,
                "detail": "to_dm_prefix",
            },
            {
                "path": "root/12",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 0,
                "end": 20000,
                "detail": "commit_prefix",
            },
            {
                "path": "root/13",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 10000,
                "detail": "DmaCommand: dram -> sram",
            },
        ],
    }
    g = load_rlir(raw)
    m = Machine()
    assert is_prefix_command("DmaCommand", "", "to_trf_prefix")
    assert is_prefix_command("RenegadeCommand", "", "commit_prefix")
    assert is_prefix_command("DmaCommand", "", "DmaCommand: sram -> dram\nGroupCount below T2123")
    assert not is_prefix_command("DmaCommand", "", "DmaCommand: dram -> sram")

    base = audit_rlir(g, m)
    assert base.engine_us["DMA"] == pytest.approx(75.0)
    assert base.engine_us["Main"] == pytest.approx(20.0)

    folded = audit_rlir(g, m, exclusive_groups=[("root/10", "root/11")])
    assert folded.engine_us["DMA"] == pytest.approx(50.0)

    scaled = audit_rlir(g, m, prefix_duty=0.5, exclusive_groups=[("root/10", "root/11")])
    assert scaled.engine_us["DMA"] == pytest.approx(30.0)
    assert scaled.engine_us["Main"] == pytest.approx(10.0)

    est = estimate(g, SearchSpec(machine=m, prefix_duty=0.5))
    assert est.engine_us["Main"] == pytest.approx(10.0)

    with pytest.raises(ValueError, match="prefix_duty"):
        audit_rlir(g, m, prefix_duty=0.0)
    with pytest.raises(ValueError, match="prefix_duty"):
        audit_rlir(g, m, prefix_duty=1.5)


def test_static_enclosing_loop_trips_propagate_without_dma_count_clobber() -> None:
    """Enclosing static loop limits multiply onto descendants and ignore DMA descriptor counts."""
    from furiosa_opt_scheduler.ir.rlir import resolve_trip_weights

    raw = {
        "schema": "rlir-structure/v3",
        "commands": [
            {
                "path": "root/51",
                "kind": "loop",
                "context": "control",
                "trips": {"limit": 8, "dynamic": None},
                "detail": "LoopInterface { limit: 8, dynamic_limit: None }",
            },
            {
                "path": "root/51/5",
                "kind": "LoadSfr",
                "context": "main",
                "begin": 1000,
                "end": 11000,
                "detail": "LoadSfr(Operator { option: RenegadeCommand { inner: TuExec } })",
            },
            {
                "path": "root/51/8",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 1000,
                "end": 11000,
                "detail": "Instruction(Operator { option: RenegadeCommand { inner: TuExec } })",
            },
            {
                "path": "root/51/96",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 52572,
                "end": 375892,
                "detail": (
                    "Instruction(Operator { option: DmaCommand { inner: DmaCommand: sram -> dram\n"
                    "src0: [SumRows_1=16:40, Hidden_512=5:8, Hidden_4=32:4194304, "
                    "Hidden_128=2:134217728, None=1:8], Sram(chip=0, cluster=0, pe=0, dmn=0)\n"
                    "src1: [SumRows_1=16:40, Hidden_512=5:8, Hidden_4=32:4194304, "
                    "Hidden_128=2:134217728, None=1:8], Sram(chip=0, cluster=0, pe=1, dmn=0)\n"
                    "} }, InstructionContext { windows: Some(Windows { "
                    "counter: T379, count: 4 }) })"
                ),
            },
            {
                "path": "root/51/100",
                "kind": "loop",
                "context": "control",
                "detail": "LoopInterface { limit: 3, dynamic_limit: None }",
            },
            {
                "path": "root/51/100/2",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 1000,
                "detail": "DmaCommand: dram -> sram windows: Some(Windows { count: 2 })",
            },
            {
                "path": "root/90",
                "kind": "loop",
                "context": "control",
                "trips": {"limit": 64, "dynamic": 42},
                "detail": "LoopInterface { limit: 64, dynamic_limit: Some(T42) }",
            },
            {
                "path": "root/90/1",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 2000,
                "detail": "DmaCommand: dram -> sram",
            },
        ],
    }
    g = load_rlir(raw)
    res = resolve_trip_weights(g)
    assert res.weights["root/51/8"] == pytest.approx(8.0)
    assert res.weights["root/51/96"] == pytest.approx(8.0)
    assert res.weights["root/51/100/2"] == pytest.approx(24.0)
    assert res.weights["root/90/1"] == pytest.approx(1.0)

    aud = audit_rlir(g, Machine())
    assert aud.engine_us["Main"] == pytest.approx(80.0)
    assert aud.engine_us["DMA"] > 8.0 * 400.0
