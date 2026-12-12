"""Unit tests for RLIR static branch-max audit, panel-pipelined collectives, fusion, and GDN."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.api import SearchSpec, bound, estimate, solve
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import RlirCommand, audit_rlir, load_rlir, price_rlir_command_us
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.space.fusion import detect_fusable_ops
from furiosa_opt_scheduler.search.space.ops import populate_all, populate_candidates


def _ts(
    vid: int,
    name: str,
    space: Space,
    dtype: str,
    axes: dict[str, int],
    nbytes: int,
    *,
    wb: int = 0,
    fp8: bool = False,
    sh: ContractionShape | None = None,
) -> TensorSpec:
    return TensorSpec(
        vid,
        name,
        space,
        dtype,
        FrozenMapping(axes),
        nbytes,
        weight_bytes=wb,
        fp8=fp8,
        contraction=sh,
    )


def test_rlir_static_if_else_branch_uses_max_not_sum() -> None:
    """Static audit_rlir/estimate/bound takes max(then, else) on mutually exclusive DMA arms."""
    raw = {
        "schema": "rlir-structure/v2",
        "commands": [
            {"path": "root/0", "kind": "DmaCommand", "context": "dma", "begin": 0, "end": 10000},
            {
                "path": "root/1/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 50000,
            },
            {
                "path": "root/1/else/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 40000,
            },
            {
                "path": "root/2/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 15000,
            },
            {
                "path": "root/2/else/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 35000,
            },
        ],
    }
    g = load_rlir(raw)
    m = Machine()
    # Expected DMA = 10 + max(50, 40) + max(15, 35) = 95 us (NOT 150 us sum, NOT 75 us drop-else).
    aud = audit_rlir(g, m)
    est = estimate(g, SearchSpec(machine=m))
    bnd = bound(g, SearchSpec(machine=m))
    assert aud.engine_us["DMA"] == pytest.approx(95.0)
    assert est.total_us == pytest.approx(95.0)
    assert bnd.lower_bound_us == pytest.approx(95.0)
    assert bnd.binding_engine == "DMA"


def test_panel_pipelined_collective_beats_monolithic_allreduce_on_tp2_seam() -> None:
    """TP2 seam selects panel-pipelined ReduceScatter and overlapped AllGather over AllReduce."""
    m = Machine(chips=2)
    r, h, inter = 256, 4096, 8192
    dn_sh, up_sh = ContractionShape(r, inter, h, fp8=True), ContractionShape(r, h, inter, fp8=True)
    ts = {
        0: _ts(0, "h_in", Space.DM, "fp8", {"Rows": r, "K": inter}, r * inter),
        1: _ts(
            1, "w_dn", Space.HBM, "fp8", {"K": inter, "N": h}, inter * h, wb=inter * h, fp8=True
        ),
        2: _ts(2, "dn_o", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2, sh=dn_sh),
        3: _ts(3, "res", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2),
        4: _ts(4, "added", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2),
        5: _ts(5, "normed", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2),
        6: _ts(6, "q_fp8", Space.DM, "fp8", {"Rows": r, "K": h}, r * h),
        7: _ts(
            7, "w_up", Space.HBM, "fp8", {"K": h, "N": inter}, h * inter, wb=h * inter, fp8=True
        ),
        8: _ts(8, "up_o", Space.DM, "bf16", {"Rows": r, "N": inter}, r * inter * 2, sh=up_sh),
    }
    ops = (
        Op("down_proj", "proj", OpRole.PROJ, (0, 1), (2,), shape=dn_sh),
        Op("res_add", "add", OpRole.ADD, (2, 3), (4,)),
        Op("rms_norm", "norm", OpRole.NORM, (4,), (5,)),
        Op("fp8_quant", "quant", OpRole.QUANT, (5,), (6,)),
        Op("gate_up", "proj", OpRole.PROJ, (6, 7), (8,), shape=up_sh),
    )
    prog = Program("tp2_seam", (0, 1, 3, 7), (8,), ops, FrozenMapping(ts), chips_hint=2)
    _, raw_map, _ = populate_all(prog, m, chips=2)
    mono = [
        c
        for c in raw_map["down_proj"]
        if c.topology == "tp_k"
        and c.in_cuts[0].space == Space.DM
        and c.out_cuts[0].space == Space.DM
    ]
    pipe = [
        c
        for c in raw_map["down_proj"]
        if c.topology == "sp_rs"
        and c.in_cuts[0].space == Space.DM
        and c.out_cuts[0].space == Space.DM
    ]
    assert mono and pipe
    assert min(c.cp_us() for c in pipe) < min(c.cp_us() for c in mono)

    sol = solve(prog, SearchSpec(machine=m, chips=2))
    assert sol.verdict.verified
    assert sol.lower_bound_us <= sol.upper_bound_us + 1e-4


def test_add_norm_quant_proj_fusion_and_rank3_rank4_gdn_equivalence() -> None:
    """Norm+quant+proj fusion fires across intervening quant; rank-3 and rank-4 GDN state match."""
    m = Machine()
    r, h = 128, 4096
    sh = ContractionShape(r, h, h, fp8=True)
    ts = {
        0: _ts(0, "a", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2),
        1: _ts(1, "b", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2),
        2: _ts(2, "s", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2),
        3: _ts(3, "n", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2),
        4: _ts(4, "q", Space.DM, "fp8", {"Rows": r, "K": h}, r * h),
        5: _ts(5, "w", Space.HBM, "fp8", {"K": h, "N": h}, h * h, wb=h * h, fp8=True),
        6: _ts(6, "y", Space.DM, "bf16", {"Rows": r, "N": h}, r * h * 2, sh=sh),
    }
    ops = (
        Op("res_add", "add", OpRole.ADD, (0, 1), (2,)),
        Op("rms_norm", "norm", OpRole.NORM, (2,), (3,)),
        Op("fp8_quant", "quant", OpRole.QUANT, (3,), (4,)),
        Op("proj_qkv", "proj", OpRole.PROJ, (4, 5), (6,), shape=sh),
    )
    prog = Program("fuse_chain", (0, 1, 5), (6,), ops, FrozenMapping(ts))
    fnorms, fquants = detect_fusable_ops(prog)
    assert "rms_norm" in fnorms and "fp8_quant" in fquants
    sol = solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified
    assert sol.chosen["rms_norm"].startswith("norm_fused_dm")
    assert sol.chosen["fp8_quant"] == "quant_fused_dm"

    st_b = 32 * 24 * 128 * 128 * 4
    p3 = Program(
        "gdn3",
        (0,),
        (1,),
        (Op("rec", "wy", OpRole.WY, (0,), (1,)),),
        FrozenMapping(
            {
                0: _ts(0, "s3", Space.HBM, "f32", {"B": 32, "V": 24, "S": 16384}, st_b),
                1: _ts(1, "o", Space.DM, "bf16", {"B": 32, "V": 24, "D": 128}, 32 * 24 * 128 * 2),
            }
        ),
    )
    p4 = Program(
        "gdn4",
        (0,),
        (1,),
        (Op("rec", "wy", OpRole.WY, (0,), (1,)),),
        FrozenMapping(
            {
                0: _ts(0, "s4", Space.HBM, "f32", {"B": 32, "V": 24, "K": 128, "D": 128}, st_b),
                1: _ts(1, "o", Space.DM, "bf16", {"B": 32, "V": 24, "D": 128}, 32 * 24 * 128 * 2),
            }
        ),
    )
    c3, c4 = populate_candidates(p3, m)["rec"], populate_candidates(p4, m)["rec"]
    assert [c.engine_us(Engine.MAIN) for c in c3] == pytest.approx(
        [c.engine_us(Engine.MAIN) for c in c4]
    )
    assert [c.engine_us(Engine.DMA) for c in c3] == pytest.approx(
        [c.engine_us(Engine.DMA) for c in c4]
    )


def test_rlir_core_imp_cmd_capped_and_nested_branch_arms() -> None:
    """CoreImpCmd is capped at machine.core_imp_cmd_us and never dominates walls or schedule_us."""
    m = Machine()
    big = RlirCommand(0, "root/0", "CoreImpCmd", "core", "", 0, 14_100, (), (), (), (), (), (), "")
    small = RlirCommand(1, "root/1", "CoreImpCmd", "core", "", 0, 40, (), (), (), (), (), (), "")
    assert price_rlir_command_us(m, big) == pytest.approx(m.core_imp_cmd_us)
    assert price_rlir_command_us(m, small) == pytest.approx(0.04)

    raw = {
        "schema": "rlir-structure/v2",
        "commands": [
            {"path": "root/0", "kind": "CoreImpCmd", "context": "core", "begin": 0, "end": 14100},
            {
                "path": "root/1",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 0,
                "end": 2000,
            },
            {
                "path": "root/16/2/then/22/2/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 3000,
            },
            {
                "path": "root/16/2/then/22/2/else/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 1200,
            },
            {
                "path": "root/16/2/else/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 2500,
            },
        ],
    }
    aud = audit_rlir(load_rlir(raw), m)
    assert aud.engine_us["Main"] == pytest.approx(2.0 + m.core_imp_cmd_us)
    assert aud.engine_us["DMA"] == pytest.approx(3.0)
    assert aud.schedule_us == pytest.approx(3.0)
    assert all(w.command_kind != "CoreImpCmd" for w in aud.walls)
