"""Unit tests for contraction/op spaces (B2, B5, B7, B11, S2, M3) and multicell §2a solver."""

from __future__ import annotations

from pathlib import Path

import pytest

from furiosa_opt_scheduler.ir.program import (
    Branch,
    BranchArm,
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    SsaError,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import load_rlir, rlir_to_program
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.solver.multicell import prove_multicell_optimal
from furiosa_opt_scheduler.search.space.ops import populate_candidates

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _dense_prog(name: str, rows: int) -> Program:
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "K": 10240}), rows * 10240 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 10240, "N": 320}),
            10240 * 320 * 2,
            weight_bytes=10240 * 320 * 2,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": 320}),
            rows * 320 * 2,
            contraction=ContractionShape(rows, 10240, 320),
        ),
    }
    op = Op(
        "hc.dense_down",
        "dense_down",
        OpRole.PROJ,
        (0, 1),
        (2,),
        shape=ContractionShape(rows, 10240, 320),
    )
    return Program(name, (0, 1), (2,), (op,), FrozenMapping(ts))


def test_weight_stationary_charges_hbm_dma_and_preserves_w_cut_b2_b11() -> None:
    m = Machine()
    prog = _dense_prog("hc128", 128)
    doms = populate_candidates(prog, m)
    cands = doms["hc.dense_down"]
    wei_cands = [c for c in cands if c.name.startswith("wei_")]
    assert wei_cands
    # B2: every weight-stationary candidate with HBM weight MUST pay > 0 HBM weight DMA!
    assert all(c.engine_us(Engine.DMA) > 5.0 for c in wei_cands)
    assert all(len(c.in_cuts) == 2 and c.in_cuts[1].space == Space.HBM for c in cands)
    # B11: includes ("K", 2) cluster split and row-in-time (rt) stationary layouts.
    assert any("_cK_" in c.policy_key for c in cands)
    assert any("_rt_" in c.policy_key for c in cands)


def test_grouped_contraction_tiles_large_g_m3() -> None:
    m = Machine()
    shape = ContractionShape(m=18, k=4096, n=1024, groups=256, fp4=True)
    ts = {
        0: TensorSpec(
            0, "a", Space.DM, "bf16", FrozenMapping({"Rows": 4608, "K": 4096}), 4608 * 4096 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "fp4",
            FrozenMapping({"G": 256, "K": 4096, "N": 1024}),
            256 * 4096 * 512,
            weight_bytes=256 * 4096 * 512,
            fp4=True,
        ),
        2: TensorSpec(
            2,
            "o",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 4608, "N": 1024}),
            4608 * 1024 * 2,
            contraction=shape,
            restore_elems=256 * 4096 * 1024,
        ),
    }
    op = Op("moe.gate_up", "moe_gu", OpRole.PROJ, (0, 1), (2,), shape=shape)
    prog = Program("moe_g256", (0, 1), (2,), (op,), FrozenMapping(ts))
    cands = populate_candidates(prog, m)["moe.gate_up"]
    assert cands and all(c.trf_kib <= m.trf_total_kib for c in cands)
    assert any(c.buffering == 2 for c in cands)


def test_ve_and_norm_use_512_slices_and_norm_sync_b7() -> None:
    m = Machine()
    ts = {
        0: TensorSpec(
            0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 128, "Wide": 10240}), 128 * 10240 * 2
        ),
        1: TensorSpec(
            1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 128, "Wide": 10240}), 128 * 10240 * 2
        ),
        2: TensorSpec(
            2, "z", Space.DM, "bf16", FrozenMapping({"Rows": 128, "Wide": 10240}), 128 * 10240 * 2
        ),
    }
    op_ve = Op("hc.mix", "mix", OpRole.VE, (0,), (1,))
    op_norm = Op("hc.norm", "norm", OpRole.NORM, (1,), (2,))
    prog = Program("ve_norm", (0,), (2,), (op_ve, op_norm), FrozenMapping(ts))
    doms = populate_candidates(prog, m)
    ve_dm = next(c for c in doms["hc.mix"] if c.name == "ve_dm")
    norm_dm = next(c for c in doms["hc.norm"] if c.name == "norm_dm")
    # 512-slice VE is ~1.24 us (NOT 5.72 us from 64-slice bug!), and norm adds _red_sync > VE.
    assert 1.0 < ve_dm.engine_us(Engine.MAIN) < 1.8
    assert norm_dm.engine_us(Engine.MAIN) > ve_dm.engine_us(Engine.MAIN) + m.sync_us


def test_rlir_unshaped_fails_fast_on_populate_s2() -> None:
    rlir = load_rlir(FIXTURES / "decoder_layer.rlir.json")
    prog = rlir_to_program(rlir)
    with pytest.raises(SsaError, match="lacks logical contraction shapes"):
        populate_candidates(prog, Machine())


def test_multicell_policy_key_alignment_across_b1_64_128_256_and_branch_rejection_b5() -> None:
    m = Machine()
    cells = [_dense_prog(f"b{b}", b) for b in (1, 64, 128, 256)]
    doms = [populate_candidates(c, m) for c in cells]
    res = prove_multicell_optimal(cells, doms, m)
    assert res.verified
    assert res.weighted_lb_us <= res.weighted_ub_us + 1e-4
    assert "hc.dense_down" in res.policy_chosen

    # Explicit Branch rejection in multicell solver.
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    br_prog = Program(
        "br_cell",
        (0,),
        (1,),
        (Branch("b", (BranchArm("a", (Op("o", "ve", OpRole.VE, (0,), (1,)),), (1,)),), (1,)),),
        FrozenMapping(ts),
    )
    with pytest.raises(SsaError, match="rejects Branch"):
        prove_multicell_optimal([br_prog], [populate_candidates(br_prog, m)], m)


def test_multicell_two_regime_hardware_threshold_dispatch() -> None:
    """Two-regime multicell dispatch certifies a contiguous row threshold across narrow/wide."""
    m = Machine()
    cells = [_dense_prog(f"b{b}", b) for b in (1, 8, 256)]
    doms = [populate_candidates(c, m) for c in cells]
    one = prove_multicell_optimal(cells, doms, m, max_regimes=1)
    two = prove_multicell_optimal(cells, doms, m, max_regimes=2)
    assert two.verified
    assert two.weighted_lb_us <= two.weighted_ub_us + 1e-4
    assert two.weighted_ub_us <= one.weighted_ub_us + 1e-4
    assert len(two.regimes) in (1, 2)
