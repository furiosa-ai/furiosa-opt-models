"""Unit tests for contraction/op spaces (B2, B5, B7, B11, S2, M3) and multicell §2a solver."""

from __future__ import annotations

from pathlib import Path

import pytest

from furiosa_opt_scheduler.api import SearchSpec, solve
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    Branch,
    BranchArm,
    ContractionShape,
    Engine,
    FetchTopology,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    SsaError,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import load_rlir, rlir_to_program
from furiosa_opt_scheduler.machine import laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.solver.multicell import prove_multicell_optimal
from furiosa_opt_scheduler.search.space.bridge import classify_fetch_topology, price_bridge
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


def _moe_chain_prog(m_rows: int) -> Program:
    g = 64
    m_per_exp = max(1, round(4 * 6 * m_rows / g))
    gu_wb = g * 4096 * 1024 // 2
    dn_wb = g * 512 * 4096 // 2
    gu_rst = g * 4096 * 1024
    dn_rst = g * 512 * 4096
    gu_sh = ContractionShape(m_per_exp, 4096, 1024, g, fp4=True)
    dn_sh = ContractionShape(m_per_exp, 512, 4096, g, fp4=True)
    ts = {
        0: TensorSpec(
            0, "x_in", Space.HBM, "fp8", FrozenMapping({"Rows": m_rows, "K": 4096}), m_rows * 4096
        ),
        1: TensorSpec(
            1,
            "w_gu",
            Space.HBM,
            "fp4",
            FrozenMapping({"G": g, "K": 4096, "N": 1024}),
            gu_wb,
            weight_bytes=gu_wb,
            fp4=True,
        ),
        2: TensorSpec(
            2,
            "w_dn",
            Space.HBM,
            "fp4",
            FrozenMapping({"G": g, "K": 512, "N": 4096}),
            dn_wb,
            weight_bytes=dn_wb,
            fp4=True,
        ),
        3: TensorSpec(
            3,
            "pcie_in_out",
            Space.HBM,
            "fp8",
            FrozenMapping({"Rows": m_rows, "K": 4096}),
            m_rows * 4096,
            comm_chips=4,
        ),
        4: TensorSpec(
            4,
            "gu_out",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": g * m_per_exp, "N": 1024}),
            g * m_per_exp * 1024 * 2,
            contraction=gu_sh,
            restore_elems=gu_rst,
        ),
        5: TensorSpec(
            5,
            "act_out",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": g * m_per_exp, "N": 512}),
            g * m_per_exp * 512 * 2,
        ),
        6: TensorSpec(
            6,
            "dn_out",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": m_rows, "N": 4096}),
            m_rows * 4096 * 2,
            contraction=dn_sh,
            restore_elems=dn_rst,
        ),
        7: TensorSpec(
            7,
            "y_out",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": m_rows, "N": 4096}),
            m_rows * 4096 * 2,
            comm_chips=4,
        ),
    }
    ops = (
        Op("moe_pcie_in", "pcie_in", OpRole.PCIE, (0,), (3,), effectful=True),
        Op("moe_routed_gu", "routed_gu", OpRole.PROJ, (3, 1), (4,), shape=gu_sh),
        Op("moe_act", "act", OpRole.ACT, (4,), (5,)),
        Op("moe_routed_dn", "routed_dn", OpRole.PROJ, (5, 2), (6,), shape=dn_sh),
        Op("moe_pcie_out", "pcie_out", OpRole.PCIE, (6,), (7,), effectful=True),
    )
    return Program(f"moe_m{m_rows}", (0, 1, 2), (7,), ops, FrozenMapping(ts), chips_hint=4)


def test_weight_coupled_4chip_moe_topology_crossover_tp4_vs_2xtp2_vs_ep4() -> None:
    """Global solve proves TP4 wins at M=320 and 2xTP2 wins at M=1024 on one 5-op MoE chain."""
    m = Machine(chips=4)
    tp4_cut = ShapeTemplate(Space.HBM, "fp8", (("Rows", 320),), (AxisCut("TP4", 4, "chip"),))
    tp2_cut = ShapeTemplate(Space.HBM, "fp8", (("Rows", 320),), (AxisCut("TP2Pair", 2, "chip"),))
    assert classify_fetch_topology(tp4_cut, tp2_cut) == FetchTopology.INVALID
    assert price_bridge(tp4_cut, tp2_cut, m) is None
    assert classify_fetch_topology(tp4_cut, tp4_cut) == FetchTopology.NOOP

    sol_dec = solve(_moe_chain_prog(320), SearchSpec(machine=m, chips=4))
    assert sol_dec.verdict.verified
    assert sol_dec.lower_bound_us <= sol_dec.upper_bound_us + 1e-4
    assert all(
        "tp4" in sol_dec.chosen[op] and "2xtp2" not in sol_dec.chosen[op] for op in sol_dec.chosen
    )

    sol_pre = solve(_moe_chain_prog(1024), SearchSpec(machine=m, chips=4))
    assert sol_pre.verdict.verified
    assert sol_pre.lower_bound_us <= sol_pre.upper_bound_us + 1e-4
    assert all("2xtp2" in sol_pre.chosen[op] for op in sol_pre.chosen)


def test_attend_random_512b_gather_vrf_handoff_and_fp8_pv_ppc2() -> None:
    """Attention emits BF16 PV and 64-way FP8 PV PPC=2 with random 512B gather & VRF handoff."""
    m = Machine()
    kv_b = 104_857_600
    ts = {
        0: TensorSpec(
            0, "q", Space.DM, "bf16", FrozenMapping({"Rows": 256, "Q": 32768}), 16_777_216
        ),
        1: TensorSpec(
            1, "kv", Space.HBM, "u8", FrozenMapping({"Rows": 256, "KV": kv_b // 256}), kv_b
        ),
        2: TensorSpec(
            2,
            "out",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 256, "Out": 4096}),
            2_097_152,
            macs=2 * 256 * 640 * 64 * 512,
            restore_elems=140_509_184,
        ),
    }
    prog = Program(
        "att",
        (0, 1),
        (2,),
        (Op("attn_core", "attend", OpRole.ATTEND, (0, 1), (2,)),),
        FrozenMapping(ts),
    )
    cands = populate_candidates(prog, m)["attn_core"]
    bf16 = [c for c in cands if c.name.startswith("attend_bf16_pv_")]
    fp8 = [c for c in cands if c.name.startswith("attend_fp8_pv_ppc2_")]
    assert bf16 and fp8
    assert bf16[0].engine_us(Engine.DMA) > laws.gather(m, kv_b, 256, random_512b=False) * 1.3
    sol = solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified and sol.lower_bound_us <= sol.upper_bound_us + 1e-4
    assert sol.chosen["attn_core"].startswith("attend_fp8_pv_ppc2_")


def test_contraction_weight_stationary_charges_tdma_non_multicast_fanout() -> None:
    """Weight-stationary HBM activation broadcast charges serialized TDMA fanout, never free 16x."""
    m = Machine()
    rows, k, n = 320, 4096, 2560
    a_b, w_b, o_b = rows * k * 2, k * n * 2, rows * n * 2
    sh = ContractionShape(rows, k, n, groups=1)
    ts = {
        0: TensorSpec(0, "xh", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "K": k}), a_b),
        1: TensorSpec(
            1, "w", Space.HBM, "bf16", FrozenMapping({"K": k, "N": n}), w_b, weight_bytes=w_b
        ),
        2: TensorSpec(
            2, "y", Space.DM, "bf16", FrozenMapping({"Rows": rows, "N": n}), o_b, contraction=sh
        ),
    }
    prog = Program(
        "proj4",
        (0, 1),
        (2,),
        (Op("proj4", "proj", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    cands = populate_candidates(prog, m)["proj4"]
    wei_hbm = [c for c in cands if c.name.startswith("wei_") and "_hbm_" in c.name]
    assert wei_hbm
    stream_min = laws.gather(m, w_b) + laws.gather(m, a_b)
    assert any(c.engine_us(Engine.DMA) > stream_min + 15.0 for c in wei_hbm)
