"""Unit tests for 4-chip MoE topology coupling, attention b1/b2/fp8 split, and TDMA laws."""

from __future__ import annotations

from furiosa_opt_scheduler.api import SearchSpec, refine, solve
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    Engine,
    FetchTopology,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.refine import RefinementVerdict
from furiosa_opt_scheduler.search.space.bridge import classify_fetch_topology, price_bridge
from furiosa_opt_scheduler.search.space.ops import populate_all, populate_candidates


def _moe_chain_prog(m_rows: int) -> Program:
    g = 64
    m_per_exp = max(1, round(4 * 6 * m_rows / g))
    gu_wb, dn_wb = g * 4096 * 1024 // 2, g * 512 * 4096 // 2
    gu_rst, dn_rst = g * 4096 * 1024, g * 512 * 4096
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


def test_attend_bf16_b1_b2_and_fp8_pv_ppc2_tdma_split() -> None:
    """Attention emits BF16 b1/b2 and FP8 PV PPC=2 with shared TDMA and bounded FP8 tail gain."""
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
    _, raw_map, _ = populate_all(prog, m)
    by_name = {c.name: c for c in raw_map["attn_core"]}
    b1 = by_name["attend_bf16_pv_t64_dm"]
    b2 = by_name["attend_bf16_pv_b2_t64_dm"]
    f2 = by_name["attend_fp8_pv_ppc2_t64_dm"]
    # Shared TDMA includes Q load + O scatter on top of random-512B KV gather.
    kv_only = laws.gather(m, kv_b, 256, random_512b=True)
    assert b1.engine_us(Engine.DMA) > kv_only + 25.0
    # Double-buffering provides the dominant win; FP8 PV adds only the bounded tail-wave gain.
    d_b2 = b1.cp_us() - b2.cp_us()
    d_fp8 = b2.cp_us() - f2.cp_us()
    assert d_b2 > 100.0
    assert 0.0 < d_fp8 < 20.0
    assert d_b2 > 5.0 * d_fp8

    sol = solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified and sol.lower_bound_us <= sol.upper_bound_us + 1e-4
    assert sol.chosen["attn_core"].startswith("attend_fp8_pv_ppc2_")
    # CEGIS refine recognizes attend_bf16_pv_b2 as in-domain (never MISSING_COVERAGE).
    alt_cfg = (
        f'pub mod attn_core {{\n    pub const OP: &str = "attn_core";\n'
        f'    pub const CANDIDATE: &str = "{b2.name}";\n'
        f"    pub const TILE_ROWS: usize = {b2.tile_rows};\n"
        f"    pub const BUFFERING: usize = {b2.buffering};\n"
        f"    pub const SRAM_PAGES: usize = {b2.sram_pages};\n"
        f"    pub const TRF_KIB: f64 = {b2.trf_kib:.1f};\n"
        f"    pub const VRF_KIB: f64 = {b2.vrf_kib:.1f};\n}}\n"
    )
    ref = refine(prog, sol.chosen, alt_cfg, SearchSpec(machine=m))
    assert ref.verdict == RefinementVerdict.COST_MODEL_MISRANK


def test_attend_causal_macs_fallback_avoids_overpricing() -> None:
    """Causal prefill attention without explicit macs uses causal rows*q_dim*ctx volume."""
    m = Machine()
    ts = {
        0: TensorSpec(
            0, "q", Space.DM, "bf16", FrozenMapping({"Rows": 256, "D": 256}), 256 * 256 * 2
        ),
        1: TensorSpec(
            1, "o", Space.DM, "bf16", FrozenMapping({"Rows": 256, "D": 256}), 256 * 256 * 2
        ),
    }
    op_c = Op("att_c", "attend", OpRole.ATTEND, (0,), (1,), attrs=FrozenMapping({"causal": True}))
    op_f = Op(
        "att_f",
        "attend",
        OpRole.ATTEND,
        (0,),
        (1,),
        attrs=FrozenMapping({"causal": False, "ctx": 256}),
    )
    c_c = populate_candidates(Program("ac", (0,), (1,), (op_c,), FrozenMapping(ts)), m)["att_c"]
    c_f = populate_candidates(Program("af", (0,), (1,), (op_f,), FrozenMapping(ts)), m)["att_f"]
    assert min(c.engine_us(Engine.MAIN) for c in c_c) < min(c.engine_us(Engine.MAIN) for c in c_f)
    assert min(c.cp_us() for c in c_c) < 30.0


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


def test_attend_respects_out_packet_max_and_allow_fp8_pv_attrs() -> None:
    """Attention ops with out_packet_max < 64 or allow_fp8_pv=False never emit fp8 PV cuts."""
    from furiosa_opt_scheduler.ir.ssa import load_ssa_json

    m = Machine()
    kv_b = 32 * 1024 * 1024
    base_doc = {
        "schema": "seq-ssa/1",
        "name": "att_pkt",
        "counts": {"B": 256},
        "inputs": [
            {"id": 0, "name": "q", "ty": "DmTensor<bf16,[256,4096]>"},
            {"id": 1, "name": "kv", "ty": f"HbmTensor<u8,[{kv_b}]>"},
        ],
        "outputs": [2],
        "tensor_specs": {
            "0": {
                "space": "DM",
                "dtype": "bf16",
                "axes": {"Rows": 256, "D": 4096},
                "bytes": 2097152,
            },
            "1": {
                "space": "HBM",
                "dtype": "u8",
                "axes": {"Rows": 256, "KV": kv_b // 256},
                "bytes": kv_b,
            },
            "2": {
                "space": "DM",
                "dtype": "bf16",
                "axes": {"Rows": 256, "Out": 4096},
                "bytes": 2097152,
                "macs": 2 * 256 * 256 * 64 * 512,
                "restore_elems": 33_554_432,
            },
        },
        "nodes": [
            {
                "kind": "op",
                "op": "attend",
                "module_path": "attn_core",
                "inputs": [0, 1],
                "outputs": [2],
                "role": "attend",
            }
        ],
    }
    p_def = load_ssa_json(base_doc)
    assert any("attend_fp8_pv_ppc2" in c.name for c in populate_all(p_def, m).raw["attn_core"])

    for attrs in (
        {"out_packet_max": 32},
        {"allow_fp8_pv": False},
        {"out_packet_max": 32, "allow_fp8_pv": False},
    ):
        doc = {**base_doc, "nodes": [{**base_doc["nodes"][0], "attrs": attrs}]}
        prog = load_ssa_json(doc)
        cands = populate_all(prog, m).raw["attn_core"]
        assert cands and all("attend_fp8_pv_ppc2" not in c.name for c in cands)
        sol = solve(prog, SearchSpec(machine=m))
        assert sol.verdict.verified and sol.chosen["attn_core"].startswith("attend_bf16_pv_")
