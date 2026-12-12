"""Regression tests for Fold carry back-edge CP-SAT pricing and Wave 41 active physics/verifiers."""

from __future__ import annotations

from furiosa_opt_scheduler import Machine
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import RlirCommand, RlirGraph
from furiosa_opt_scheduler.search.proof.rlir_defects import DefectKind
from furiosa_opt_scheduler.search.proof.rlir_verify import detect_defects
from furiosa_opt_scheduler.search.solver.solve import solve_hierarchical_exact
from furiosa_opt_scheduler.search.space import translayout
from furiosa_opt_scheduler.search.space.ops import populate_all


def test_fold_carry_backedge_prices_hbm_to_dm_and_selects_256b_norm() -> None:
    """CP-SAT prices Fold carry_out (HBM) -> carry_in (DM) and picks norm_dm_w256 over 64 B."""
    rows, hidden, inter = 128, 5120, 1024
    act_nb = rows * hidden * 2
    w_nb = hidden * inter
    sh_up = ContractionShape(rows, hidden, inter, fp8=True)
    sh_dn = ContractionShape(rows, inter, hidden, fp8=True)
    ts = {
        0: TensorSpec(
            0, "x_init", Space.DM, "bf16", FrozenMapping({"Rows": rows, "H": hidden}), act_nb
        ),
        1: TensorSpec(
            1, "x_in", Space.DM, "bf16", FrozenMapping({"Rows": rows, "H": hidden}), act_nb
        ),
        2: TensorSpec(
            2, "norm_y", Space.DM, "bf16", FrozenMapping({"Rows": rows, "H": hidden}), act_nb
        ),
        3: TensorSpec(
            3,
            "w_up",
            Space.HBM,
            "fp8",
            FrozenMapping({"H": hidden, "I": inter}),
            w_nb,
            weight_bytes=w_nb,
            fp8=True,
        ),
        4: TensorSpec(
            4,
            "mid",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "I": inter}),
            rows * inter * 2,
            contraction=sh_up,
        ),
        5: TensorSpec(
            5,
            "w_dn",
            Space.HBM,
            "fp8",
            FrozenMapping({"I": inter, "H": hidden}),
            w_nb,
            weight_bytes=w_nb,
            fp8=True,
        ),
        6: TensorSpec(
            6,
            "dn",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "H": hidden}),
            act_nb,
            contraction=sh_dn,
        ),
        7: TensorSpec(
            7, "x_out", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "H": hidden}), act_nb
        ),
        8: TensorSpec(
            8, "y_final", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "H": hidden}), act_nb
        ),
    }
    body = (
        Op("in_norm", "rms_norm", OpRole.NORM, (1,), (2,)),
        Op("up_proj", "linear", OpRole.PROJ, (2, 3), (4,), shape=sh_up),
        Op("dn_proj", "linear", OpRole.PROJ, (4, 5), (6,), shape=sh_dn),
        Op("res_add", "add", OpRole.ADD, (1, 6), (7,)),
    )
    fold = Fold("layers", "L", 16, (0,), (1,), (7,), (8,), body)
    prog = Program("fold_backedge_256b", (0, 3, 5), (8,), (fold,), FrozenMapping(ts), chips_hint=2)
    m = Machine(chips=2)
    pack = populate_all(prog, m, chips=2)
    # Constrain res_add to HBM output so carry_out arrives from HBM on iterations 1..15.
    doms = {
        k: (tuple(c for c in v if c.out_cuts[0].space == Space.HBM) if k == "res_add" else v)
        for k, v in pack.pruned.items()
    }
    assert any(c.name == "norm_dm_1w" for c in doms["in_norm"])
    assert any(c.name == "norm_dm_w256" for c in doms["in_norm"])

    cert = solve_hierarchical_exact(prog, doms, m, chips=2)
    chosen = next(c for c in doms["in_norm"] if c.name == cert.chosen["in_norm"])
    assert chosen.in_cuts[0].space == Space.DM
    assert chosen.in_cuts[0].run_bytes == 256
    assert "w256" in chosen.name


def test_v17_pdma_prefix_1pe_dmdm_and_mcast32_active_engine() -> None:
    """Active engine exposes to_hbm_prefix, caps 1-PE DM->DM at ~100 GB/s, and prices 32x mcast."""
    m4 = Machine(chips=4)
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "fp8", FrozenMapping({"Rows": 128, "H": 4096}), 524_288, fp8=True
        ),
        1: TensorSpec(
            1, "y", Space.HBM, "fp8", FrozenMapping({"Rows": 128, "H": 4096}), 524_288, fp8=True
        ),
    }
    op_pfx = Op(
        "bcast",
        "broadcast",
        OpRole.PCIE,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {"collective": "broadcast", "to_hbm_prefix": True, "pdma_prefix_rows": 128}
        ),
    )
    prog_pfx = Program("pfx_bcast", (0,), (1,), (op_pfx,), FrozenMapping(ts), chips_hint=4)
    pk = populate_all(prog_pfx, m4, chips=4)
    pfx_c = [c for c in pk.raw["bcast"] if "_prefix_" in c.name]
    assert pfx_c and 46.0 <= min(c.cp_us() for c in pfx_c) <= 52.0

    # 1-PE -> 32-PE DM->DM fan-out hits ~100 GB/s ceiling (~40 us for 4 MiB).
    src_1pe = ShapeTemplate(
        Space.DM,
        "bf16",
        (("N", 2_097_152),),
        (AxisCut("N", 8, "slice"),),
        active_slices=8,
        nbytes_override=4_194_304,
    )
    dst_32pe = ShapeTemplate(
        Space.DM,
        "bf16",
        (("N", 2_097_152),),
        (AxisCut("N", 256, "slice"),),
        active_slices=256,
        nbytes_override=4_194_304,
    )
    opts = translayout.options(src_1pe, dst_32pe, m4)
    tdma = next(o for o in opts if o.mode == "sram_tdma")
    assert 38.0 <= tdma.total_us <= 44.0

    # Overlapped 32x DM-multicast slows to ~45.3 us/win so 8x replication beats 32x.
    m2 = Machine(chips=2)
    kv_ts = {
        0: TensorSpec(0, "q", Space.DM, "bf16", FrozenMapping({"Rows": 256, "H": 2048}), 1_048_576),
        1: TensorSpec(
            1, "kv", Space.HBM, "bf16", FrozenMapping({"Win": 32, "B": 524_288}), 33_554_432
        ),
        2: TensorSpec(2, "o", Space.DM, "bf16", FrozenMapping({"Rows": 256, "H": 2048}), 1_048_576),
    }

    def mcast_cost(mc: int) -> float:
        op_a = Op(
            "attn",
            "attention",
            OpRole.ATTEND,
            (0, 1),
            (2,),
            attrs=FrozenMapping(
                {
                    "direct_multicast_gather": True,
                    "prefix_windows": 32,
                    "prefix_multicast": mc,
                    "window_bytes": 1_048_576,
                    "compute_window_us": 27.83,
                }
            ),
        )
        p = Program(f"mc_{mc}", (0, 1), (2,), (op_a,), FrozenMapping(kv_ts), chips_hint=2)
        pka = populate_all(p, m2, chips=2)
        return min(
            c.cp_us() for c in pka.raw["attn"] if c.name.startswith("attend_shared_direct_mcast_")
        )

    assert mcast_cost(8) < mcast_cost(32)
    assert mcast_cost(32) >= 31 * 44.0


def test_rlir_verifiers_pdma_loop_stotab_and_sram_tail_8b() -> None:
    """verify_rlir detects loop pdma barrier, StoTab in pdma, and <8 B HBM<->DM tail."""

    def cmd(idx: int, path: str, kind: str, name: str, b: int, e: int, detail: str) -> RlirCommand:
        return RlirCommand(idx, path, kind, "Main", name, b, e, (), (), (), (), (), (), detail)

    m = Machine(chips=4)
    g_bad = RlirGraph(
        schema="1.0",
        commands=(
            cmd(
                0, "root/loop/pdma0", "PcieDmaDramToDram", "bcast_chunk", 0, 40_000, "loop_limit=4"
            ),
            cmd(
                1, "root/pdma_ov", "PcieDmaDramToDram", "bcast_ov", 50_000, 180_000, "to_hbm_prefix"
            ),
            cmd(
                2,
                "root/stotab0",
                "Renegade::StoTab",
                "restore_gu",
                60_000,
                91_500,
                "fetch_table_lookup",
            ),
            cmd(
                3,
                "root/bad_tail",
                "Dma.EtoS",
                "lengths_load",
                200_000,
                205_000,
                "dram -> sram sram_tail_bytes=4",
            ),
        ),
    )
    kinds = {d.kind for d in detect_defects(g_bad, m)}
    assert DefectKind.PDMA_LOOP_BARRIER in kinds
    assert DefectKind.PDMA_STOTAB_SERIAL in kinds
    assert DefectKind.SRAM_TAIL_8B_ALIGN in kinds

    g_clean = RlirGraph(
        schema="1.0",
        commands=(
            cmd(
                0,
                "root/pdma_pfx",
                "PcieDmaDramToDram",
                "bcast_pfx",
                0,
                140_000,
                "to_hbm_prefix prefix_extent=1",
            ),
            cmd(
                1,
                "root/stotab_after",
                "Renegade::StoTab",
                "restore_gu",
                145_000,
                175_000,
                "fetch_table_lookup",
            ),
            cmd(
                2,
                "root/h2h_ok",
                "Dma.EtoE",
                "lengths_h2h",
                180_000,
                185_000,
                "dram -> dram inner_run_bytes=4",
            ),
            cmd(
                3,
                "root/bcast_ok",
                "Dma.EtoS",
                "lengths_bc",
                190_000,
                195_000,
                "dram -> sram broadcast_slices=1 inner_run_bytes=4",
            ),
        ),
    )
    clean_kinds = {d.kind for d in detect_defects(g_clean, m)}
    assert DefectKind.PDMA_LOOP_BARRIER not in clean_kinds
    assert DefectKind.PDMA_STOTAB_SERIAL not in clean_kinds
    assert DefectKind.SRAM_TAIL_8B_ALIGN not in clean_kinds
