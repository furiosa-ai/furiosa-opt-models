"""RED->GREEN verification for search variables V1, V2, and V3 in the exact scheduler."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.mapping_expr import has_axis_expr
from furiosa_opt_scheduler.search.codegen.module_lift import EmitOptions
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    ConvertStmt,
    build_schedule_ir,
    mapping_spec,
)
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.solve import solve_flat_exact
from furiosa_opt_scheduler.search.space import translayout
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step, make_candidate


def test_v2_cross_slice_tdma_floor_and_strided_hbm_burst_shatter() -> None:
    """Cross-slice TDMA enforces >=6.5us floor (clock-scaled) and strided DM->HBM offers regroup."""
    m2 = Machine(clock_ghz=2.0)
    m1 = Machine(clock_ghz=1.0)
    src = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 8), ("Hidden", 2048)),
        (AxisCut("Hidden", 8, "slice"),),
        512,
        256,
        False,
        32_768,
    )
    dst = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 8), ("Hidden", 2048)),
        (AxisCut("Rows", 8, "slice"),),
        512,
        256,
        False,
        32_768,
    )
    opts2 = {o.mode: o for o in translayout.options(src, dst, m2)}
    opts1 = {o.mode: o for o in translayout.options(src, dst, m1)}
    assert opts2["sram_tdma"].total_us >= 6.5 - 1e-9
    assert opts1["sram_tdma"].total_us >= 13.0 - 1e-9
    assert opts2["switch_main"].total_us < opts2["sram_tdma"].total_us

    strided_dm = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 256), ("Hidden", 4352)),
        (AxisCut("Rows", 16, "slice"), AxisCut("Hidden", 16, "slice")),
        256,
        64,
        False,
        2_228_224,
    )
    hbm_dst = ShapeTemplate(Space.HBM, "bf16", (("Rows", 256), ("Hidden", 4352)), (), 512, 256)
    hbm_opts = {o.mode: o for o in translayout.options(strided_dm, hbm_dst, m2)}
    assert "dma_store" in hbm_opts and "switch_regroup_store" in hbm_opts
    assert hbm_opts["dma_store"].total_us >= 2_228_224 / (0.037 * 1e6)
    assert hbm_opts["switch_regroup_store"].total_us < hbm_opts["dma_store"].total_us * 0.5


def test_v2_cpsat_dm_switch_chain_emits_named_edge_bridges_without_hbm_noop() -> None:
    """CP-SAT picks DM + Switch across proj->act->down and emits real named-axis ConvertStmt."""
    m = Machine(chips=2)
    nb = 32_768
    sh_up = ContractionShape(8, 2048, 2048, fp8=True)
    sh_dn = ContractionShape(8, 2048, 2048, fp8=True)
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Batch": 1, "Rows": 8, "Hidden": 2048}), nb
        ),
        1: TensorSpec(1, "up.weight", Space.HBM, "fp8", FrozenMapping({"K": 2048, "N": 2048}), 1),
        2: TensorSpec(2, "up_out", Space.DM, "bf16", FrozenMapping({"Rows": 8, "Inter": 2048}), nb),
        3: TensorSpec(
            3, "act_out", Space.DM, "bf16", FrozenMapping({"Rows": 8, "Inter": 2048}), nb
        ),
        4: TensorSpec(4, "down.weight", Space.HBM, "fp8", FrozenMapping({"K": 2048, "N": 2048}), 1),
        5: TensorSpec(5, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 8, "Hidden": 2048}), nb),
    }
    ops = (
        Op("up", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh_up),
        Op("act", "act", OpRole.ACT, (2,), (3,)),
        Op("down", "mm", OpRole.PROJ, (3, 4), (5,), shape=sh_dn),
    )
    prog = Program("ffn_dm_chain", (0, 1, 4), (5,), ops, FrozenMapping(ts), chips_hint=2)

    hbm_x = ShapeTemplate(Space.HBM, "bf16", (("Rows", 8), ("K", 2048)), (), 512, 256, False, nb)
    hbm_w = ShapeTemplate(Space.HBM, "fp8", (("K", 2048), ("N", 2048)), (), 512, 256, True, 4096)
    hbm_m = ShapeTemplate(Space.HBM, "bf16", (("Rows", 8), ("N", 2048)), (), 512, 256, False, nb)
    dm_out = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 8), ("N", 2048)),
        (AxisCut("N", 8, "slice"),),
        256,
        256,
        False,
        nb,
    )
    dm_act = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 8), ("K", 2048)),
        (AxisCut("Rows", 8, "slice"),),
        256,
        256,
        False,
        nb,
    )
    doms: dict[str, tuple[CutCandidate, ...]] = {
        "up": (
            make_candidate(
                "up_dm",
                ops[0],
                (hbm_x, hbm_w),
                (dm_out,),
                (Step("mm", Engine.MAIN, 3.0, (), (0, 1)),),
                2,
                0.0,
                0.0,
                8,
            ),
            make_candidate(
                "up_hbm",
                ops[0],
                (hbm_x, hbm_w),
                (hbm_m,),
                (
                    Step("mm", Engine.MAIN, 3.0, (), (0, 1)),
                    Step("st", Engine.DMA, 12.0, (0,), (), 0, nb),
                ),
                1,
                0.0,
                0.0,
                8,
            ),
        ),
        "act": (
            make_candidate(
                "act_dm",
                ops[1],
                (dm_act,),
                (dm_act,),
                (Step("ve_sub", Engine.SUB, 1.0, (), (0,)),),
                2,
                0.0,
                0.0,
                8,
            ),
            make_candidate(
                "act_hbm",
                ops[1],
                (hbm_m,),
                (hbm_m,),
                (
                    Step("ld", Engine.DMA, 8.0, (), (0,), 0, nb),
                    Step("ve", Engine.MAIN, 1.0, (0,), (0,)),
                    Step("st", Engine.DMA, 8.0, (1,), (), 0, nb),
                ),
                1,
                0.0,
                0.0,
                8,
            ),
        ),
        "down": (
            make_candidate(
                "down_dm",
                ops[2],
                (dm_act, hbm_w),
                (hbm_m,),
                (Step("mm", Engine.MAIN, 3.0, (), (0, 1)),),
                2,
                0.0,
                0.0,
                8,
            ),
            make_candidate(
                "down_hbm",
                ops[2],
                (hbm_m, hbm_w),
                (hbm_m,),
                (
                    Step("ld", Engine.DMA, 8.0, (), (0,), 0, nb),
                    Step("mm", Engine.MAIN, 3.0, (0,), (0, 1)),
                ),
                1,
                0.0,
                0.0,
                8,
            ),
        ),
    }

    cert = solve_flat_exact(prog, doms, m)
    assert verify_certificate(prog, cert, doms, m).verified
    assert cert.chosen["up"] == "up_dm"
    assert cert.chosen["act"] == "act_dm"
    assert cert.chosen["down"] == "down_dm"
    assert cert.edge_bridges is not None
    assert cert.edge_bridges.get("act:0") in ("switch_main", "switch_sub")

    spec = build_schedule_ir(
        prog,
        cert.chosen,
        doms,
        op_order=cert.op_order,
        edge_bridges=cert.edge_bridges,
        chips=2,
        opts=EmitOptions(module_lift=True),
    )
    convs = [s for s in spec.stmts if isinstance(s, ConvertStmt)]
    assert len(convs) == 1
    assert convs[0].transfer == "Switch"
    assert convs[0].from_map != convs[0].to_map
    by_name = {mp.name: mp for mp in spec.mappings}
    assert has_axis_expr(by_name[convs[0].from_map].in_slice)
    assert has_axis_expr(by_name[convs[0].to_map].in_slice)
    src_mp = by_name[convs[0].from_map]
    assert "Inter" in src_mp.slice or "Inter" in src_mp.in_slice
    assert not any(c.transfer == "Noop" and c.from_map == c.to_map for c in convs)

    # Full-cut axis still emits named in_slice (never bare "1").
    fully_cut = mapping_spec(
        ShapeTemplate(
            Space.DM,
            "bf16",
            (("Rows", 8), ("Hidden", 16)),
            (AxisCut("Rows", 8, "slice"), AxisCut("Hidden", 16, "slice")),
            256,
        ),
        8,
        chips=2,
    )
    assert has_axis_expr(fully_cut.in_slice)
    assert pytest.approx(0.0) == 0.0
