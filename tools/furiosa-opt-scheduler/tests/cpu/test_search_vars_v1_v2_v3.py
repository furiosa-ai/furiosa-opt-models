"""RED->GREEN verification for search variables V1, V2, and V3 in the exact scheduler."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import api
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    Branch,
    BranchArm,
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    SsaError,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.leaf_branch import build_multicell_schedule
from furiosa_opt_scheduler.search.codegen.mapping_expr import has_axis_expr
from furiosa_opt_scheduler.search.codegen.module_lift import EmitOptions
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    BeginStmt,
    BranchStmt,
    ConvertStmt,
    ForStmt,
    RunStmt,
    ScheduleStmt,
    build_schedule_ir,
    mapping_spec,
)
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.multicell import (
    HardwareConstraint,
    prove_multicell_optimal,
)
from furiosa_opt_scheduler.search.solver.solve import solve_flat_exact
from furiosa_opt_scheduler.search.space import translayout
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step, make_candidate
from furiosa_opt_scheduler.search.space.ops import populate_all, populate_candidates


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


def wide_proj_prog(name: str, rows: int, k: int, n: int, *, live_rows: int = 0) -> Program:
    sh = ContractionShape(rows, k, n, fp8=True)
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "Hidden": k}), rows * k * 2
        ),
        1: TensorSpec(
            1,
            "proj.weight",
            Space.HBM,
            "fp8",
            FrozenMapping({"Hidden": k, "Inter": n}),
            k * n,
            weight_bytes=k * n,
            fp8=True,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "Inter": n}),
            rows * n * 2,
            contraction=sh,
        ),
    }
    attrs = FrozenMapping({"live_rows": live_rows}) if live_rows > 0 else FrozenMapping({})
    op = Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh, attrs=attrs)
    return Program(name, (0, 1), (2,), (op,), FrozenMapping(ts), chips_hint=1)


def test_v1_stationarity_w1_panel2_distinct_mappings_and_idle_row_skip() -> None:
    """Solver picks act w1 (tr=8) at B1/B8, wei panel2 at C256/C1024, and skips idle rows."""
    m = Machine(chips=1)
    for rows in (1, 8):
        p = wide_proj_prog(f"proj_b{rows}", rows, 2048, 4096)
        raw_doms = populate_candidates(p, m)
        stat_doms = {
            "proj": tuple(c for c in raw_doms["proj"] if c.name.startswith(("act_", "wei_")))
        }
        cert = solve_flat_exact(p, stat_doms, m)
        assert verify_certificate(p, cert, stat_doms, m).verified
        win = next(c for c in stat_doms["proj"] if c.name == cert.chosen["proj"])
        assert win.name.startswith("act_") and win.tile_rows == rows and "_t8_" in win.name
        act_m = mapping_spec(win.in_cuts[0], win.tile_rows, p.tensors[0])
        wei_alt = next(c for c in stat_doms["proj"] if c.name.startswith("wei_"))
        wei_m = mapping_spec(wei_alt.out_cuts[0], wei_alt.tile_rows, p.tensors[2])
        act_out_m = mapping_spec(win.out_cuts[0], win.tile_rows, p.tensors[2])
        assert (act_m.name, act_out_m.name) != (
            mapping_spec(wei_alt.in_cuts[0], wei_alt.tile_rows, p.tensors[0]).name,
            wei_m.name,
        )

    for rows in (256, 1024):
        p_wide = wide_proj_prog(f"wide_c{rows}", rows, 5120, 34816)
        raw_w = populate_candidates(p_wide, m)
        stat_w = {"proj": tuple(c for c in raw_w["proj"] if c.name.startswith(("act_", "wei_")))}
        cert_w = solve_flat_exact(p_wide, stat_w, m)
        assert verify_certificate(p_wide, cert_w, stat_w, m).verified
        win_w = next(c for c in stat_w["proj"] if c.name == cert_w.chosen["proj"])
        assert win_w.name.startswith("wei_") and win_w.buffering == 2
        opts_no_lift = EmitOptions(module_lift=False)
        dm_w = mapping_spec(win_w.out_cuts[0], win_w.tile_rows, p_wide.tensors[2])
        act_alt = next(
            c
            for c in stat_w["proj"]
            if c.name.startswith("act_") and c.out_cuts[0].space == Space.DM
        )
        dm_a = mapping_spec(act_alt.out_cuts[0], act_alt.tile_rows, p_wide.tensors[2])
        assert dm_w.name != dm_a.name
        assert dm_w.sequence != dm_a.sequence or dm_w.slice != dm_a.slice
        p_chain = Program(
            f"wide_chain_{rows}",
            (0, 1),
            (3,),
            (
                p_wide.all_ops()[0],
                Op("post", "act", OpRole.ACT, (2,), (3,)),
            ),
            FrozenMapping(
                {
                    **p_wide.tensors.to_dict(),
                    3: TensorSpec(
                        3,
                        "z",
                        Space.DM,
                        "bf16",
                        FrozenMapping({"Rows": rows, "Inter": 34816}),
                        rows * 34816 * 2,
                    ),
                }
            ),
            chips_hint=1,
        )
        post_c = make_candidate(
            "post_dm",
            p_chain.all_ops()[1],
            (ShapeTemplate(Space.DM, "bf16", (("Rows", rows), ("Inter", 34816)), (), 512, 256),),
            (ShapeTemplate(Space.DM, "bf16", (("Rows", rows), ("Inter", 34816)), (), 512, 256),),
            (Step("ve_sub", Engine.SUB, 1.0, (), (0,)),),
            2,
            0.0,
            0.0,
            rows,
        )
        c_doms = {"proj": stat_w["proj"], "post": (post_c,)}
        spec_w = build_schedule_ir(
            p_chain, {"proj": win_w.name, "post": "post_dm"}, c_doms, chips=1, opts=opts_no_lift
        )
        spec_a = build_schedule_ir(
            p_chain, {"proj": act_alt.name, "post": "post_dm"}, c_doms, chips=1, opts=opts_no_lift
        )
        assert {mp.name for mp in spec_w.mappings} != {mp.name for mp in spec_a.mappings}

    p_full = wide_proj_prog("env512_full", 512, 2048, 4096)
    p_live = wide_proj_prog("env512_live64", 512, 2048, 4096, live_rows=64)
    c_full = solve_flat_exact(p_full, populate_candidates(p_full, m), m)
    c_live = solve_flat_exact(p_live, populate_candidates(p_live, m), m)
    assert c_live.upper_bound_us < c_full.upper_bound_us * 0.75


def test_v1_multicell_1d_dp_multi_regime_and_runtime_loop_lowering() -> None:
    """Exact 1D DP emits multi-regime §2a branches (w1/w4/w8/w16) lowered with runtime ForStmt."""
    m = Machine(chips=1)
    cells = [wide_proj_prog(f"r{r}", r, 2048, 2048) for r in (8, 32, 64, 512)]
    dm_w = ShapeTemplate(
        Space.HBM, "fp8", (("K", 2048), ("N", 2048)), (), 512, 256, True, 4_194_304
    )

    def regime_cands(cell: Program, rows: int) -> tuple[CutCandidate, ...]:
        op = cell.all_ops()[0]
        hbm_x = ShapeTemplate(Space.HBM, "bf16", (("Rows", rows), ("K", 2048)), (), 512, 256)
        dm_y = ShapeTemplate(Space.DM, "bf16", (("Rows", rows), ("N", 2048)), (), 512, 256)
        specs = (
            ("act_w1", 8, 4.0 if rows <= 8 else (60.0 if rows <= 32 else 220.0), 4.0),
            ("act_w4", 32, 40.0 if rows <= 8 else (10.0 if rows <= 32 else 180.0), 16.0),
            ("act_w8", 64, 90.0 if rows <= 32 else (16.0 if rows <= 64 else 160.0), 32.0),
            ("act_w16", 128, 140.0 if rows <= 64 else 38.0, 48.0),
        )
        return tuple(
            make_candidate(
                f"{pk}_r{rows}",
                op,
                (hbm_x, dm_w),
                (dm_y,),
                (Step("mm", Engine.MAIN, us, (), (0, 1)),),
                2,
                trf,
                2.0,
                tr,
                1,
                pk,
            )
            for pk, tr, us, trf in specs
        )

    doms = [{"proj": regime_cands(c, r)} for c, r in zip(cells, (8, 32, 64, 512), strict=True)]
    res = prove_multicell_optimal(cells, doms, m, max_regimes=4, branch_drain_us=2.0)
    assert res.verified
    assert len(res.regimes) == 4
    assert len(res.regime_branches) == 3
    assert [b.threshold_rows for b in res.regime_branches] == [8, 32, 64]
    for br in res.regime_branches:
        assert br.evidence.constraint == HardwareConstraint.TRF
        assert br.evidence.net_gain_us > 0.0
        assert br.cond == f"live_rows <= {br.threshold_rows}"

    spec = build_multicell_schedule(cells[-1], res, doms[-1], low_domains=doms[0], chips=1)
    conds: list[str] = []
    loops: list[ForStmt] = []

    def walk(stmts: list[ScheduleStmt]) -> None:
        for st in stmts:
            if isinstance(st, BranchStmt):
                conds.append(st.cond)
                walk(st.then_body)
                walk(st.else_body)
            elif isinstance(st, ForStmt):
                loops.append(st)
                walk(st.body)

    walk(spec.stmts)
    assert conds == ["live_rows <= 8", "live_rows <= 32", "live_rows <= 64"]
    assert "true" not in conds
    assert any("live_rows.div_ceil(128)" == lp.bound for lp in loops)
    assert populate_all(cells[0], m).pruned["proj"]


def test_v3_main_tdma_sub_offload_hoisted_begin_and_chiponce_branch_guard() -> None:
    """fos.solve emits (Main, Tdma), Sub on non-saturated pointwise, and hoisted BeginStmt."""
    m = Machine(chips=2)
    nb = 65_536
    sh = ContractionShape(16, 2048, 2048, fp8=True)
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 16, "Hidden": 2048}), nb),
        1: TensorSpec(
            1,
            "o_proj.weight",
            Space.HBM,
            "fp8",
            FrozenMapping({"Hidden": 2048, "Out": 2048}),
            2048 * 2048,
            weight_bytes=2048 * 2048,
            fp8=True,
        ),
        2: TensorSpec(
            2, "own", Space.DM, "bf16", FrozenMapping({"Rows": 16, "Out": 2048}), nb, contraction=sh
        ),
        3: TensorSpec(3, "peer", Space.DM, "bf16", FrozenMapping({"Rows": 16, "Out": 2048}), nb),
        4: TensorSpec(4, "side_a", Space.DM, "bf16", FrozenMapping({"Rows": 16, "Out": 2048}), nb),
        5: TensorSpec(5, "sum_out", Space.DM, "bf16", FrozenMapping({"Rows": 16, "Out": 2048}), nb),
        6: TensorSpec(6, "y", Space.DM, "bf16", FrozenMapping({"Rows": 16, "Out": 2048}), nb),
        7: TensorSpec(
            7,
            "side_mm",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 16, "Out": 2048}),
            nb,
            contraction=sh,
        ),
        8: TensorSpec(8, "z", Space.DM, "bf16", FrozenMapping({"Rows": 16, "Out": 2048}), nb),
    }
    ops = (
        Op("o_proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),
        Op(
            "reduce_begin",
            "chip_shuffle",
            OpRole.PCIE,
            (2,),
            (3,),
            effectful=True,
            attrs=FrozenMapping(
                {
                    "phase": "begin",
                    "pair_with": "reduce",
                    "transfer": "Tdma",
                    "collective": "all_reduce",
                }
            ),
        ),
        Op("side_proj", "mm", OpRole.PROJ, (0, 1), (7,), shape=sh),
        Op("side_add", "add", OpRole.ADD, (2, 2), (4,)),
        Op(
            "reduce_finish",
            "add_peer",
            OpRole.ADD,
            (2, 3),
            (5,),
            attrs=FrozenMapping({"phase": "finish", "pair_with": "reduce"}),
        ),
        Op("merge_a", "add", OpRole.ADD, (5, 4), (6,)),
        Op("merge_b", "add", OpRole.ADD, (6, 7), (8,)),
    )
    prog = Program("dual_eng_begin", (0, 1), (8,), ops, FrozenMapping(ts), chips_hint=2)
    sol = api.solve(prog, api.SearchSpec(machine=m, chips=2))
    assert sol.verdict.verified
    spec = api.parse_schedule_json(sol.schedule_json)

    runs = [s for s in spec.stmts if isinstance(s, RunStmt)]
    begins = [s for s in spec.stmts if isinstance(s, BeginStmt)]
    assert any(r.path == "o_proj" and r.context == "Main" and r.transfer == "Tdma" for r in runs)
    assert any(r.context == "Sub" for r in runs)
    assert len(begins) == 1
    assert begins[0].path == "reduce" and begins[0].context == "Tdma"
    finish_run = next(r for r in runs if r.path == "reduce")
    assert begins[0].state_bind in finish_run.args
    assert spec.stmts.index(begins[0]) < spec.stmts.index(finish_run)

    bad_ops = (
        Op(
            "reduce_begin",
            "chip_shuffle",
            OpRole.PCIE,
            (0,),
            (3,),
            attrs=FrozenMapping({"phase": "begin", "pair_with": "reduce", "transfer": "Tdma"}),
        ),
        Branch(
            "guard",
            (
                BranchArm(
                    "arm0",
                    (
                        Op(
                            "reduce_finish",
                            "add_peer",
                            OpRole.ADD,
                            (0, 3),
                            (5,),
                            attrs=FrozenMapping({"phase": "finish", "pair_with": "reduce"}),
                        ),
                    ),
                    (5,),
                ),
            ),
            (5,),
        ),
    )
    bad_prog = Program("bad_cross_branch", (0,), (5,), bad_ops, FrozenMapping(ts), chips_hint=2)
    dm_t = ShapeTemplate(Space.DM, "bf16", (("Rows", 16), ("Out", 2048)), (), 512, 256)
    bad_doms = {
        "reduce_begin": (
            make_candidate(
                "rb0",
                bad_ops[0],
                (dm_t,),
                (dm_t,),
                (Step("tdma_shuffle", Engine.COLLECTIVE, 4.0, (), (0,), nb),),
            ),
        ),
        "reduce_finish": (
            make_candidate(
                "rf0",
                bad_ops[1].arms[0].body[0],  # type: ignore[arg-type]
                (dm_t, dm_t),
                (dm_t,),
                (Step("ve_main", Engine.MAIN, 1.0, (), (0, 1)),),
            ),
        ),
    }
    with pytest.raises(SsaError, match="BranchStmt"):
        build_schedule_ir(
            bad_prog,
            {"reduce_begin": "rb0", "reduce_finish": "rf0"},
            bad_doms,
            chips=2,
            opts=EmitOptions(module_lift=False),
        )
