"""Multi-path hardware translayout algebra, engine offload, and TCB tamper checks."""

from __future__ import annotations

from dataclasses import replace

from furiosa_opt_scheduler.ir.program import (
    AxisCut,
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
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.solve import solve_flat_exact
from furiosa_opt_scheduler.search.space import translayout
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def test_slice0_32_cliff_prefers_hbm_repack_and_exposes_all_six_paths() -> None:
    m = Machine()
    src = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 256), ("N", 4096)),
        (AxisCut("N", 2, "cluster"), AxisCut("N", 32, "slice")),
        512,
        256,
    )
    dst = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 256), ("N", 4096)),
        (AxisCut("K", 2, "cluster"), AxisCut("K", 8, "slice")),
        512,
        256,
    )
    by_mode = {o.mode: o for o in translayout.options(src, dst, m)}
    assert {"switch_main", "switch_sub", "hbm_repack", "sram_tdma", "two_step_switch"} <= set(
        by_mode
    )
    assert by_mode["hbm_repack"].total_us < by_mode["switch_main"].total_us * 0.5

    intra_src = replace(src, cuts=(AxisCut("N", 32, "slice"),))
    intra_dst = replace(dst, cuts=(AxisCut("K", 8, "slice"),))
    chosen = translayout.resolve(intra_src, intra_dst, m)
    assert chosen is not None and chosen.mode == "hbm_repack"
    assert chosen.topology == FetchTopology.SLICE_SWITCH

    narrow_src = replace(src, run_bytes=16)
    narrow_dst = replace(dst, run_bytes=16)
    n_modes = {o.mode: o for o in translayout.options(narrow_src, narrow_dst, m)}
    assert "packed_p2" in n_modes
    assert n_modes["packed_p2"].total_us < n_modes["switch_main"].total_us


def test_main_busy_offload_selects_non_main_translayout_and_tcb_rejects_tamper() -> None:
    m = Machine()
    nb = 524288
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 4096}), nb),
        1: TensorSpec(1, "a", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 4096}), nb),
        2: TensorSpec(2, "b", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 4096}), nb),
        3: TensorSpec(3, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 4096}), nb),
    }
    ops = (
        Op("p", "ve", OpRole.VE, (0,), (1,)),
        Op("heavy", "ve", OpRole.VE, (0,), (2,)),
        Op("c", "add", OpRole.ADD, (1, 2), (3,)),
    )
    prog = Program("offload_translayout", (0,), (3,), ops, FrozenMapping(ts))
    c_in = ShapeTemplate(Space.DM, "bf16", (("Rows", 64), ("N", 4096)), (), 512, 256, False, nb)
    c_src = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 64), ("N", 4096)),
        (AxisCut("K", 8, "slice"),),
        512,
        256,
        False,
        nb,
    )
    c_dst = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 64), ("N", 4096)),
        (AxisCut("N", 8, "slice"),),
        512,
        256,
        False,
        nb,
    )
    doms = {
        "p": (
            CutCandidate(
                "p0",
                "p",
                (c_in,),
                (c_src,),
                (Step("m", Engine.MAIN, 2.0, (), (0,)),),
                (0,),
                2,
                0.0,
                0.0,
            ),
        ),
        "heavy": (
            CutCandidate(
                "h0",
                "heavy",
                (c_in,),
                (c_in,),
                (Step("m", Engine.MAIN, 40.0, (), (0,)),),
                (0,),
                2,
                0.0,
                0.0,
            ),
        ),
        "c": (
            CutCandidate(
                "c0",
                "c",
                (c_dst, c_in),
                (c_in,),
                (Step("m", Engine.MAIN, 2.0, (), (0, 1)),),
                (0,),
                2,
                0.0,
                0.0,
            ),
        ),
    }
    opts = {o.mode: o for o in translayout.options(c_src, c_dst, m)}
    assert "switch_main" in opts and "sram_tdma" in opts
    cert = solve_flat_exact(prog, doms, m)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified
    main_only_us = 2.0 + 40.0 + opts["switch_main"].total_us + 2.0
    assert cert.upper_bound_us < main_only_us - 0.5
    assert abs(cert.upper_bound_us - 44.0) < 1e-4
    assert cert.edge_bridges is not None
    assert cert.edge_bridges.get("c:0") in ("switch_sub", "sram_tdma", "hbm_repack")

    bad_mode = replace(cert, edge_bridges=FrozenMapping({"c:0": "nonexistent_mode"}))
    assert not verify_certificate(prog, bad_mode, doms, m).verified

    bad_key = replace(cert, edge_bridges=FrozenMapping({"ghost:0": "sram_tdma"}))
    assert not verify_certificate(prog, bad_key, doms, m).verified


def test_cross_cluster_replicated_split_hbm_beats_dm_to_dm() -> None:
    """With different cluster axes and 8x replication (16 MiB/wave), split-wave HBM beats DM->DM."""
    from furiosa_opt_scheduler.ir.program import ContractionShape
    from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
    from furiosa_opt_scheduler.search.space.loop_fusion import add_loop_fused_candidates

    m = Machine()
    assert abs(m.cross_cluster_dm_repl_tbps - 0.19) < 1e-9
    nb = 8 * 1024 * 1024
    src = ShapeTemplate(
        Space.DM,
        "fp8",
        (("Rows", 1024), ("N", 8192)),
        (AxisCut("G", 2, "cluster"), AxisCut("Rows", 16, "slice"), AxisCut("N", 16, "slice")),
        512,
        256,
        False,
        nb,
    )
    dst = ShapeTemplate(
        Space.DM,
        "fp8",
        (("Rows", 1024), ("K", 8192)),
        (AxisCut("Rows", 16, "slice"), AxisCut("K", 4, "slice")),
        512,
        256,
        False,
        nb,
    )
    by_mode = {o.mode: o for o in translayout.options(src, dst, m)}
    assert by_mode["hbm_repack"].total_us < by_mode["sram_tdma"].total_us * 0.5

    sh0 = ContractionShape(1024, 512, 1024, groups=8, fp8=True)
    sh1 = ContractionShape(1024, 8192, 4096, groups=1, fp8=True)
    ts = {
        0: TensorSpec(0, "x", Space.DM, "fp8", FrozenMapping({"Rows": 1024, "K": 4096}), 4_194_304),
        1: TensorSpec(1, "w0", Space.DM, "fp8", FrozenMapping({"K": 4096, "N": 8192}), 33_554_432),
        2: TensorSpec(
            2,
            "mid",
            Space.DM,
            "fp8",
            FrozenMapping({"Rows": 1024, "N": 8192}),
            nb,
            contraction=sh0,
        ),
        3: TensorSpec(3, "w1", Space.DM, "fp8", FrozenMapping({"K": 8192, "N": 4096}), 33_554_432),
        4: TensorSpec(
            4,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 1024, "N": 4096}),
            nb,
            contraction=sh1,
        ),
    }
    ops = (
        Op("p0", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh0),
        Op("p1", "mm", OpRole.PROJ, (2, 3), (4,), shape=sh1),
    )
    prog = Program("cross_cl_pipe", (0, 1, 3), (4,), ops, FrozenMapping(ts))
    x_t = ShapeTemplate(
        Space.DM, "fp8", (("Rows", 1024), ("K", 4096)), (), 512, 256, False, 4_194_304
    )
    w_t = ShapeTemplate(Space.DM, "fp8", (("K", 4096), ("N", 8192)), (), 512, 256, True, 33_554_432)
    y_t = ShapeTemplate(Space.DM, "bf16", (("Rows", 1024), ("N", 4096)), (), 512, 256, False, nb)
    b0 = CutCandidate(
        "p0_base",
        "p0",
        (x_t, w_t),
        (src,),
        (Step("mac", Engine.MAIN, 134.8, (), (0, 1)),),
        (0,),
        4,
        32.0,
        8.0,
        256,
        2,
        "p0_base",
        "repl",
    )
    b1 = CutCandidate(
        "p1_base",
        "p1",
        (dst, w_t),
        (y_t,),
        (Step("mac", Engine.MAIN, 136.0, (), (0, 1)),),
        (0,),
        4,
        32.0,
        8.0,
        256,
        2,
        "p1_base",
        "repl",
    )
    raw = {"p0": [b0], "p1": [b1]}
    add_loop_fused_candidates(prog, raw, m)
    dm_r = replay_program_primal(prog, {"p0": "p0_base_rot_b3", "p1": "p1_base_rot_b3"}, raw, m)
    hbm_r = replay_program_primal(
        prog, {"p0": "p0_base_rot_b3_hbm", "p1": "p1_base_rot_b3_hbm"}, raw, m
    )
    assert dm_r.timeline is not None and not dm_r.errors
    assert hbm_r.timeline is not None and not hbm_r.errors
    assert hbm_r.timeline.makespan_us < dm_r.timeline.makespan_us - 50.0


def test_fanout_stage() -> None:
    """Eight-way cross-cluster/PE DM broadcast is priced >2.5x slower than HBM3 staging."""
    m = Machine()
    for rows, nb in ((128, 1_179_648), (256, 2_359_296)):
        src = ShapeTemplate(
            Space.DM,
            "fp8",
            (("Rows", rows), ("K", 9216)),
            (AxisCut("K", 2, "cluster"), AxisCut("K", 4, "pe"), AxisCut("Rows", 64, "slice")),
            512,
            256,
            False,
            nb,
        )
        dst = ShapeTemplate(
            Space.DM,
            "fp8",
            (("Rows", rows), ("K", 9216)),
            (AxisCut("K", 4, "slice"), AxisCut("K", 2, "slice"), AxisCut("Rows", 64, "slice")),
            512,
            256,
            False,
            nb,
        )
        by_mode = {o.mode: o for o in translayout.options(src, dst, m)}
        assert translayout.dm_fanout(src, dst) == 8
        assert by_mode["sram_tdma"].total_us > by_mode["hbm_repack"].total_us * 2.5
