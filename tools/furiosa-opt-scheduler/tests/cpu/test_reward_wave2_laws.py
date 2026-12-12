"""TDD RED->GREEN tests for Wave-2 silicon reward laws and coverage axis API safety."""

from __future__ import annotations

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler import (
    CoverageAxis,
    Machine,
    ResourceFloor,
    ScopedBound,
    SearchCoverage,
    SearchSpec,
    microbatch_program,
    prove_interval_bounds,
    ratchet,
    solve,
)
from furiosa_opt_scheduler.ir.program import (
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import laws
from tests.calibration import step_laws, vpu_laws


def test_coverage_axis_export_and_type_safety() -> None:
    """Top-level CoverageAxis matches cost.coverage and rejects six-axis SearchAxis misuse."""
    assert fos.CoverageAxis is CoverageAxis
    assert fos.cost.CoverageAxis is CoverageAxis
    assert fos.cost.SearchAxis is CoverageAxis
    assert fos.SearchAxis is not CoverageAxis

    single = SearchCoverage.single_stream()
    assert single.has(CoverageAxis.LEAF_TILING)
    assert not single.has(CoverageAxis.STEP_OVERLAP)
    bound = ScopedBound(ResourceFloor(main_us=50.0), 75.0, 80.0, single)
    assert bound.step_overlap_missing

    with pytest.raises(TypeError, match="CoverageAxis"):
        SearchCoverage(frozenset((fos.SearchAxis.MAPPING_TILING_WAVE,)))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CoverageAxis"):
        single.has(fos.SearchAxis.MAPPING_TILING_WAVE)  # type: ignore[arg-type]


def test_collective_split_fixed_sync_floor_red_to_green() -> None:
    """2-chip PCIe split regresses when 15 us/launch extra sync exceeds hidden intra-layer Main."""
    m = Machine(chips=2)
    iv = m.interval_pair()
    # Prior naive linear split ignored the 15 us per-launch sync floor and flipped ranking.
    red = ratchet.Pair(
        "split_red",
        ratchet.Arm("unsplit", 58_708.0, 58_708.0),
        ratchet.Arm("split", 59_629.0, 56_916.0),
        noise=50.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    fine = step_laws.collective_split_us(m, 524_288, 3, 28.0, splits=2, layers=64, base_us=50_258.4)
    assert not fine.prefer_split
    assert fine.extra_sync_us == pytest.approx(64 * 45.0)
    assert fine.split_us > fine.unsplit_us
    green = ratchet.Pair(
        "split_green",
        ratchet.Arm("unsplit", 58_708.0, fine.unsplit_us),
        ratchet.Arm("split", 59_629.0, fine.split_us),
        noise=50.0,
    )
    assert green.status() == ratchet.RankStatus.OK

    # Coarse step-level Main (>= 100 us) strictly amortizes extra sync barriers.
    coarse = step_laws.collective_split_us(m, 524_288, 2, 122.0, splits=2, layers=64)
    assert coarse.prefer_split and coarse.split_us < coarse.unsplit_us

    lo = step_laws.collective_split_us(iv.lo, 524_288, 3, 28.0, splits=2, layers=64)
    hi = step_laws.collective_split_us(iv.hi, 524_288, 3, 28.0, splits=2, layers=64)
    assert lo.unsplit_us <= fine.unsplit_us - 50_258.4 + 1e-9 <= hi.unsplit_us + 1e-9
    assert lo.split_us <= fine.split_us - 50_258.4 + 1e-9 <= hi.split_us + 1e-9


def test_branch_seam_spill_mixed_vs_single_branch() -> None:
    """Extra sibling-branch pages fit alone but spill SRAM when both runtime branches execute."""
    m = Machine(chips=2)
    iv = m.interval_pair()
    single = step_laws.branch_seam_spill_us(
        m, 10, 9, both_branches_active=False, layers=16, base_us=50_000.0
    )
    compact = step_laws.branch_seam_spill_us(
        m, 10, 6, both_branches_active=True, layers=16, base_us=65_774.0
    )
    spilled = step_laws.branch_seam_spill_us(
        m, 10, 9, both_branches_active=True, layers=16, base_us=65_774.0
    )
    assert not single.spills and single.spill_us == 0.0
    assert not compact.spills and compact.spill_us == 0.0
    assert spilled.spills and spilled.overflow_pages == 3
    assert spilled.total_us > compact.total_us + 2_000.0

    lo = step_laws.branch_seam_spill_us(iv.lo, 10, 9, both_branches_active=True, layers=16)
    hi = step_laws.branch_seam_spill_us(iv.hi, 10, 9, both_branches_active=True, layers=16)
    assert lo.spill_us <= spilled.spill_us + 1e-9 <= hi.spill_us + 1e-9


def test_tiled_tdma_shuffle_and_contended_pdma_red_to_green() -> None:
    """Per-tile tdma_shuffle_max_bytes accepts 2 MiB tiled DM->DM over contended 2x1 MiB PDMA."""
    m = Machine(chips=2)
    iv = m.interval_pair()
    two_mib, half_mib, one_mib = 2_097_152, 524_288, 1_048_576

    # Monolithic 2 MiB stays PDMA; tiled 4x512 KiB or 2x1 MiB chooses TDMA.
    assert not laws.prefer_tdma_chip_shuffle(m, two_mib)
    assert laws.prefer_tdma_chip_shuffle(m, two_mib, tile_bytes=half_mib, per_slice_bytes=2048)
    assert laws.prefer_tdma_chip_shuffle(m, two_mib, tile_bytes=one_mib)
    tdma_ch = laws.intra_node_shuffle_us(m, two_mib, tile_bytes=half_mib, per_slice_bytes=2048)
    assert tdma_ch.engine == "tdma"
    assert tdma_ch.latency_us == pytest.approx(66.6)

    half0 = laws.pdma_hbm_shuffle(m, one_mib, concurrent_hbm_traffic=True, include_bounce=False)
    half1 = laws.pdma_hbm_shuffle(m, one_mib, concurrent_hbm_traffic=False, include_bounce=False)
    half0_bounce = laws.pdma_hbm_shuffle(
        m, one_mib, concurrent_hbm_traffic=True, include_bounce=True, three_tensor_bounce=True
    )
    assert half0 == pytest.approx(88.5)
    assert half1 == pytest.approx(55.8)
    assert half0 + half1 == pytest.approx(144.3)
    assert half0_bounce == pytest.approx(118.5)
    assert tdma_ch.latency_us < half0 + half1

    assert (
        laws.pdma_hbm_shuffle(iv.lo, one_mib, concurrent_hbm_traffic=True, include_bounce=False)
        <= half0
        <= laws.pdma_hbm_shuffle(iv.hi, one_mib, concurrent_hbm_traffic=True, include_bounce=False)
    )
    with pytest.raises(ValueError, match="tile_bytes"):
        laws.prefer_tdma_chip_shuffle(m, two_mib, tile_bytes=0)


def test_microbatch_branch_barrier_and_tiled_tdma_pipeline() -> None:
    """Fixed-schedule branch exit drains PDMA, penalizes 2-mb reload/guards, and checks code."""
    m = Machine(chips=2)
    iv = m.interval_pair()
    dag_mb2 = step_laws.microbatch_branch_barrier_cost(
        m,
        111.2,
        order_mode="dag",
        runtime_branch_guarded=True,
        microbatch_factor=2,
        overlap_work_us=111.2,
        layers=40,
        base_us=40_294.0,
    )
    src_mb2 = step_laws.microbatch_branch_barrier_cost(
        m,
        111.2,
        order_mode="source",
        runtime_branch_guarded=True,
        microbatch_factor=2,
        extra_weight_reload_us=36.0,
        bounce_ops=1,
        branch_guard_pairs=1,
        layers=40,
        base_us=40_294.0,
        code_bytes=2_564_096,
    )
    one_stream = step_laws.microbatch_branch_barrier_cost(
        m,
        79.65,
        order_mode="source",
        runtime_branch_guarded=False,
        microbatch_factor=1,
        layers=40,
        base_us=40_294.0,
        code_bytes=2_264_888,
    )
    assert dag_mb2.overlap_across_branch_exit_us > 0.0
    assert src_mb2.overlap_across_branch_exit_us == 0.0
    assert src_mb2.code_budget_exceeded and not one_stream.code_budget_exceeded
    assert one_stream.total_us < src_mb2.total_us
    assert src_mb2.total_us == pytest.approx(47_800.0)

    lo = step_laws.microbatch_branch_barrier_cost(
        iv.lo, 111.2, order_mode="source", runtime_branch_guarded=True
    )
    nom = step_laws.microbatch_branch_barrier_cost(
        m, 111.2, order_mode="source", runtime_branch_guarded=True
    )
    hi = step_laws.microbatch_branch_barrier_cost(
        iv.hi, 111.2, order_mode="source", runtime_branch_guarded=True
    )
    assert nom.total_us == pytest.approx(118.4)
    assert lo.total_us <= nom.total_us <= hi.total_us

    pipe = step_laws.tiled_tdma_pipeline_us(m, 58.9, 2, 14.8, hoist_shuffles=True)
    assert pipe.prefer_hoisted
    assert pipe.hoisted_us == pytest.approx(58.9)
    assert pipe.interleaved_us == pytest.approx(88.5)


def test_runtime_branch_guarded_microbatch_program_enforces_sync_drain() -> None:
    """Guarded 2-microbatch program appends Sync branch-exit drain and raises certified makespan."""
    ts = {
        0: TensorSpec(0, "in0", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "H": 1024}), 131_072),
        1: TensorSpec(1, "c", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 1024}), 131_072),
        2: TensorSpec(
            2, "ar", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 1024}), 131_072, comm_chips=2
        ),
        3: TensorSpec(3, "o", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 1024}), 131_072),
        4: TensorSpec(4, "out", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "H": 1024}), 131_072),
    }
    body = (
        Op(
            "ar",
            "pcie",
            OpRole.PCIE,
            (1,),
            (2,),
            True,
            attrs=FrozenMapping({"collective": "allreduce"}),
        ),
        Op("add", "add", OpRole.ADD, (1, 2), (3,)),
    )
    prog = Program(
        "mb_guard",
        (0,),
        (4,),
        (Fold("l", "L", 2, (0,), (1,), (3,), (4,), body),),
        FrozenMapping(ts),
        chips_hint=2,
    )
    spec = SearchSpec(chips=2, order_mode="fixed")
    unguarded = microbatch_program(prog, 2, runtime_branch_guarded=False)
    guarded = microbatch_program(prog, 2, runtime_branch_guarded=True)
    sol_u = solve(unguarded, spec)
    sol_g = solve(guarded, spec)
    iv_g = prove_interval_bounds(guarded, sol_g, spec)
    assert sol_u.verdict.verified and sol_g.verdict.verified and iv_g.verified
    assert sol_g.lower_bound_us > sol_u.lower_bound_us
    assert sol_g.upper_bound_us > sol_u.upper_bound_us


def test_sub_dm_bandwidth_guard_register_sub_vs_loadscore_sub_red_to_green() -> None:
    """RegisterSub under active DMAs hits the DM-bandwidth guard while LoadScoreSub hides 100%."""
    m = Machine(chips=1)
    iv = m.interval_pair()
    red = ratchet.Pair(
        "sub_bw_red",
        ratchet.Arm("register_main_loadscore_sub", 35.85, 35.85),
        ratchet.Arm("register_sub_loadscore_sub", 37.48, 35.15),
        noise=0.2,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    opt = vpu_laws.SubDmBandwidthGuard(
        compute_a_us=16.94,
        compute_b_us=18.21,
        register_on_sub=False,
        score_on_sub=True,
        concurrent_dma_active=True,
        carried_trf_hole_reuse=True,
    ).evaluate(m)
    reg_sub = vpu_laws.SubDmBandwidthGuard(
        compute_a_us=16.94,
        compute_b_us=18.21,
        register_on_sub=True,
        score_on_sub=True,
        concurrent_dma_active=True,
        carried_trf_hole_reuse=True,
    ).evaluate(m)
    pinned = vpu_laws.SubDmBandwidthGuard(
        compute_a_us=16.94,
        compute_b_us=18.21,
        register_on_sub=False,
        score_on_sub=True,
        concurrent_dma_active=True,
        carried_trf_hole_reuse=False,
    ).evaluate(m)
    main_base = vpu_laws.SubDmBandwidthGuard(
        compute_a_us=16.94,
        compute_b_us=18.21,
        register_on_sub=False,
        score_on_sub=False,
        concurrent_dma_active=True,
        carried_trf_hole_reuse=True,
    ).evaluate(m)

    assert not opt.bandwidth_guarded
    assert opt.register_exposed_us == pytest.approx(0.70)
    assert opt.score_exposed_us == pytest.approx(0.0)
    assert opt.trip_us == pytest.approx(35.85)
    assert opt.tu_utilization == pytest.approx(35.15 / 35.85)
    assert reg_sub.bandwidth_guarded and reg_sub.register_exposed_us == pytest.approx(2.33)
    assert reg_sub.trip_us == pytest.approx(37.48)
    assert pinned.score_exposed_us == pytest.approx(2.20)
    assert opt.trip_us < main_base.trip_us < reg_sub.trip_us < pinned.trip_us

    green = ratchet.Pair(
        "sub_bw_green",
        ratchet.Arm("register_main_loadscore_sub", 35.85, opt.trip_us),
        ratchet.Arm("register_sub_loadscore_sub", 37.48, reg_sub.trip_us),
        noise=0.2,
    )
    assert green.status() == ratchet.RankStatus.OK

    law = vpu_laws.SubDmBandwidthGuard(compute_a_us=16.94, compute_b_us=18.21, register_on_sub=True)
    assert law.cost(iv.lo) <= law.cost(m) <= law.cost(iv.hi)


def test_rolled_chunk_prefix_tdma_loop_regression_red_to_green() -> None:
    """Rolled commit_prefix + 48 split TDMA loops regress +6.64 ms vs static Chunk256."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    red = ratchet.Pair(
        "rolled_prefix_red",
        ratchet.Arm("static_chunk256", 97_800.0, 97_800.0),
        ratchet.Arm("rolled_commit_prefix_48tdma", 104_440.0, 87_800.0),
        noise=200.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    static_pf = step_laws.rolled_chunk_prefix_cost(
        m,
        1024,
        compute_tiles=4,
        tdma_iters=12,
        static_tdma_iters=12,
        rolled_prefix_ops=0,
        dm_store_barrier=False,
        layers=48,
        base_us=97_800.0,
    )
    rolled_pf = step_laws.rolled_chunk_prefix_cost(
        m,
        1024,
        compute_tiles=4,
        tdma_iters=48,
        static_tdma_iters=12,
        rolled_prefix_ops=5,
        dm_store_barrier=True,
        layers=48,
        base_us=97_800.0,
    )
    assert static_pf.overhead_us == 0.0 and static_pf.recommended_chunk_rows == 256
    assert rolled_pf.extra_tdma_drains == 36 and rolled_pf.prefer_static_chunk
    assert 6_400.0 <= rolled_pf.overhead_us <= 6_800.0
    green = ratchet.Pair(
        "rolled_prefix_green",
        ratchet.Arm("static_chunk256", 97_800.0, static_pf.total_us),
        ratchet.Arm("rolled_commit_prefix_48tdma", 104_440.0, rolled_pf.total_us),
        noise=200.0,
    )
    assert green.status() == ratchet.RankStatus.OK

    rolled_b64 = step_laws.rolled_chunk_prefix_cost(
        m,
        64,
        compute_tiles=1,
        tdma_iters=3,
        static_tdma_iters=3,
        rolled_prefix_ops=5,
        dm_store_barrier=True,
        layers=48,
        base_us=16_630.0,
    )
    assert rolled_b64.recommended_chunk_rows == 64
    assert 550.0 <= rolled_b64.overhead_us <= 660.0

    lo = step_laws.rolled_chunk_prefix_cost(
        iv.lo,
        1024,
        compute_tiles=4,
        tdma_iters=48,
        static_tdma_iters=12,
        rolled_prefix_ops=5,
        dm_store_barrier=True,
        layers=48,
    )
    hi = step_laws.rolled_chunk_prefix_cost(
        iv.hi,
        1024,
        compute_tiles=4,
        tdma_iters=48,
        static_tdma_iters=12,
        rolled_prefix_ops=5,
        dm_store_barrier=True,
        layers=48,
    )
    assert lo.overhead_us <= rolled_pf.overhead_us <= hi.overhead_us


def test_standalone_dm_f32_to_bf16_cast_and_same_socket_sp_collectives() -> None:
    """Standalone DM f32->bf16 cast adds 14..17 us/site while same-socket RS_bf16 halves PCIe."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    fused = laws.dm_cast_pass_us(m, 64, 2560, fused_epilogue=True, sites=36, base_us=45_580.0)
    standalone_b1 = laws.dm_cast_pass_us(m, 1, 2560, fused_epilogue=False, sites=36)
    standalone_b64 = laws.dm_cast_pass_us(
        m, 64, 2560, fused_epilogue=False, sites=36, base_us=45_580.0
    )
    assert not fused.prefer_fused and fused.per_site_us == 0.0
    assert standalone_b1.prefer_fused and 13.0 <= standalone_b1.per_site_us <= 15.0
    assert 480.0 <= standalone_b1.total_us <= 520.0
    assert 15.5 <= standalone_b64.per_site_us <= 17.5
    assert 570.0 <= (standalone_b64.total_us - 45_580.0) <= 630.0
    assert (
        laws.dm_cast_pass_us(iv.lo, 64, 2560, fused_epilogue=False, sites=36).total_us
        <= standalone_b64.total_us - 45_580.0
        <= laws.dm_cast_pass_us(iv.hi, 64, 2560, fused_epilogue=False, sites=36).total_us
    )

    rs_bf16 = laws.sp_collective_us(
        m, 1024, 2560, 4, partial_dtype="bf16", slab_min_rows=8, same_socket=True
    )
    rs_f32 = laws.sp_collective_us(
        m, 1024, 2560, 4, partial_dtype="f32", slab_min_rows=8, same_socket=True
    )
    rs_q2_b1 = laws.sp_collective_us(
        m, 1, 2560, 4, partial_dtype="bf16", slab_min_rows=8, same_socket=True
    )
    rs_q8_b1 = laws.sp_collective_us(
        m, 1, 2560, 4, partial_dtype="f32", slab_min_rows=32, same_socket=True
    )
    assert 93.0 <= rs_bf16 <= 103.0 and 180.0 <= rs_f32 <= 196.0
    assert 1.85 <= (rs_f32 / rs_bf16) <= 2.05
    assert 2.2 <= rs_q2_b1 <= 3.4 and rs_q2_b1 < rs_q8_b1
    assert (
        laws.sp_collective_us(
            iv.lo, 1024, 2560, 4, partial_dtype="bf16", slab_min_rows=8, same_socket=True
        )
        <= rs_bf16
        <= laws.sp_collective_us(
            iv.hi, 1024, 2560, 4, partial_dtype="bf16", slab_min_rows=8, same_socket=True
        )
    )
