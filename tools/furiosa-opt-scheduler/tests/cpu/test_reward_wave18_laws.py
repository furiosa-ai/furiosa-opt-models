"""TDD RED->GREEN tests for per-PE fanout, sweep cliffs, branch/seam overlap, and switch laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import window_sweep_laws as wsl
from tests.calibration import branch_seam_laws as bsl


def test_tdma_fanout_per_pe_occupancy_and_slab_outer_flip_red_to_green() -> None:
    """Per-PE binary GiB/s fanout law, hidden mod DMA, and slab-outer pass-doubling flip."""
    m = Machine(chips=1)
    iv = m.interval_pair()

    # RED: halving blocks by doubling passes under slab-outer staging flips ranking.
    red_slab = ratchet.Pair(
        "naive_pass8_beats_pass4_slab_outer_flip",
        ratchet.Arm("passes4_slab_outer", 25_312.1, 26_477.5),
        ratchet.Arm("passes8_slab_outer", 26_477.5, 25_312.1),
        noise=50.0,
    )
    assert red_slab.status() == ratchet.RankStatus.FLIPPED

    # GREEN: active_pes = min(8, ceil(src_slices / 32)) with consistent binary GiB/s.
    f_1024 = wsl.tdma_replicated_fanout_us(m, 1024, 16, 16.0)
    f_3840 = wsl.tdma_replicated_fanout_us(m, 3840, 16, 60.0)
    f_4096 = wsl.tdma_replicated_fanout_us(m, 4096, 16, 16.0)
    f_15360_32 = wsl.tdma_replicated_fanout_us(m, 15360, 64, 60.0)
    f_15360_16 = wsl.tdma_replicated_fanout_us(m, 15360, 64, 30.0)
    assert f_1024.active_pes == 2 and f_3840.active_pes == 8 and f_4096.active_pes == 8
    assert f_1024.ring_eligible and f_3840.ring_eligible and f_4096.ring_eligible
    assert not f_15360_32.ring_eligible
    assert f_1024.bw_gibs == pytest.approx(14.17, abs=0.2)
    assert f_3840.bw_gibs == pytest.approx(24.0, abs=0.1)
    assert f_4096.fanout_us < f_1024.fanout_us
    assert f_15360_16.fanout_us < f_15360_32.fanout_us

    # Adaptive conditioning reads are DMA-hidden; only 4x ALU + sync (+31.5 us) exposes.
    mod4 = wsl.tdma_replicated_fanout_us(
        m, 1024, 16, 0.0, routing="ring", conditioning_sites=4, base_block_us=886.28
    )
    assert mod4.fanout_us == 0.0 and mod4.conditioning_us == pytest.approx(31.5, abs=0.1)
    assert mod4.total_us == pytest.approx(917.78, abs=0.2)

    # Slab-outer Replicated: passes=4 beats passes=8; hoisting staging outside passes wins cleanly.
    p4 = wsl.tdma_replicated_fanout_us(
        m,
        5120,
        32,
        0.0,
        passes=4,
        bands=4,
        slab_outer=True,
        xpe_stage_us=72.84,
        base_block_us=24146.66,
    )
    p8 = wsl.tdma_replicated_fanout_us(
        m,
        5120,
        32,
        0.0,
        passes=8,
        bands=4,
        slab_outer=True,
        xpe_stage_us=72.84,
        base_block_us=24146.66,
    )
    hoisted = wsl.tdma_replicated_fanout_us(
        m,
        5120,
        32,
        0.0,
        passes=8,
        bands=4,
        slab_outer=False,
        xpe_stage_us=420.8,
        base_block_us=8500.0,
    )
    unhoisted = wsl.tdma_replicated_fanout_us(
        m,
        5120,
        32,
        0.0,
        passes=8,
        bands=4,
        slab_outer=True,
        xpe_stage_us=420.8,
        base_block_us=8500.0,
    )
    assert p4.total_us < p8.total_us and hoisted.total_us < unhoisted.total_us
    assert (
        ratchet.Pair(
            "slab_outer_pass4_beats_pass8",
            ratchet.Arm("passes4", 25_312.1, p4.total_us),
            ratchet.Arm("passes8", 26_477.5, p8.total_us),
            noise=50.0,
        ).status()
        == ratchet.RankStatus.OK
    )
    assert (
        wsl.tdma_replicated_fanout_us(iv.lo, 3840, 16, 60.0).fanout_us
        < f_3840.fanout_us
        < wsl.tdma_replicated_fanout_us(iv.hi, 3840, 16, 60.0).fanout_us
    )


def test_windowed_prefix_amplification_narrow_sweep_and_vrf_hygiene() -> None:
    """Per-row 256x prefix gather cliff, B1 0%-overlap rolled loop, and VRF live-range hygiene."""
    m = Machine(chips=1)
    per_row = wsl.windowed_prefix_and_narrow_sweep_us(
        m, "shared_prefix_per_row", 8, chunk_rows=256, base_layer_us=3_976.56
    )
    fused = wsl.windowed_prefix_and_narrow_sweep_us(
        m, "shared_prefix_fused", 8, chunk_rows=256, base_layer_us=3_976.56
    )
    narrow = wsl.windowed_prefix_and_narrow_sweep_us(
        m, "narrow_rolled_pass8", 62, chunk_rows=1, base_layer_us=916.32
    )
    leaf = wsl.windowed_prefix_and_narrow_sweep_us(
        m, "narrow_overlapped_leaf", 62, chunk_rows=1, base_layer_us=916.32
    )
    static_env = wsl.windowed_prefix_and_narrow_sweep_us(
        m, "static_envelope_256", 62, chunk_rows=256, base_layer_us=916.32
    )
    unsafe_vrf = wsl.windowed_prefix_and_narrow_sweep_us(
        m, "narrow_rolled_pass8", 1, vrf_small_consts_live=3, vrf_large_reductions=2
    )
    safe_vrf = wsl.windowed_prefix_and_narrow_sweep_us(
        m, "narrow_rolled_pass8", 1, vrf_small_consts_live=1, vrf_large_reductions=2
    )
    assert per_row.per_window_dma_us == pytest.approx(612.26, abs=0.1)
    assert per_row.per_window_main_us == pytest.approx(281.74, abs=0.1)
    assert per_row.per_window_wall_us == pytest.approx(924.18, abs=0.2)
    assert per_row.total_us == pytest.approx(11_370.0, abs=1.0)
    assert fused.total_us < per_row.total_us
    assert narrow.per_window_wall_us == pytest.approx(30.74, abs=0.05)
    assert narrow.total_us == pytest.approx(2_822.2, abs=0.5)
    assert leaf.total_us < narrow.total_us < static_env.total_us
    assert not unsafe_vrf.vrf_live_range_safe and safe_vrf.vrf_live_range_safe


def test_branch_exclusive_and_2half_linear_scatter_flips_red_to_green() -> None:
    """Active-arm branch selection, 2-half RS||Main overlap, pre-send slab, and 63-seam credit."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: summing mutually exclusive arms & ignoring 2-half RS||Main overlap flip both rankings.
    sum_arm = bsl.branch_exclusive_and_shared_kv_us(
        m, 124.0, 266.0, policy="sum_all_arms", rows=256, base_layer_us=681.63
    )
    per_row = bsl.branch_exclusive_and_shared_kv_us(
        m, 266.0, 0.0, policy="taken_only", rows=256, base_layer_us=681.63
    )
    assert (
        ratchet.Pair(
            "naive_arm_sum_flip",
            ratchet.Arm("shared_kv_2phase", 805.63, sum_arm.total_us),
            ratchet.Arm("per_row_gather", 954.95, per_row.total_us),
            noise=3.0,
        ).status()
        == ratchet.RankStatus.FLIPPED
    )

    # GREEN: taken_only selects active shared-KV arm; 2-half overlap strictly beats serial RS.
    taken = bsl.branch_exclusive_and_shared_kv_us(
        m, 124.0, 266.0, policy="taken_only", rows=256, base_layer_us=681.63
    )
    bounce = bsl.branch_exclusive_and_shared_kv_us(
        m, 124.0, 266.0, policy="taken_only", rows=256, owned_to_dm=False, base_layer_us=681.63
    )
    assert taken.total_us == pytest.approx(805.63, abs=0.1) and taken.total_us < per_row.total_us
    assert bounce.shared_input_aliased and bounce.owned_todm_penalty_us == pytest.approx(430.0)
    assert not taken.shared_input_aliased

    ov256 = bsl.linear_scatter_overlap_seam_us(
        m, 24.2, 24.2, 16.5, 16.5, split_2half=True, base_step_us=642.48
    )
    ser256 = bsl.linear_scatter_overlap_seam_us(
        m, 24.2, 24.2, 16.5, 16.5, split_2half=False, base_step_us=642.48
    )
    late_slab = bsl.linear_scatter_overlap_seam_us(
        m,
        24.2,
        24.2,
        16.5,
        16.5,
        split_2half=True,
        preloaded_half1_slabs=False,
        base_step_us=642.48,
    )
    seam256 = bsl.linear_scatter_overlap_seam_us(
        m,
        0.0,
        0.0,
        0.0,
        0.0,
        rendezvous_us=0.0,
        layers=64,
        rows=256,
        fused_interlayer_seam=True,
        base_step_us=46_916.32,
    )
    seam1024 = bsl.linear_scatter_overlap_seam_us(
        m,
        0.0,
        0.0,
        0.0,
        0.0,
        rendezvous_us=0.0,
        layers=64,
        rows=1024,
        fused_interlayer_seam=True,
        base_step_us=128_329.60,
    )
    assert ov256.total_us < late_slab.total_us < ser256.total_us
    assert late_slab.post_send_slab_penalty_us == pytest.approx(5.4, abs=0.05)
    assert seam256.interlayer_seam_saved_us == pytest.approx(699.74, abs=0.5)
    assert seam1024.interlayer_seam_saved_us == pytest.approx(743.84, abs=0.5)
    assert (
        bsl.linear_scatter_overlap_seam_us(iv.lo, 96.7, 96.7, 74.0, 74.0).exposed_collective_us
        < bsl.linear_scatter_overlap_seam_us(m, 96.7, 96.7, 74.0, 74.0).exposed_collective_us
        < bsl.linear_scatter_overlap_seam_us(iv.hi, 96.7, 96.7, 74.0, 74.0).exposed_collective_us
    )


def test_control_drain_contention_scatter_and_coloring64_red_to_green() -> None:
    """Main-before-DMA-if, CF-entry drains, PDMA contention, shadowed bcast, 128-B scatter."""
    m = Machine(chips=4)
    # Main before DMA-bound if (+264.6 us over 21L).
    after_if = bsl.control_drain_contention_scatter_us(
        m,
        main_before_dma_if=False,
        main_op_us=12.6,
        if_dma_us=33.0,
        layers=21,
        base_step_us=80_365.0,
    )
    before_if = bsl.control_drain_contention_scatter_us(
        m,
        main_before_dma_if=True,
        main_op_us=12.6,
        if_dma_us=33.0,
        layers=21,
        base_step_us=80_365.0,
    )
    assert before_if.main_before_if_stall_us == pytest.approx(264.6, abs=0.5)
    assert after_if.total_us < before_if.total_us

    # CF-entry drain (+420 us on if-entry, +417 us on for-entry), PDMA contention (98.5 -> 135 us).
    no_drain = bsl.control_drain_contention_scatter_us(
        m, inflight_before_cf_entry=False, inflight_drain_us=20.0, layers=21, base_step_us=97_598.0
    )
    if_drain = bsl.control_drain_contention_scatter_us(
        m, inflight_before_cf_entry=True, inflight_drain_us=20.0, layers=21, base_step_us=97_598.0
    )
    assert no_drain.total_us < if_drain.total_us

    pdma_ok = bsl.control_drain_contention_scatter_us(
        m, pdma_uncontested_us=98.5, pdma_overlaps_tdma=False
    )
    pdma_hit = bsl.control_drain_contention_scatter_us(
        m, pdma_uncontested_us=98.5, pdma_overlaps_tdma=True
    )
    assert pdma_ok.pdma_us == pytest.approx(98.5, abs=0.1)
    assert pdma_hit.pdma_us == pytest.approx(135.0, abs=0.2)

    # Sub vs Main broadcast shadowed by 18.70 us concurrent DMA -> only 24.78 us net across 21L.
    sub_b = bsl.control_drain_contention_scatter_us(
        m, bcast_op_us=19.88, concurrent_dma_us=18.70, layers=21
    )
    main_b = bsl.control_drain_contention_scatter_us(
        m, bcast_op_us=8.48, concurrent_dma_us=18.70, layers=21
    )
    assert sub_b.bcast_exposed_us == pytest.approx(24.78, abs=0.1)
    assert main_b.bcast_exposed_us == 0.0

    # 128-B coalesced scatter (0.99 vs 4.10 us = 4.14x) + 64-coloring safety flags.
    s128 = bsl.control_drain_contention_scatter_us(
        m, scatter_entries=128, scatter_coalesced_128b=True
    )
    s64 = bsl.control_drain_contention_scatter_us(
        m, scatter_entries=256, scatter_coalesced_128b=False
    )
    bad64 = bsl.control_drain_contention_scatter_us(m, hoisted_load_before_tile_loop=True)
    assert s64.scatter_us / s128.scatter_us == pytest.approx(4.14, abs=0.02)
    assert s128.coloring_64_safe and not bad64.coloring_64_safe


def test_shard_c0_envelope_and_switch_ring_narrow_gather_red_to_green() -> None:
    """Per-shard 128 KiB gate, overlapped-tail shadow, 640 KB floor, and ring/transpose/32B."""
    m4 = Machine(chips=4)
    # L12-refined: F=40960 (80 KiB/shard) prefers fused; F=81920 (160 KiB/shard) prefers unfused.
    ok_sh = wsl.shard_reduce_and_c0_envelope_us(
        m4, passes=1, shard_elems=40_960, fused_shard_reduce=True, calls=2
    )
    over_sh = wsl.shard_reduce_and_c0_envelope_us(
        m4, passes=1, shard_elems=81_920, fused_shard_reduce=True, calls=2, base_step_us=840.08
    )
    gated_sh = wsl.shard_reduce_and_c0_envelope_us(
        m4, passes=1, shard_elems=81_920, fused_shard_reduce=False, calls=2, base_step_us=840.08
    )
    assert ok_sh.prefer_fused_shard and ok_sh.shard_delta_us < -11.0
    assert not over_sh.prefer_fused_shard and gated_sh.total_us < over_sh.total_us

    # L14 shadow & flit rounding + L15 640 KB HBM round-trip floor + L16 adaptive C0 fallback.
    sh_c0 = wsl.shard_reduce_and_c0_envelope_us(
        m4,
        c0_rows=8,
        chunked_k=80,
        epilogue_old_us=7.65,
        epilogue_new_us=0.78,
        shadow_us=6.7,
        epilogue_iters=16,
        eliminated_hbm_bytes=640_000,
        adaptive_c0=False,
        layers=48,
        live_rows=1,
        base_step_us=21_118.19,
    )
    assert sh_c0.effective_c0 == 32
    assert sh_c0.epilogue_saved_us == pytest.approx(15.2, abs=0.5)
    assert sh_c0.hbm_roundtrip_floor_us == pytest.approx(1.055, abs=0.02)
    assert sh_c0.fallback_penalty_us == pytest.approx(3_039.46, abs=5.0)

    # Switch ring=256, InterTranspose slice0 stride, 8->256 floor, 32-B gather, narrow BF16.
    m2 = Machine(chips=2)
    cb64 = bsl.switch_ring_narrow_gather_us(m2, "custom_broadcast_ring", flits=64, ring_size=256)
    cb128 = bsl.switch_ring_narrow_gather_us(m2, "custom_broadcast_ring", flits=128, ring_size=256)
    dm_bf16 = bsl.switch_ring_narrow_gather_us(
        m2, "dm_broadcast_8to256", bytes_per_slice=2048, calls=1
    )
    dm_split = bsl.switch_ring_narrow_gather_us(
        m2, "dm_broadcast_8to256", bytes_per_slice=1280, calls=2
    )
    it1 = bsl.switch_ring_narrow_gather_us(
        m2, "inter_transpose_stride", flits=512, slice1=2, slice0=1
    )
    it16 = bsl.switch_ring_narrow_gather_us(
        m2, "inter_transpose_stride", flits=512, slice1=2, slice0=16
    )
    g32 = bsl.switch_ring_narrow_gather_us(m2, "narrow_32b_gather", entries=2048, burst_bytes=32)
    sw_p = bsl.switch_ring_narrow_gather_us(m2, "dm_cluster_swap", transpose_in_slice=False)
    sw_t = bsl.switch_ring_narrow_gather_us(m2, "dm_cluster_swap", transpose_in_slice=True)
    n_bf16 = bsl.switch_ring_narrow_gather_us(
        m2, "narrow_bf16_vs_fp8_linear", use_dynamic_fp8=False, base_us=167.1
    )
    n_fp8 = bsl.switch_ring_narrow_gather_us(
        m2, "narrow_bf16_vs_fp8_linear", use_dynamic_fp8=True, base_us=167.1
    )
    assert cb64.op_us == pytest.approx(17.31, abs=0.05) and cb128.op_us == pytest.approx(
        33.70, abs=0.05
    )
    assert dm_bf16.op_us < dm_split.op_us < cb64.op_us
    assert it1.op_us == pytest.approx(2.29, abs=0.02) and it16.op_us == pytest.approx(
        16.63, abs=0.05
    )
    assert g32.op_us == pytest.approx(69.18, abs=0.1)
    assert sw_p.op_us < sw_t.op_us and n_bf16.total_us < n_fp8.total_us

    # Validation guards reject invalid arguments.
    with pytest.raises(ValueError):
        wsl.tdma_replicated_fanout_us(m2, 0, 16, 16.0)
    with pytest.raises(ValueError):
        bsl.switch_ring_narrow_gather_us(m2, "custom_broadcast_ring", flits=0)
