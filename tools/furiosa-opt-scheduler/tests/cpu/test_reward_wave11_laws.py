"""TDD RED->GREEN tests for Wave-11 HBM3 cap, W8A8 PacketK, burst, K-grouped, and widening laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import hbm_laws as hl, switch_laws as sw


def test_per_cluster_hbm_cap_and_w8a8_packet_k8_red_to_green() -> None:
    """Single-cluster HBM3 caps at 652 GB/s (1.84x miss vs chip agg); W8A8 PacketK=8 hits 1.91x."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: pricing single-cluster 15.73 MB read at chip-aggregate (~1,200 GB/s) misses by 1.84x.
    k1 = hl.per_cluster_hbm_read_us(m, 15_728_640, active_clusters=1)
    k2_full = hl.per_cluster_hbm_read_us(m, 31_457_280, active_clusters=2)
    k2_sharded = hl.per_cluster_hbm_read_us(m, 15_728_640, active_clusters=2)

    assert k1.requires_dual_cluster_shard and not k2_full.requires_dual_cluster_shard
    assert k1.effective_gbps == pytest.approx(652.4, abs=0.5)
    assert k1.latency_us == pytest.approx(24.11, abs=0.05)
    assert k1.chip_aggregate_us == pytest.approx(13.11, abs=0.05)
    assert 1.82 <= k1.miss_ratio <= 1.86
    assert k2_full.effective_gbps == pytest.approx(1190.0, abs=0.5)
    assert k2_full.latency_us == pytest.approx(26.44, abs=0.05)
    assert k2_sharded.latency_us < k1.latency_us
    assert (
        hl.per_cluster_hbm_read_us(iv.lo, 15_728_640, 1).latency_us
        < k1.latency_us
        < hl.per_cluster_hbm_read_us(iv.hi, 15_728_640, 1).latency_us
    )

    # GREEN: native W8A8 (PacketK=8) cuts Main 1.91x, eliminates 17.6 us LUT, hides 20.5 us quant.
    w8a8 = hl.w8a8_packet_k_main_us(
        m, 128, 2560, 6144, packet_k=8, weight_dma_us=26.1, quant_us=20.5
    )
    w8a16 = hl.w8a8_packet_k_main_us(
        m, 128, 2560, 6144, packet_k=4, weight_dma_us=26.1, quant_us=20.5
    )

    assert w8a8.native_w8a8 and w8a8.quant_hidden
    assert w8a8.main_us == pytest.approx(8.44, abs=0.03)
    assert w8a16.main_us == pytest.approx(16.12, abs=0.03)
    assert 1.89 <= w8a8.speedup <= 1.93
    assert w8a8.exposed_lut_us == 0.0 and w8a16.exposed_lut_us == pytest.approx(17.6, abs=0.05)
    assert w8a8.exposed_quant_us == 0.0
    assert (
        hl.w8a8_packet_k_main_us(iv.lo, 128, 2560, 6144, packet_k=8).main_us
        < w8a8.main_us
        < hl.w8a8_packet_k_main_us(iv.hi, 128, 2560, 6144, packet_k=8).main_us
    )
    assert (
        ratchet.Pair(
            "w8a8_packet_k8_beats_w8a16",
            ratchet.Arm("w8a8_k8", 8.44, w8a8.main_us),
            ratchet.Arm("w8a16", 16.12, w8a16.main_us),
            noise=0.3,
        ).status()
        == ratchet.RankStatus.OK
    )


def test_min_contiguous_burst_k_grouped_dma_and_hybrid_batch_curve() -> None:
    """Sub-1024B bursts hit 5.54-6.97 us cliff; K-grouped cuts InDm 1.45-2.40x across batches."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    cliff_256 = hl.min_contiguous_burst_us(m, 163_840, 256, parts=20)
    cliff_160 = hl.min_contiguous_burst_us(m, 40_960, 160, parts=32)
    clean_1280 = hl.min_contiguous_burst_us(m, 163_840, 1280, parts=4)
    assert cliff_256.below_min_burst and not cliff_256.healthy
    assert cliff_160.below_min_burst and not cliff_160.healthy
    assert not clean_1280.below_min_burst and clean_1280.healthy
    assert cliff_256.dma_us == pytest.approx(6.97, abs=0.05)
    assert cliff_160.dma_us == pytest.approx(5.54, abs=0.05)
    assert clean_1280.dma_us < 1.0

    mix_p1 = hl.min_contiguous_burst_us(
        m,
        163_840,
        5120,
        parts=1,
        single_wave_main_us=13.01,
        single_wave_dma_us=14.15,
        fixed_overhead_us=3.92,
    )
    mix_p4 = hl.min_contiguous_burst_us(
        m,
        163_840,
        1280,
        parts=4,
        single_wave_main_us=13.01,
        single_wave_dma_us=14.15,
        fixed_overhead_us=3.63,
    )
    mix_p20 = hl.min_contiguous_burst_us(
        m,
        163_840,
        256,
        parts=20,
        single_wave_main_us=13.01,
        single_wave_dma_us=14.15,
        fixed_overhead_us=3.63,
    )
    assert mix_p1.total_us == pytest.approx(31.08, abs=0.05)
    assert mix_p4.total_us == pytest.approx(12.57, abs=0.05)
    assert mix_p4.total_us < mix_p20.total_us < mix_p1.total_us
    assert 2.45 <= mix_p1.total_us / mix_p4.total_us <= 2.50

    kg_down = hl.k_grouped_activation_dma_us(m, 8, 128, 80, k_grouped=True)
    kg_oproj = hl.k_grouped_activation_dma_us(m, 32, 128, 192, k_grouped=True)
    assert kg_down.k_grouped_us == pytest.approx(7.61, abs=0.05)
    assert kg_down.row_major_us == pytest.approx(18.40, abs=0.20)
    assert 2.20 <= kg_down.speedup <= 2.50
    assert kg_oproj.k_grouped_us == pytest.approx(10.76, abs=0.05)
    assert kg_oproj.row_major_us == pytest.approx(15.47, abs=0.25)
    assert 1.40 <= kg_oproj.speedup <= 1.50
    assert (
        hl.k_grouped_activation_dma_us(iv.lo, 8, 128, 80, k_grouped=True).latency_us
        < kg_down.latency_us
        < hl.k_grouped_activation_dma_us(iv.hi, 8, 128, 80, k_grouped=True).latency_us
    )

    opt_b1 = hl.hybrid_batch_layer_us(m, 1)
    opt_b8 = hl.hybrid_batch_layer_us(m, 8)
    opt_b64 = hl.hybrid_batch_layer_us(m, 64)
    opt_b128 = hl.hybrid_batch_layer_us(m, 128)
    mid_b128 = hl.hybrid_batch_layer_us(m, 128, k_grouped=False, burst_parts=32)
    old_b128 = hl.hybrid_batch_layer_us(
        m, 128, w8a8=False, k_grouped=False, burst_parts=1, prefix_sliced=False
    )
    old_b64 = hl.hybrid_batch_layer_us(
        m, 64, w8a8=False, k_grouped=False, burst_parts=1, prefix_sliced=False
    )
    old_b1 = hl.hybrid_batch_layer_us(
        m, 1, w8a8=False, k_grouped=False, burst_parts=1, prefix_sliced=False
    )

    assert opt_b1.total_us == pytest.approx(613.26, abs=0.10)
    assert opt_b8.total_us == pytest.approx(606.27, abs=0.10)
    assert opt_b64.total_us == pytest.approx(774.84, abs=5.0)
    assert opt_b128.total_us == pytest.approx(967.50, abs=0.10)
    assert mid_b128.total_us == pytest.approx(993.21, abs=0.10)
    assert old_b128.total_us == pytest.approx(1039.05, abs=0.10)
    assert opt_b128.total_us < mid_b128.total_us < old_b128.total_us
    assert opt_b64.total_us < old_b64.total_us
    assert opt_b1.total_us < old_b1.total_us


def test_null_gather_storm_band_pool_and_set_widening_refutation_red_to_green() -> None:
    """Null-record 3.71x bank storm, gather CP-hold, if-drains, and band pool refute widening."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: naive set-widening prediction ignoring branch drains/CP-hold/bank storm flips ranking.
    red_flip = ratchet.Pair(
        "naive_set_widening_flip",
        ratchet.Arm("two_set_ctrl", 144_031.0, 144_031.0),
        ratchet.Arm("three_set_widened", 145_546.0, 142_200.0),
        noise=50.0,
    )
    assert red_flip.status() == ratchet.RankStatus.FLIPPED

    # GREEN: Null-record HBM bank-conflict storm prices 3.71x over 16.8 us/L (+1,372 us / 22L).
    storm = hl.null_record_gather_storm_us(
        m, modeled_delta_us=16.8, null_record_frac=1.0, unique_null_pages=2, layers=22
    )
    clean_gather = hl.null_record_gather_storm_us(
        m, modeled_delta_us=16.8, null_record_frac=0.0, unique_null_pages=2, layers=22
    )
    assert storm.storm_triggered and not clean_gather.storm_triggered
    assert 3.70 <= storm.bank_conflict_mult <= 3.73
    assert storm.per_layer_delta_us == pytest.approx(62.40, abs=0.10)
    assert storm.total_delta_us == pytest.approx(1_372.7, abs=2.0)
    assert (
        hl.null_record_gather_storm_us(
            iv.lo, 16.8, 1.0, unique_null_pages=2, layers=22
        ).total_delta_us
        < storm.total_delta_us
        < hl.null_record_gather_storm_us(
            iv.hi, 16.8, 1.0, unique_null_pages=2, layers=22
        ).total_delta_us
    )

    # Multi-piece band pool capacity: 2 pieces x 128 = 256 > 208 forces >=1 64-row tail tile.
    single_piece = hl.band_pool_capacity_check(
        1024, band_rows=6, pool_entries=208, pieces_at_min_pos=1
    )
    multi_piece = hl.band_pool_capacity_check(
        1024, band_rows=6, pool_entries=208, pieces_at_min_pos=2
    )
    assert single_piece.fits_shared_band and single_piece.forced_tail_tiles == 0
    assert not multi_piece.fits_shared_band and multi_piece.required_entries == 256
    assert multi_piece.forced_tail_tiles == 1 and multi_piece.max_fast_rows == 960
    assert multi_piece.straggler_blocks_step

    # All 4 widened set designs lose to 2-set baseline on silicon; zero-hoist beats hoisted syncs.
    ctrl = sw.pipelined_set_widening_us(m, "baseline", base_step_us=144_031.0)
    hoist = sw.pipelined_set_widening_us(
        m, "baseline", hoist_branch_syncs=True, base_step_us=144_031.0
    )
    inner_if = sw.pipelined_set_widening_us(m, "inner_if_gather", base_step_us=144_138.0)
    stream = sw.pipelined_set_widening_us(m, "streaming_gather", base_step_us=144_135.0)
    unroll_null = sw.pipelined_set_widening_us(
        m, "unrolled_preloop_null", sets_executed=3, base_step_us=144_031.0
    )
    roll_null = sw.pipelined_set_widening_us(
        m, "rolled_preloop_null", sets_executed=3, base_step_us=144_147.0
    )
    fallback_null = sw.pipelined_set_widening_us(
        m, "unrolled_preloop_null", sets_executed=2, base_step_us=145_999.0
    )

    assert not ctrl.refuted and inner_if.refuted and stream.refuted and unroll_null.refuted
    assert ctrl.total_us < hoist.total_us
    assert hoist.delta_total_us == pytest.approx(128.0, abs=2.0)
    assert inner_if.total_us == pytest.approx(145_323.8, abs=2.0)
    assert stream.total_us == pytest.approx(144_960.0, abs=2.0)
    assert unroll_null.total_us == pytest.approx(145_544.5, abs=3.0)
    assert roll_null.total_us == pytest.approx(146_054.3, abs=3.0)
    assert fallback_null.total_us == pytest.approx(147_371.7, abs=3.0)
    assert (
        sw.pipelined_set_widening_us(
            iv.lo, "unrolled_preloop_null", base_step_us=144_031.0
        ).total_us
        < unroll_null.total_us
        < sw.pipelined_set_widening_us(
            iv.hi, "unrolled_preloop_null", base_step_us=144_031.0
        ).total_us
    )

    for pair in (
        ratchet.Pair(
            "ctrl_beats_inner_if_gather",
            ratchet.Arm("ctrl", 144_138.0, 144_138.0),
            ratchet.Arm("inner_if", 145_323.0, inner_if.total_us),
            noise=50.0,
        ),
        ratchet.Pair(
            "ctrl_beats_streaming_gather",
            ratchet.Arm("ctrl", 144_135.0, 144_135.0),
            ratchet.Arm("streaming", 144_960.0, stream.total_us),
            noise=50.0,
        ),
        ratchet.Pair(
            "ctrl_beats_unrolled_null_storm",
            ratchet.Arm("ctrl", 144_031.0, ctrl.total_us),
            ratchet.Arm("unrolled_null", 145_546.0, unroll_null.total_us),
            noise=50.0,
        ),
        ratchet.Pair(
            "zero_hoist_beats_hoisted_branch_syncs",
            ratchet.Arm("zero_hoist", 144_031.0, ctrl.total_us),
            ratchet.Arm("hoisted", 144_147.0, hoist.total_us),
            noise=30.0,
        ),
    ):
        assert pair.status() == ratchet.RankStatus.OK
