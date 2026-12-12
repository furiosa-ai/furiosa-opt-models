"""TDD RED->GREEN tests for Wave-8 silicon DMA, reduce, W8A8 stretch, and recurrence laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import (
    collective_laws as cl,
    redistribute_laws as xd,
    routing_laws as rl,
)
from tests.calibration import dispatch_laws as dl


def test_cross_pe_4x_and_16x_dmtodm_bcast_lose_to_hbm_roundtrip_red_to_green() -> None:
    """Both 4x 8.5-KiB cross-PE and 16x BurstDm->InDm DM broadcasts lose to HBM round-trip."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    red_flip = ratchet.Pair(
        "static_rlir_4x_crosspe_flip",
        ratchet.Arm("burstdm_hbm_roundtrip", 662.75, 636.343),
        ratchet.Arm("slicedm_4x_crosspe_bcast", 668.78, 621.970),
        noise=2.0,
    )
    assert red_flip.status() == ratchet.RankStatus.FLIPPED

    dm4 = xd.dm_cross_pe_redistribute_us(m, 2_228_224, 4, 64, 8704, static_us=19.15)
    rd272 = cl.hbm_strided_row_read_us(m, 128, 256, 272)
    rd192 = cl.hbm_strided_row_read_us(m, 128, 256, 192)
    hbm_rt = 9.64 + rd272.latency_us

    assert 42.5 <= dm4.latency_us <= 44.8 and dm4.prefer_hbm_multicast
    assert dm4.latency_us / 19.15 >= 2.25
    assert 20.5 <= rd192.latency_us <= 22.0 and rd192.bursts_per_read == 1
    assert 29.0 <= rd272.latency_us <= 30.5 and rd272.bursts_per_read == 2
    assert 1.38 <= rd272.split_ratio <= 1.45
    assert hbm_rt < dm4.latency_us - 4.0

    green_4x = ratchet.Pair(
        "calibrated_hbm_roundtrip_beats_4x_crosspe",
        ratchet.Arm("burstdm_hbm_roundtrip", 662.75, 623.40 + hbm_rt),
        ratchet.Arm("slicedm_4x_crosspe_bcast", 668.78, 623.40 + dm4.latency_us + 1.65),
        noise=2.0,
    )
    assert green_4x.status() == ratchet.RankStatus.OK

    dm16 = xd.dm_cross_pe_redistribute_us(m, 655_360, 16, 16, 2560, clusters=2)
    assert 42.0 <= dm16.latency_us <= 44.5 and dm16.prefer_hbm_multicast
    assert 15.5 <= dm16.hbm_multicast_us <= 16.7
    assert 2.60 <= dm16.latency_us / dm16.hbm_multicast_us <= 2.80

    assert (
        xd.dm_cross_pe_redistribute_us(iv.lo, 2_228_224, 4, 64, 8704, static_us=19.15).latency_us
        < dm4.latency_us
        < xd.dm_cross_pe_redistribute_us(iv.hi, 2_228_224, 4, 64, 8704, static_us=19.15).latency_us
    )
    assert (
        cl.hbm_strided_row_read_us(iv.lo, 128, 256, 272).latency_us
        < rd272.latency_us
        < cl.hbm_strided_row_read_us(iv.hi, 128, 256, 272).latency_us
    )


def test_feature_split_stride_sparse_loop_route_dispatch_and_dual_cluster_add() -> None:
    """Single-wave beats 8-slice tiled 5.5x; sparse active loop cures 9.7x static overestimate."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    sw = cl.feature_split_stride_dma_us(m, 2_621_440, 20_480, 1)
    tiled = cl.feature_split_stride_dma_us(m, 2_621_440, 640, 8)
    assert 6.9 <= sw.dma_us <= 7.5 and not sw.prefer_single_wave
    assert 38.0 <= tiled.dma_us <= 40.8 and tiled.prefer_single_wave
    assert 5.30 <= tiled.dma_ratio <= 5.65
    assert sw.total_us < tiled.total_us - 20.0
    assert (
        cl.feature_split_stride_dma_us(iv.lo, 2_621_440, 640, 8).dma_us
        < tiled.dma_us
        < cl.feature_split_stride_dma_us(iv.hi, 2_621_440, 640, 8).dma_us
    )

    rd_fast = dl.route_dispatch_coalesced_us(m, 128, coalesced_lane2=True, dm_vrf_dispatch=True)
    rd_slow = dl.route_dispatch_coalesced_us(m, 128, coalesced_lane2=False, dm_vrf_dispatch=False)
    assert rd_fast.router_store_us == pytest.approx(3.5)
    assert rd_fast.dispatch_us == pytest.approx(70.0)
    assert rd_slow.router_store_us == pytest.approx(48.1)
    assert rd_slow.dispatch_us >= 60_000.0

    sp = dl.sparse_loop_expected_us(m, 127, 3, 73.18, fixed_base_us=746.0 + rd_fast.total_us)
    assert 9.5 <= sp.overestimate_ratio <= 10.0
    assert 1_030.0 <= sp.expected_total_us <= 1_050.0
    assert 10_000.0 <= sp.static_total_us <= 10_250.0

    add_dc = cl.dual_cluster_pointwise_add_us(m, 327_680, dual_cluster=True)
    add_c0 = cl.dual_cluster_pointwise_add_us(m, 327_680, dual_cluster=False)
    assert add_dc.one_pass_eligible and add_dc.serial_windows == 5
    assert 3.8 <= add_dc.latency_us <= 4.2 and 19.5 <= add_c0.latency_us <= 20.5
    assert add_dc.speedup == pytest.approx(5.0)
    assert (
        cl.dual_cluster_pointwise_add_us(iv.lo, 327_680, dual_cluster=True).latency_us
        < add_dc.latency_us
        < cl.dual_cluster_pointwise_add_us(iv.hi, 327_680, dual_cluster=True).latency_us
    )


def test_active_slice_fp8_scaling_gather_dest_rate_reduce_depth_and_custom_bcast() -> None:
    """512/512 active slices beat 64/512 sparse; gather scales dest bytes; 8x DM beats ring256."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    dma512 = rl.packets_fp8_hbm_read_us(m, 1_048_576, 2048, aligned_256b=True, active_slices=512)
    dma64 = rl.packets_fp8_hbm_read_us(m, 1_048_576, 2048, aligned_256b=True, active_slices=64)
    main512 = cl.inter_slice_reduce_main_us(m, 128, active_slices=512, rows=8)
    main64 = cl.inter_slice_reduce_main_us(m, 16, active_slices=64, rows=8)
    assert 1.38 <= dma512 <= 1.48 and 2.55 <= dma64 <= 2.70
    assert 1.98 <= main512.total_us <= 2.12 and 4.40 <= main64.total_us <= 4.62
    assert (dma512 + main512.total_us) < (dma64 + main64.total_us) - 3.5

    ks = [
        cl.inter_slice_reduce_main_us(m, k, active_slices=512).reduce_us
        for k in (1, 4, 16, 32, 128)
    ]
    assert ks[0] == pytest.approx(0.26, abs=0.02)
    assert ks[1] == pytest.approx(0.36, abs=0.02)
    assert ks[2] == pytest.approx(0.74, abs=0.05)
    assert ks[3] == pytest.approx(1.74, abs=0.05)
    assert ks[4] == pytest.approx(2.05, abs=0.05)
    assert all(ks[i] < ks[i + 1] for i in range(len(ks) - 1))

    g64 = cl.dma_gather_dest_rate_us(m, 65_536, 32)
    g128_32 = cl.dma_gather_dest_rate_us(m, 131_072, 32)
    g128_256 = cl.dma_gather_dest_rate_us(m, 131_072, 256)
    g256_32 = cl.dma_gather_dest_rate_us(m, 262_144, 32)
    assert 1.20 <= g64.latency_us <= 1.45
    assert 2.20 <= g128_32.latency_us <= 2.60
    assert 1.35 <= g128_256.latency_us <= 1.46
    assert 4.90 <= g256_32.latency_us <= 5.50
    assert g128_256.latency_us < g128_32.latency_us

    cb8 = cl.sub_custom_broadcast_vs_dm_us(m, 16, 8)
    cb16 = cl.sub_custom_broadcast_vs_dm_us(m, 16, 16)
    assert cb8.custom_bcast_us == pytest.approx(2.78, abs=0.03)
    assert cb16.custom_bcast_us == pytest.approx(4.83, abs=0.03)
    assert cb8.dm_copy_us == pytest.approx(2.98, abs=0.03)
    assert cb8.dm_total_us == pytest.approx(4.06, abs=0.03)
    assert cb8.prefer_dm_copy and cb8.dm_total_us < cb8.custom_total_us - 0.35

    assert (
        cl.dma_gather_dest_rate_us(iv.lo, 131_072, 256).latency_us
        < g128_256.latency_us
        < cl.dma_gather_dest_rate_us(iv.hi, 131_072, 256).latency_us
    )


def test_w8a8_tdma_stretch_chunkwy_recurrence_and_windowed_gqa_calibration() -> None:
    """W8A8 stretches 1.67x/1.94x; ChunkWy 48x multicast beats Windowed GQA at 2/8 slice util."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    iso = rl.w8a8_main_tdma_stretch_us(m, 12.09)
    wt = rl.w8a8_main_tdma_stretch_us(m, 8.89, concurrent_wt_dma=True)
    both = rl.w8a8_main_tdma_stretch_us(m, 12.09, concurrent_wt_dma=True, concurrent_store_dma=True)
    assert iso.stretch_ratio == pytest.approx(1.0)
    assert 14.6 <= wt.stretched_main_us <= 15.1 and 1.65 <= wt.stretch_ratio <= 1.70
    assert 23.1 <= both.stretched_main_us <= 23.8 and 1.92 <= both.stretch_ratio <= 1.97
    assert (
        rl.w8a8_main_tdma_stretch_us(
            iv.lo, 12.09, concurrent_wt_dma=True, concurrent_store_dma=True
        ).stretched_main_us
        < both.stretched_main_us
        < rl.w8a8_main_tdma_stretch_us(
            iv.hi, 12.09, concurrent_wt_dma=True, concurrent_store_dma=True
        ).stretched_main_us
    )

    cwy = cl.chunk_wy_recurrence_us(m, 8, 32, hbm_multicast=True, layer_base_us=867.34)
    cwy_nomc = cl.chunk_wy_recurrence_us(m, 8, 32, hbm_multicast=False, layer_base_us=867.34)
    assert 288.0 <= cwy.recurrence_us <= 296.0
    assert 1_150.0 <= cwy.total_us <= 1_168.0
    assert 1_350.0 <= cwy_nomc.total_us <= 1_374.0
    assert 198.0 <= cwy.multicast_saving_us <= 207.0

    gqa = cl.windowed_gqa_head_slice_us(m, 2, 6, 256, 16, live_windows=1, layer_base_us=827.38)
    assert gqa.slice_utilization == pytest.approx(0.25)
    assert 27.8 <= gqa.gather_per_pass_us <= 28.5
    assert 70.4 <= gqa.total_per_pass_us <= 71.3
    assert 1_125.0 <= gqa.attention_us <= 1_142.0
    assert 1_950.0 <= gqa.live_total_us <= 1_970.0
    assert 3_135.0 <= gqa.static_total_us <= 3_168.0
    assert cwy.total_us < gqa.live_total_us

    assert (
        cl.windowed_gqa_head_slice_us(iv.lo, 2, 6, 256, 16, layer_base_us=827.38).live_total_us
        < gqa.live_total_us
        < cl.windowed_gqa_head_slice_us(iv.hi, 2, 6, 256, 16, layer_base_us=827.38).live_total_us
    )
