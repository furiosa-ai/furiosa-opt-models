"""TDD RED->GREEN tests for cross-PE DM redistribute, HBM multicast, contention, and W8A8 laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import laws, redistribute_laws as xd, routing_laws as rl
from furiosa_opt_scheduler.search.codegen.contraction import RoutingKind, widest_contraction


def test_unlisted_wide_contraction_fallback_avoids_b64_fanout_cliff() -> None:
    """Fallback chooses Ring for (4096, 28672) and reduces blocks b=16->8 for (14336, 4096)."""
    m = Machine()
    iv = m.interval_pair()
    fan64 = rl.dm_to_dm_fanout_us(m, 524_288, 64, chunk_spread=16)
    assert 1_300.0 <= fan64 <= 1_410.0
    assert (
        rl.dm_to_dm_fanout_us(iv.lo, 524_288, 64, chunk_spread=16)
        < fan64
        < rl.dm_to_dm_fanout_us(iv.hi, 524_288, 64, chunk_spread=16)
    )

    row_gu = widest_contraction(4096, 28672)
    assert row_gu is not None
    assert (row_gu.parts, row_gu.blocks, row_gu.passes) == (4, 64, 2)
    assert row_gu.routing == RoutingKind.Ring

    c_ring = rl.contraction_routing_cost(m, 4096, 28672, 4, 64, 2, "Ring")
    c_repl = rl.contraction_routing_cost(m, 4096, 28672, 4, 64, 2, "Replicated")
    assert c_ring.legal and c_ring.total_us < c_repl.total_us - 1_200.0

    row_dn = widest_contraction(14336, 4096)
    assert row_dn is not None
    assert (row_dn.parts, row_dn.blocks, row_dn.passes) == (16, 8, 2)
    assert row_dn.routing == RoutingKind.Replicated
    c_b8 = rl.contraction_routing_cost(m, 14336, 4096, 16, 8, 2, "Replicated")
    c_b16 = rl.contraction_routing_cost(m, 14336, 4096, 16, 16, 1, "Replicated")
    assert c_b8.total_us < c_b16.total_us - 100.0


def test_unified_cross_pe_dm_redistribute_loses_to_hbm_multicast_red_to_green() -> None:
    """Cross-PE/cross-cluster DM->DM transpose and broadcast lose to direct HBM multicast."""
    m = Machine(chips=2)
    iv = m.interval_pair()
    r4x64 = xd.dm_cross_pe_redistribute_us(m, 2_621_440, 4, 64, 160, static_us=11.93)
    r8x32 = xd.dm_cross_pe_redistribute_us(m, 1_572_864, 8, 32, 192, static_us=13.10)
    r2x128 = xd.dm_cross_pe_redistribute_us(m, 4_456_448, 2, 128, 136, static_us=18.80)
    r16w = xd.dm_cross_pe_redistribute_us(m, 4_456_448, 1, 16, 272)
    r16x = xd.dm_cross_pe_redistribute_us(m, 65_536, 16, 16, 128)
    r128x = xd.dm_cross_pe_redistribute_us(m, 8_192, 128, 128, 64)

    assert 46.5 <= r4x64.latency_us <= 51.0 and r4x64.prefer_hbm_multicast
    assert 62.5 <= r8x32.latency_us <= 68.5 and r8x32.prefer_hbm_multicast
    assert 62.5 <= r2x128.latency_us <= 68.5 and r2x128.prefer_hbm_multicast
    assert 16.5 <= r16w.latency_us <= 18.0
    assert 39.0 <= r16x.latency_us <= 43.0 and r16x.prefer_hbm_multicast
    assert 19.5 <= r128x.latency_us <= 21.8 and r128x.prefer_hbm_multicast
    assert 7.9 <= r16x.hbm_multicast_us <= 8.9
    assert 17.8 <= r128x.hbm_multicast_us <= 19.6
    assert r16x.latency_us / r16x.hbm_multicast_us >= 4.4

    assert (
        xd.dm_cross_pe_redistribute_us(iv.lo, 2_621_440, 4, 64, 160).latency_us
        < r4x64.latency_us
        < xd.dm_cross_pe_redistribute_us(iv.hi, 2_621_440, 4, 64, 160).latency_us
    )
    assert (
        xd.hbm_multicast_load_us(iv.lo, 65_536, 16)
        < r16x.hbm_multicast_us
        < xd.hbm_multicast_load_us(iv.hi, 65_536, 16)
    )

    # Static RLIR flips 3b (418.37 static) vs 3a (395.41 static); calibrated law restores 3b < 3a.
    red_flip = ratchet.Pair(
        "static_rlir_flip",
        ratchet.Arm("hbm_multicast", 713.54, 418.37),
        ratchet.Arm("crosspe_dm_alltoall", 837.50, 395.41),
        noise=2.5,
    )
    assert red_flip.status() == ratchet.RankStatus.FLIPPED

    hbm_sum = r4x64.hbm_multicast_us + r8x32.hbm_multicast_us + r2x128.hbm_multicast_us
    dm_sum = r4x64.latency_us + r8x32.latency_us + r2x128.latency_us
    assert dm_sum - hbm_sum >= 105.0
    green = ratchet.Pair(
        "calibrated_hbm_multicast_wins",
        ratchet.Arm("hbm_multicast", 713.54, 647.5 + hbm_sum),
        ratchet.Arm("crosspe_dm_alltoall", 837.50, 647.5 + dm_sum),
        noise=2.5,
    )
    assert green.status() == ratchet.RankStatus.OK


def test_cross_cluster_sram_contention_bounce_and_gather_backpressure_red_to_green() -> None:
    """Cross-cluster 128-B sram->sram throttles Main 6x; slice_tile(>0) bounces; gather stalls."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    tr = xd.dm_cross_pe_redistribute_us(m, 4_194_304, 1, 64, 128)
    assert 23.2 <= tr.latency_us <= 25.8 and tr.prefer_hbm_multicast
    assert tr.latency_us / tr.hbm_multicast_us >= 2.6

    ct = xd.sram_to_sram_main_contention_us(m, 4.42, tr.latency_us)
    assert 27.0 <= ct.stretched_main_us <= 29.8
    assert ct.stretch_ratio >= 5.5 and ct.bounce_copy_us == 0.0

    b0 = xd.sram_to_sram_main_contention_us(m, 2.66, 0.0, slice_tile_offset=0)
    b1 = xd.sram_to_sram_main_contention_us(m, 2.66, 0.0, slice_tile_offset=1)
    assert b0.bounce_copy_us == 0.0 and b0.stretched_main_us == pytest.approx(2.66)
    assert 9.5 <= b1.bounce_copy_us <= 10.5 and b1.stretch_ratio >= 4.5

    bare = xd.listed_gather_backpressure_us(m, 12.0, 0.0)
    bp = xd.listed_gather_backpressure_us(m, 12.0, 3.83)
    assert bare.cp_hold_us == pytest.approx(12.0)
    assert bp.cp_hold_us == pytest.approx(15.83)
    assert (
        xd.listed_gather_backpressure_us(iv.lo, 12.0, 3.83).cp_hold_us
        < bp.cp_hold_us
        < xd.listed_gather_backpressure_us(iv.hi, 12.0, 3.83).cp_hold_us
    )

    red = ratchet.Pair(
        "sram2sram_naive_flip",
        ratchet.Arm("hbm_ctrl", 103_330.0, 103_330.0),
        ratchet.Arm("sram2sram", 106_474.0, 100_330.0),
        noise=50.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    opt_v6 = xd.listed_gather_backpressure_us(m, 12.0, 0.0, tiles=1, layers=20, base_us=101_669.0)
    ctrl = xd.listed_gather_backpressure_us(
        m,
        12.0,
        3.83,
        branch_exit_store_drain_us=20.5,
        hoisted_dm_alloc_loss_us=35.7,
        tiles=4,
        layers=20,
        base_us=100_949.0,
    )
    sram_cand = 101_669.0 + 20.0 * (
        6.0
        * (
            xd.sram_to_sram_main_contention_us(m, 4.42, tr.latency_us, slice_tile_offset=1).wall_us
            - tr.hbm_multicast_us
        )
        + 71.5
    )
    assert opt_v6.total_us < ctrl.total_us < sram_cand
    assert (
        ratchet.Pair(
            "sram2sram_green",
            ratchet.Arm("hbm_ctrl", 103_330.0, ctrl.total_us),
            ratchet.Arm("sram2sram", 106_474.0, sram_cand),
            noise=50.0,
        ).status()
        == ratchet.RankStatus.OK
    )


def test_w8a8_main_keptdm_commit_burstdm_store_and_stacked_moe_laws() -> None:
    """W8A8 Main hits ~1.93x, KeptDm eliminates store TDMA, BurstDm beats 16B, MoE scales active."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    q_w8 = xd.w8a8_fp8_rowtile_main_us(
        m, 256, 5120, 3072, static_us=12.50, quant_overhead_us=20.0, pass0_weight_dma_us=22.0
    )
    gu_w8 = xd.w8a8_fp8_rowtile_main_us(m, 256, 5120, 2176, static_us=8.86)
    assert 16.0 <= q_w8.main_us <= 17.0 and q_w8.exposed_quant_us == 0.0
    assert 1.88 <= q_w8.bf16_speedup <= 1.98
    assert 11.7 <= gu_w8.main_us <= 12.5
    assert (
        xd.w8a8_fp8_rowtile_main_us(iv.lo, 256, 5120, 3072).main_us
        < q_w8.main_us
        < xd.w8a8_fp8_rowtile_main_us(iv.hi, 256, 5120, 3072).main_us
    )

    p64 = rl.packets_fp8_hbm_read_us(m, 11_141_120, 4352, aligned_256b=True, static_us=9.37)
    p32 = rl.packets_fp8_hbm_read_us(m, 11_141_120, 2176, aligned_256b=False, static_us=13.11)
    assert 17.8 <= p64 <= 19.2 and p32 / p64 >= 1.45

    kept_redist = xd.dm_cross_pe_redistribute_us(m, 4_456_448, 1, 16, 272).latency_us
    k_on = xd.kept_dm_commit_us(
        m, 8, 4.30, kept_dm=True, consumer_redist_us=kept_redist, peeled_norm_save_us=7.4
    )
    k_off = xd.kept_dm_commit_us(m, 8, 4.30, kept_dm=False)
    assert k_on.store_us == 0.0 and k_on.total_us < k_off.total_us - 20.0

    st_16b = laws.strided_sram_to_dram_store(m, 65_536, 16, active_slices=128)
    st_bdm = rl.burstdm_hbm_store_us(m, 65_536, 2048, dm_stage_us=8.55)
    assert st_16b >= 165.0 and 8.5 <= st_bdm <= 9.6 and st_16b / st_bdm >= 18.0

    router = xd.softmax_topk_router_us(m, 256, 256, 8, hidden=2048, chips=2)
    assert 50.5 <= router <= 53.8
    assert (
        xd.softmax_topk_router_us(iv.lo, 256, 256, 8)
        < router
        < xd.softmax_topk_router_us(iv.hi, 256, 256, 8)
    )
    moe_1w = xd.stacked_moe_active_window_us(
        m, 256, 1, 66.43, router_us=router, compaction_per_wave_us=409.30, aux_us=354.94
    )
    moe_16w = xd.stacked_moe_active_window_us(
        m, 8, 16, 118.4, router_us=router, compaction_per_wave_us=409.30, aux_us=520.0
    )
    assert 17_500.0 <= moe_1w.total_us <= 18_100.0
    assert 21_800.0 <= moe_16w.total_us <= 22_700.0
    assert moe_1w.total_us < moe_16w.total_us
