"""TDD RED->GREEN tests for Wave-12 DM NoC-timeout, VE pacing, DM fusion, and PDMA split laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import pacing_laws as pl


def test_dm_bank_spread_noc_timeout_and_step0_branch_order_red_to_green() -> None:
    """Bank-spread inner stride drops Sub DM util 25%->8% (<100%), unlocking 100% TU 35.15 us."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: ignoring DM bank-timeout serialization predicts identical cost for aliased vs spread.
    aliased = pl.dm_noc_timeout_us(
        m,
        main_dmn_util_pct=75,
        sub_dmn_util_pct=25,
        sub_us=0.70,
        sram_dma_in_flight=True,
        inner_stride_bytes=128,
        base_trip_us=35.15,
        trips=105,
        base_total_us=4637.0,
    )
    spread = pl.dm_noc_timeout_us(
        m,
        main_dmn_util_pct=75,
        sub_dmn_util_pct=8,
        sub_us=0.70,
        sram_dma_in_flight=True,
        inner_stride_bytes=32,
        base_trip_us=35.15,
        trips=105,
        base_total_us=4637.0,
    )
    step0_late = pl.dm_noc_timeout_us(
        m,
        main_dmn_util_pct=75,
        sub_dmn_util_pct=8,
        sub_us=0.70,
        sram_dma_in_flight=True,
        inner_stride_bytes=32,
        base_trip_us=35.15,
        trips=105,
        base_total_us=4637.0,
        step0_after_branch=True,
    )
    no_dma = pl.dm_noc_timeout_us(
        m, main_dmn_util_pct=75, sub_dmn_util_pct=25, sub_us=0.70, sram_dma_in_flight=False
    )

    assert aliased.combined_util_pct == 100 and aliased.noc_timeout_triggered
    assert not aliased.bank_spread_healthy
    assert spread.combined_util_pct == 83 and not spread.noc_timeout_triggered
    assert spread.bank_spread_healthy and spread.exposed_sub_us == 0.0
    assert not no_dma.noc_timeout_triggered and no_dma.exposed_sub_us == 0.0
    assert spread.trip_us == pytest.approx(35.15, abs=0.01)
    assert aliased.trip_us == pytest.approx(35.85, abs=0.01)
    assert spread.total_us == pytest.approx(4637.0, abs=0.1)
    assert step0_late.total_us == pytest.approx(4650.34, abs=0.1)
    assert aliased.total_us == pytest.approx(4710.5, abs=0.5)
    assert spread.total_us < step0_late.total_us < aliased.total_us
    assert (
        pl.dm_noc_timeout_us(iv.lo, 75, 25, 0.70, trips=105, base_total_us=4637.0).total_us
        < aliased.total_us
        < pl.dm_noc_timeout_us(iv.hi, 75, 25, 0.70, trips=105, base_total_us=4637.0).total_us
    )
    assert (
        ratchet.Pair(
            "dm_bank_spread_unlocks_sub_register",
            ratchet.Arm("bank_spread", 4637.0, spread.total_us),
            ratchet.Arm("channel_major", 4710.82, aliased.total_us),
            noise=2.0,
        ).status()
        == ratchet.RankStatus.OK
    )


def test_slab_quarter_pacing_ve_epilogue_and_dm_fusion_pack_red_to_green() -> None:
    """Deferring slab_quarter(0), deferring VE sink past fill/DMA, and DM fusion match silicon."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # Multi-pass double-buffer vs single-buffer and block-0 triple-DMA stretch (-32.4 us).
    p2_single = pl.slab_quarter_pacing_us(m, passes=2, slab_kib=294, contraction_us=77.05)
    p3_block0 = pl.slab_quarter_pacing_us(
        m, passes=3, slab_kib=196, contraction_us=51.96, quarter0_on_block0=True
    )
    p3_defer = pl.slab_quarter_pacing_us(
        m, passes=3, slab_kib=196, contraction_us=51.96, quarter0_on_block0=False
    )
    assert not p2_single.double_buffered and p3_block0.double_buffered and p3_defer.double_buffered
    assert p3_defer.total_stretch_us == 0.0
    assert p3_block0.total_stretch_us == pytest.approx(32.4, abs=0.1)
    assert p3_defer.total_us == pytest.approx(5909.1, abs=0.1)
    assert p3_block0.total_us == pytest.approx(5941.5, abs=0.1)
    assert p2_single.total_us == pytest.approx(5998.7, abs=0.1)
    assert p3_defer.total_us < p3_block0.total_us < p2_single.total_us

    # RED: naive VE sink fusion assuming 100% overlap flips against silicon (+1.435 ms miss).
    red_ve = ratchet.Pair(
        "naive_ve_sink_before_fill_flip",
        ratchet.Arm("unfused_ctrl", 12302.7, 12302.7),
        ratchet.Arm("sub_sink_before_fill", 13738.9, 11600.0),
        noise=10.0,
    )
    assert red_ve.status() == ratchet.RankStatus.FLIPPED

    # GREEN: VE-locked contraction head-of-line blocks fill + prefetch when sink runs first.
    ve_bad = pl.ve_epilogue_order_us(
        m, blocks=259, contraction_us=44.2, ve_sink_us=1.72, fused=True, sink_before_fill=True
    )
    ve_unfused = pl.ve_epilogue_order_us(
        m, blocks=259, contraction_us=44.2, ve_sink_us=0.0, fused=False
    )
    ve_good = pl.ve_epilogue_order_us(
        m, blocks=259, contraction_us=44.2, ve_sink_us=1.21, fused=True, sink_before_fill=False
    )
    assert ve_bad.ve_head_of_line_blocked and not ve_good.ve_head_of_line_blocked
    assert ve_good.total_us == pytest.approx(11913.8, abs=0.5)
    assert ve_unfused.total_us == pytest.approx(12302.7, abs=0.5)
    assert ve_bad.total_us == pytest.approx(13696.0, abs=50.0)
    assert ve_good.total_us < ve_unfused.total_us < ve_bad.total_us
    assert (
        pl.ve_epilogue_order_us(iv.lo, 259, 44.2, 1.21).total_us
        < ve_good.total_us
        < pl.ve_epilogue_order_us(iv.hi, 259, 44.2, 1.21).total_us
    )

    # DM elementwise fusion (510 -> 408 MB, 2 -> 1 pass: 649.3 -> 525.0 us, -124.3 us).
    fused_ew = pl.dm_elementwise_fusion_us(m, hbm_mb=408.0, passes=1)
    unfused_ew = pl.dm_elementwise_fusion_us(m, hbm_mb=510.0, passes=2)
    assert fused_ew.fused_single_pass and not unfused_ew.fused_single_pass
    assert fused_ew.total_us == pytest.approx(525.0, abs=0.2)
    assert unfused_ew.total_us == pytest.approx(649.3, abs=0.2)
    assert unfused_ew.total_us - fused_ew.total_us == pytest.approx(124.3, abs=0.2)

    # VRF first-fit fragmentation (inv_b before shift fragments 3072 B hole to 2816 B) & SPM cap.
    vrf_frag = pl.check_local_memory_pack(
        (
            pl.VrfEvent("alloc", "gain", 3072),
            pl.VrfEvent("alloc", "gate", 3072),
            pl.VrfEvent("alloc", "scratch", 2048),
            pl.VrfEvent("free", "gate"),
            pl.VrfEvent("alloc", "inv_b", 256),
            pl.VrfEvent("alloc", "shift", 3072),
        ),
        vrf_cap_bytes=8192,
        spm_base_slots=45,
        spm_extra_slots=24,
    )
    vrf_clean = pl.check_local_memory_pack(
        (
            pl.VrfEvent("alloc", "gain", 3072),
            pl.VrfEvent("alloc", "gate", 3072),
            pl.VrfEvent("free", "gate"),
            pl.VrfEvent("alloc", "shift", 3072),
            pl.VrfEvent("alloc", "inv_b", 256),
        ),
        vrf_cap_bytes=8192,
        spm_base_slots=45,
        spm_extra_slots=8,
    )
    assert not vrf_frag.vrf_fits and not vrf_frag.spm_fits
    assert vrf_clean.vrf_fits and vrf_clean.spm_fits and vrf_clean.vrf_peak_bytes == 6400


def test_multichip_pdma_split_prefix_cluster_and_ring_tail_refutation_red_to_green() -> None:
    """PDMA transfer floor, for->if sync, 4x prefix, and ring breakout refute split variants."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: pricing sub-256-row PDMA purely by bytes/BW flips against every split measurement.
    red_pdma = ratchet.Pair(
        "naive_bytes_only_pdma_split_flip",
        ratchet.Arm("two_x_256_ctrl", 99558.0, 99558.0),
        ratchet.Arm("three_x_128_split", 101838.0, 97600.0),
        noise=20.0,
    )
    assert red_pdma.status() == ratchet.RankStatus.FLIPPED

    # GREEN Law 1: extra rolled-loop PDMA transfer costs ~53.2 us/L (> 35 us floor) = +2.29 ms/43L.
    ctrl_1x256 = pl.pdma_split_pipeline_us(m, 1, baseline_transfers=1, base_step_us=91_515.0)
    split_2x128 = pl.pdma_split_pipeline_us(m, 2, baseline_transfers=1, base_step_us=91_515.0)
    assert not ctrl_1x256.split_regresses and split_2x128.split_regresses
    assert split_2x128.extra_transfer_us >= pl.PDMA_FIXED_TRANSFER_US
    assert split_2x128.total_us == pytest.approx(93_802.6, abs=20.0)
    assert ctrl_1x256.total_us < split_2x128.total_us

    # GREEN Law 2: extra buffer exit sync (+254 us/43L) + for->if serialization (+1.35 ms).
    exit_sync_0trip = pl.pdma_split_pipeline_us(
        m, 1, baseline_transfers=1, extra_multichip_buffers=1, layers=43
    )
    cross_branch = pl.pdma_split_pipeline_us(
        m,
        2,
        baseline_transfers=2,
        extra_multichip_buffers=1,
        cross_branch_pdma=True,
        layers=43,
        base_step_us=102_934.0,
    )
    assert exit_sync_0trip.total_overhead_us == pytest.approx(254.13, abs=2.0)
    assert cross_branch.total_overhead_us == pytest.approx(1350.63, abs=15.0)
    assert cross_branch.total_us == pytest.approx(104_284.6, abs=40.0)

    # GREEN Law 3: cross-engine PDMA/TDMA shared buffer WAW drain (+1,357 us/43L even on 0-trip).
    waw_0trip = pl.pdma_split_pipeline_us(
        m, 1, baseline_transfers=1, pdma_tdma_shared_buffer=True, layers=43
    )
    assert waw_0trip.total_overhead_us == pytest.approx(1357.08, abs=5.0)
    assert (
        pl.pdma_split_pipeline_us(iv.lo, 2, baseline_transfers=1, base_step_us=91_515.0).total_us
        < split_2x128.total_us
        < pl.pdma_split_pipeline_us(iv.hi, 2, baseline_transfers=1, base_step_us=91_515.0).total_us
    )

    # GREEN Law 4: single-cluster to_dm_prefix is 4x slower per byte than full-chip to_dm_view.
    full_128 = pl.single_cluster_prefix_load_us(m, 11_020_000, single_cluster=False, layers=1)
    one_cl_128 = pl.single_cluster_prefix_load_us(m, 11_020_000, single_cluster=True, layers=1)
    step_full = pl.single_cluster_prefix_load_us(
        m, 17_800_000, single_cluster=False, layers=43, base_step_us=82_925.0
    )
    step_one_cl = pl.single_cluster_prefix_load_us(
        m, 17_800_000, single_cluster=True, layers=43, base_step_us=82_925.0
    )
    assert one_cl_128.slowdown == pytest.approx(4.0)
    assert full_128.latency_us == pytest.approx(11.47, abs=0.05)
    assert one_cl_128.latency_us == pytest.approx(45.86, abs=0.2)
    assert step_one_cl.total_us == pytest.approx(85_274.2, abs=60.0)
    assert step_full.total_us < step_one_cl.total_us

    # GREEN Law 5: breaking a partial tail out of a 3-buf prefetch ring loses; in-place prefix wins.
    inplace = pl.ring_tail_prefix_us(m, "inplace_prefix", base_step_us=99_545.0)
    ring_full = pl.ring_tail_prefix_us(m, "ring_full", base_step_us=99_545.0)
    br_pref = pl.ring_tail_prefix_us(m, "breakout_prefetched", base_step_us=99_545.0)
    br_unpref = pl.ring_tail_prefix_us(m, "breakout_unprefetched", base_step_us=99_545.0)
    assert inplace.ring_preserved and ring_full.ring_preserved
    assert not br_pref.ring_preserved and not br_unpref.ring_preserved
    assert inplace.total_delta_us == pytest.approx(-24.08, abs=0.5)
    assert br_pref.total_delta_us == pytest.approx(76.11, abs=1.0)
    assert br_unpref.total_delta_us == pytest.approx(190.06, abs=1.0)
    assert inplace.total_us < ring_full.total_us < br_pref.total_us < br_unpref.total_us

    # Input validation guards reject negative arguments.
    with pytest.raises(ValueError):
        pl.dm_noc_timeout_us(m, -1, 8, 0.70)
    with pytest.raises(ValueError):
        pl.pdma_split_pipeline_us(m, -1)
    with pytest.raises(ValueError):
        pl.single_cluster_prefix_load_us(m, -1)
