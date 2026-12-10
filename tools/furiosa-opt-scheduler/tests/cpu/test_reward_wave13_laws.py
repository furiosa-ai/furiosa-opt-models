"""TDD RED->GREEN tests for Wave-13 DM shuffle, Sub-TDMA, ring contention, W8A8, and sync laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import arbitration_laws as al


def test_rowdm_indm_shuffle_cliff_beats_naive_residency_assumption_red_to_green() -> None:
    """256-slice RowDm(128x2)->InDm(16x16) shuffle cliff is 3.11x slower than HBM->InDm."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: assuming RowDm residency saves -20 us on passes=1 projections flips against silicon.
    red_shuffle = ratchet.Pair(
        "naive_rowdm_residency_flip",
        ratchet.Arm("hbm_tensor_indm", 202.60, 222.60),
        ratchet.Arm("rowdm_shuffle", 294.55, 202.60),
        noise=5.0,
    )
    assert red_shuffle.status() == ratchet.RankStatus.FLIPPED

    # GREEN: RowDm->InDm triggers 43.05..44.46 us shuffle vs 13.86 / 23.63 us HBM->InDm.
    rdm_2048 = al.rowdm_indm_shuffle_us(m, width=2048, rows=256, source="row_dm")
    hbm_2048 = al.rowdm_indm_shuffle_us(m, width=2048, rows=256, source="hbm_tensor")
    rdm_256 = al.rowdm_indm_shuffle_us(m, width=256, rows=256, source="row_dm")
    hbm_256 = al.rowdm_indm_shuffle_us(m, width=256, rows=256, source="hbm_tensor", chunk_bytes=32)

    assert rdm_2048.prefer_hbm and hbm_2048.prefer_hbm and rdm_256.prefer_hbm
    assert rdm_2048.selected_us == pytest.approx(43.054, abs=0.05)
    assert hbm_2048.selected_us == pytest.approx(13.862, abs=0.05)
    assert rdm_2048.slowdown_ratio == pytest.approx(3.11, abs=0.02)
    assert rdm_256.selected_us == pytest.approx(44.465, abs=0.05)
    assert hbm_256.selected_us == pytest.approx(23.630, abs=0.05)
    assert rdm_256.slowdown_ratio == pytest.approx(1.88, abs=0.02)

    layer_hbm = al.rowdm_indm_shuffle_us(
        m, width=2048, rows=256, source="hbm_tensor", projections=3, base_layer_us=202.60
    )
    layer_rdm = al.rowdm_indm_shuffle_us(
        m, width=2048, rows=256, source="row_dm", projections=3, base_layer_us=202.60
    )
    assert layer_hbm.total_us < layer_rdm.total_us
    assert (
        al.rowdm_indm_shuffle_us(iv.lo, 2048, 256, source="row_dm").selected_us
        < rdm_2048.selected_us
        < al.rowdm_indm_shuffle_us(iv.hi, 2048, 256, source="row_dm").selected_us
    )
    assert (
        ratchet.Pair(
            "hbm_tensor_indm_beats_rowdm_shuffle",
            ratchet.Arm("hbm_tensor", 202.60, layer_hbm.total_us),
            ratchet.Arm("row_dm", 294.55, layer_rdm.total_us),
            noise=5.0,
        ).status()
        == ratchet.RankStatus.OK
    )


def test_sub_live_across_tdma_and_ring_switch_contention_red_to_green() -> None:
    """Live Sub across TDMA stalls +20.38 us/grp; Sub CustomBroadcast contends with Main VRU."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # Sub live across TDMA under source-graph ordering: load_gu (+13.57) and gather (+6.81).
    stall_load = al.sub_live_across_tdma_us(
        m, tdma_fifo_us=13.57, base_tu_us=2.06, sub_live_across_tdma=True
    )
    stall_gather = al.sub_live_across_tdma_us(
        m, tdma_fifo_us=6.81, base_tu_us=2.06, sub_live_across_tdma=True
    )
    scoped_step = al.sub_live_across_tdma_us(
        m, tdma_fifo_us=13.57, base_tu_us=1.21, sub_live_across_tdma=False
    )
    bal_live = al.sub_live_across_tdma_us(
        m,
        tdma_fifo_us=20.38,
        sub_live_across_tdma=True,
        groups=32,
        base_window_us=1834.81,
    )
    bal_scoped = al.sub_live_across_tdma_us(
        m,
        tdma_fifo_us=20.38,
        sub_live_across_tdma=False,
        groups=32,
        base_window_us=1784.42,
    )

    assert stall_load.serialized and stall_gather.serialized and not scoped_step.serialized
    assert stall_load.step_us == pytest.approx(15.63, abs=0.05)
    assert stall_gather.step_us == pytest.approx(8.87, abs=0.05)
    assert scoped_step.step_us == pytest.approx(1.21, abs=0.01)
    assert bal_live.total_stall_us == pytest.approx(652.16, abs=0.5)
    assert bal_scoped.total_us < bal_live.total_us
    assert (
        al.sub_live_across_tdma_us(iv.lo, 13.57, 2.06).step_us
        < stall_load.step_us
        < al.sub_live_across_tdma_us(iv.hi, 13.57, 2.06).step_us
    )

    # Sub CustomBroadcast vs Main vector_inter_slice_reduce ring-switch contention (0.438 -> 2.339).
    iso_w16 = al.sub_bcast_main_vru_contention_us(m, 0.438, overlap_fraction=0.0)
    iso_w8 = al.sub_bcast_main_vru_contention_us(m, 0.303, overlap_fraction=0.0)
    cont_w16 = al.sub_bcast_main_vru_contention_us(
        m, 0.438, sub_bcast_us=1.901, overlap_fraction=1.0, groups=32
    )
    assert not iso_w16.contended and not iso_w8.contended and cont_w16.contended
    assert iso_w16.contended_main_us == pytest.approx(0.438, abs=0.005)
    assert iso_w8.contended_main_us == pytest.approx(0.303, abs=0.005)
    assert cont_w16.contended_main_us == pytest.approx(2.339, abs=0.01)
    assert cont_w16.slowdown_ratio == pytest.approx(5.34, abs=0.05)
    assert (
        al.sub_bcast_main_vru_contention_us(iv.lo, 0.438).contended_main_us
        < cont_w16.contended_main_us
        < al.sub_bcast_main_vru_contention_us(iv.hi, 0.438).contended_main_us
    )


def test_w8a8_small_k_crossover_and_butterfly_compaction_red_to_green() -> None:
    """W8A8 wins on large-K (2048), loses on small-K (256); butterfly beats max-scan 3.25x."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: assuming W8A8 beats W8A16 on small K=256 down projection flips against silicon (+216.7).
    red_small_k = ratchet.Pair(
        "naive_full_w8a8_small_k_flip",
        ratchet.Arm("hybrid_w8a16_down", 1784.42, 1850.0),
        ratchet.Arm("full_w8a8_down", 2001.08, 1784.42),
        noise=15.0,
    )
    assert red_small_k.status() == ratchet.RankStatus.FLIPPED

    # GREEN: K=2048 wins (1.21 vs 2.06 us/exp, 1.70x, -50.4 us net), K=256 loses (+216.6 us).
    gu_w8a8 = al.w8a8_small_k_crossover_us(
        m,
        k=2048,
        n=512,
        wave=8,
        use_w8a8=True,
        quant_spread_per_grp_us=5.225,
        groups=32,
        base_window_us=1834.81,
    )
    gu_w8a16 = al.w8a8_small_k_crossover_us(
        m,
        k=2048,
        n=512,
        wave=8,
        use_w8a8=False,
        quant_spread_per_grp_us=5.225,
        groups=32,
        base_window_us=1834.81,
    )
    dn_w8a8 = al.w8a8_small_k_crossover_us(
        m,
        k=256,
        n=2048,
        wave=8,
        use_w8a8=True,
        quant_spread_per_grp_us=10.1,
        quant_overlap_us=2.25,
        groups=32,
        base_window_us=1784.42,
    )
    dn_w8a16 = al.w8a8_small_k_crossover_us(
        m,
        k=256,
        n=2048,
        wave=8,
        use_w8a8=False,
        quant_spread_per_grp_us=10.1,
        quant_overlap_us=2.25,
        groups=32,
        base_window_us=1784.42,
    )

    assert gu_w8a8.w8a8_wins and not dn_w8a8.w8a8_wins
    assert gu_w8a8.w8a8_exp_us == pytest.approx(1.210, abs=0.01)
    assert gu_w8a8.w8a16_exp_us == pytest.approx(2.060, abs=0.01)
    assert gu_w8a8.total_us == pytest.approx(1784.42, abs=0.5)
    assert dn_w8a8.total_us == pytest.approx(2001.08, abs=1.0)
    assert gu_w8a8.total_us < gu_w8a16.total_us
    assert dn_w8a16.total_us < dn_w8a8.total_us
    assert (
        al.w8a8_small_k_crossover_us(
            iv.lo, 256, 2048, groups=32, quant_overlap_us=2.25, base_window_us=1784.42
        ).total_us
        < dn_w8a8.total_us
        < al.w8a8_small_k_crossover_us(
            iv.hi, 256, 2048, groups=32, quant_overlap_us=2.25, base_window_us=1784.42
        ).total_us
    )

    # O(log R) Hillis-Steele butterfly compaction + wave-group=8 vs O(R*W) max-scan.
    prefix_only = al.butterfly_compaction_us(m, rows=256, waves=1, mode="butterfly")
    bal_bf = al.butterfly_compaction_us(
        m,
        rows=256,
        waves=1,
        mode="butterfly",
        wave_group=8,
        compute_base_us=1460.0,
        fixed_overhead_us=307.92,
    )
    bal_ms = al.butterfly_compaction_us(
        m,
        rows=256,
        waves=1,
        mode="max_scan",
        wave_group=1,
        compute_base_us=1460.0,
        fixed_overhead_us=307.92,
    )
    unif_bf = al.butterfly_compaction_us(
        m,
        rows=256,
        waves=32,
        mode="butterfly",
        wave_group=8,
        compute_base_us=1460.0,
        fixed_overhead_us=382.60,
    )
    unif_ms = al.butterfly_compaction_us(
        m,
        rows=256,
        waves=32,
        mode="max_scan",
        wave_group=1,
        compute_base_us=1460.0,
        fixed_overhead_us=382.60,
    )
    assert prefix_only.stages == 8 and prefix_only.prefix_sum_us == pytest.approx(16.50, abs=0.05)
    assert bal_ms.compaction_us - bal_bf.compaction_us == pytest.approx(195.9, abs=0.5)
    assert unif_ms.compaction_us - unif_bf.compaction_us == pytest.approx(2399.4, abs=5.0)
    assert bal_bf.total_us == pytest.approx(1784.42, abs=0.5)
    assert unif_bf.total_us == pytest.approx(1939.70, abs=0.5)
    assert unif_ms.total_us == pytest.approx(6294.96, abs=2.0)
    assert unif_ms.total_us / unif_bf.total_us == pytest.approx(3.25, abs=0.02)
    assert bal_bf.total_us < bal_ms.total_us and unif_bf.total_us < unif_ms.total_us


def test_split_phase_cluster_sync_zero_cost_refutation_red_to_green() -> None:
    """Already-satisfied split-phase SyncAcquire(Cluster) costs ~0 ns when T_sep >= skew."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: fixed-barrier model forecasting -0.75..-1.15 ms on 320 removed syncs flips on r448.
    red_fixed_sync = ratchet.Pair(
        "naive_fixed_cluster_sync_flip_r448",
        ratchet.Arm("with_320_split_syncs", 102_601.0, 102_601.0),
        ratchet.Arm("without_320_split_syncs", 102_608.0, 101_750.0),
        noise=2.0,
    )
    assert red_fixed_sync.status() == ratchet.RankStatus.FLIPPED

    # GREEN: when T_sep (26..45 us) >= skew_cluster (16 us), pair stall is 0 us (null delta).
    r448_with = al.split_phase_cluster_sync_us(
        m, 16.0, 45.0, barriers_per_layer=8, sync_present=True, layers=40, base_step_us=102_601.0
    )
    r448_without = al.split_phase_cluster_sync_us(
        m, 16.0, 45.0, barriers_per_layer=8, sync_present=False, layers=40, base_step_us=102_601.0
    )
    r416_with = al.split_phase_cluster_sync_us(
        m, 16.0, 38.0, barriers_per_layer=8, sync_present=True, layers=40, base_step_us=99_310.0
    )
    assert r448_with.already_satisfied and r416_with.already_satisfied
    assert r448_with.pair_stall_us == 0.0 and r448_with.total_stall_us == 0.0
    assert r448_with.total_us == pytest.approx(r448_without.total_us, abs=1e-9)
    assert r448_with.naive_fixed_barrier_us == pytest.approx(352.0, abs=0.5)

    # Monotone decay across batch sizes: narrow tail-down span recovers -64 us at r320 -> 0 at r416.
    r320_with = al.split_phase_cluster_sync_us(
        m,
        16.0,
        26.0,
        barriers_per_layer=8,
        sync_present=True,
        tail_stall_per_layer_us=1.60,
        layers=40,
        base_step_us=81_179.0,
    )
    r320_without = al.split_phase_cluster_sync_us(
        m,
        16.0,
        26.0,
        barriers_per_layer=8,
        sync_present=False,
        tail_stall_per_layer_us=1.60,
        layers=40,
        base_step_us=81_179.0,
    )
    unsplit = al.split_phase_cluster_sync_us(
        m, 16.0, 4.0, barriers_per_layer=1, sync_present=True, layers=1
    )
    assert not r320_with.already_satisfied and not unsplit.already_satisfied
    assert r320_with.total_us - r320_without.total_us == pytest.approx(64.0, abs=0.1)
    assert unsplit.pair_stall_us == pytest.approx(12.0, abs=0.05)
    assert (
        al.split_phase_cluster_sync_us(iv.lo, 16.0, 4.0, barriers_per_layer=1, layers=1).total_us
        < unsplit.total_us
        < al.split_phase_cluster_sync_us(iv.hi, 16.0, 4.0, barriers_per_layer=1, layers=1).total_us
    )

    # Input validation guards reject invalid arguments.
    with pytest.raises(ValueError):
        al.rowdm_indm_shuffle_us(m, width=0)
    with pytest.raises(ValueError):
        al.sub_live_across_tdma_us(m, tdma_fifo_us=-1.0)
    with pytest.raises(ValueError):
        al.sub_bcast_main_vru_contention_us(m, isolated_main_us=-0.5)
    with pytest.raises(ValueError):
        al.w8a8_small_k_crossover_us(m, k=0, n=512)
    with pytest.raises(ValueError):
        al.butterfly_compaction_us(m, rows=0)
    with pytest.raises(ValueError):
        al.split_phase_cluster_sync_us(m, skew_cluster_us=-1.0, separation_work_us=10.0)
