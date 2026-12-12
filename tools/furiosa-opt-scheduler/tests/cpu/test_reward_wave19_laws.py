"""TDD RED->GREEN tests for band-outer staging, shared-KV 2-phase TRF, strips, and fusion."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import fusion_laws as fl


def test_band_outer_replicated_projection_red_to_green() -> None:
    """Band-outer staging cuts Replicated broadcasts 3x and models HBM-multicast headroom."""
    m = Machine(chips=1)
    iv = m.interval_pair()

    # RED: ignoring slab-outer broadcast repetition flips multi-pass Replicated ranking.
    red = ratchet.Pair(
        "naive_ignores_slab_outer_replicated_bcasts",
        ratchet.Arm("band_outer", 10_330.1, 26_477.5),
        ratchet.Arm("slab_outer", 26_477.5, 10_330.1),
        noise=50.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: band-outer runs 16 logical broadcasts (32 cluster spans, 4.669 ms) vs 48 slab-outer.
    band = fl.band_outer_and_shared_kv_window_us(
        m, projections=4, bands=4, passes=3, slab_outer=False, base_us=5_661.1
    )
    slab = fl.band_outer_and_shared_kv_window_us(
        m, projections=4, bands=4, passes=3, slab_outer=True, base_us=5_661.1
    )
    hbm = fl.band_outer_and_shared_kv_window_us(
        m, projections=4, bands=4, passes=3, slab_outer=False, stage_via_hbm=True, base_us=5_661.1
    )
    assert band.logical_broadcasts == 16 and band.cluster_spans == 32
    assert slab.logical_broadcasts == 48 and slab.cluster_spans == 96
    assert band.broadcast_us == pytest.approx(4_669.0, abs=0.5)
    assert band.total_us == pytest.approx(10_330.1, abs=0.5)
    assert slab.total_us == pytest.approx(26_477.5, abs=0.5)
    assert hbm.total_us < band.total_us < slab.total_us
    assert band.total_us - hbm.total_us == pytest.approx(4_189.0, abs=5.0)
    assert (
        ratchet.Pair(
            "band_outer_beats_slab_outer_replicated",
            ratchet.Arm("band_outer", 10_330.1, band.total_us),
            ratchet.Arm("slab_outer", 26_477.5, slab.total_us),
            noise=50.0,
        ).status()
        == ratchet.RankStatus.OK
    )
    assert (
        fl.band_outer_and_shared_kv_window_us(
            iv.lo, projections=4, bands=4, passes=3, base_us=5_661.1
        ).total_us
        < band.total_us
        < fl.band_outer_and_shared_kv_window_us(
            iv.hi, projections=4, bands=4, passes=3, base_us=5_661.1
        ).total_us
    )


def test_shared_kv_two_phase_trf_windowed_sweep_red_to_green() -> None:
    """Shared-KV 2-phase TRF cuts 512-tok window DMA 4x, Main 1.9x, Sub 38x, wall 3.77x."""
    m = Machine(chips=1)
    iv = m.interval_pair()

    # RED: pricing shared-KV windowed sweep with per-row gather flips chunked-prefill ranking.
    red = ratchet.Pair(
        "naive_per_row_prices_shared_kv_flip",
        ratchet.Arm("shared_kv_2phase_trf", 5_442.5, 11_545.4),
        ratchet.Arm("per_row_gather", 11_545.4, 5_442.5),
        noise=40.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: exact per-window DMA/Main/Sub/wall split + 8-window chunked prefill total.
    shared = fl.band_outer_and_shared_kv_window_us(
        m, kv_mode="shared_kv_2phase_trf", prefix_windows=8, base_us=3_501.3
    )
    per_row = fl.band_outer_and_shared_kv_window_us(
        m, kv_mode="per_row_gather", prefix_windows=8, base_us=3_501.3
    )
    direct = fl.band_outer_and_shared_kv_window_us(
        m, kv_mode="shared_kv_direct_views", prefix_windows=8, base_us=3_501.3
    )
    assert shared.per_window_dma_us == pytest.approx(151.7, abs=0.1)
    assert shared.per_window_main_us == pytest.approx(145.6, abs=0.1)
    assert shared.per_window_sub_us == pytest.approx(6.1, abs=0.1)
    assert shared.per_window_wall_us == pytest.approx(242.65, abs=0.1)
    assert per_row.per_window_dma_us == pytest.approx(612.3, abs=0.1)
    assert per_row.per_window_main_us == pytest.approx(281.7, abs=0.1)
    assert per_row.per_window_sub_us == pytest.approx(232.2, abs=0.1)
    assert per_row.per_window_wall_us == pytest.approx(914.2, abs=0.1)
    assert shared.total_us == pytest.approx(5_442.5, abs=0.5)
    assert direct.total_us < shared.total_us < per_row.total_us
    assert (
        fl.band_outer_and_shared_kv_window_us(
            iv.lo, kv_mode="shared_kv_2phase_trf", prefix_windows=8, base_us=3_501.3
        ).total_us
        < shared.total_us
        < fl.band_outer_and_shared_kv_window_us(
            iv.hi, kv_mode="shared_kv_2phase_trf", prefix_windows=8, base_us=3_501.3
        ).total_us
    )


def test_macro1024_rotary_strip_widening_vrf_ceiling_and_sync_order() -> None:
    """Macro1024 widening saves 203.84 us, locks Depth=4 VRF ceiling, catches sync interleave."""
    m = Machine(chips=1)
    iv = m.interval_pair()

    # RED: ignoring per-strip sync/table overhead ranks Strip=256 equal or better than Macro1024.
    red = ratchet.Pair(
        "naive_strip256_beats_macro1024_flip",
        ratchet.Arm("macro1024", 1_162.97, 1_366.81),
        ratchet.Arm("strip256", 1_366.81, 1_162.97),
        noise=3.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: Depth=4 fits 8 KiB VRF (6,144 B); Depth=8 overflows (10,240 B) due to vrf_cache.
    assert fl.rotary_strip_vrf_bytes(4, 128) == 6_144
    assert fl.rotary_strip_vrf_bytes(8, 128) == 10_240
    macro = fl.rotary_strip_widening_us(
        m,
        35,
        depth_rows=4,
        head_dim=128,
        zero_all_spans=True,
        inward_short_copy=True,
        base_compute_us=996.31,
    )
    strip256 = fl.rotary_strip_widening_us(
        m,
        143,
        depth_rows=4,
        head_dim=128,
        zero_all_spans=False,
        inward_short_copy=False,
        base_compute_us=996.31,
    )
    depth8 = fl.rotary_strip_widening_us(m, 35, depth_rows=8, head_dim=128)
    assert macro.vrf_fits and strip256.vrf_fits and not depth8.vrf_fits
    assert macro.total_us == pytest.approx(1_162.97, abs=0.1)
    assert strip256.total_us == pytest.approx(1_366.81, abs=0.1)
    assert strip256.total_us - macro.total_us == pytest.approx(203.84, abs=0.1)

    # Source-order serialization: interleaving store(Q) and Sub operand hoist adds +66.19 us.
    clean_ord = fl.rotary_strip_widening_us(
        m, 143, zero_all_spans=False, inward_short_copy=False, base_compute_us=976.3
    )
    serial_ord = fl.rotary_strip_widening_us(
        m,
        143,
        zero_all_spans=False,
        inward_short_copy=False,
        store_between_rotates=True,
        operand_before_norm=True,
        base_compute_us=976.3,
    )
    assert clean_ord.total_us == pytest.approx(1_346.80, abs=0.1)
    assert serial_ord.total_us == pytest.approx(1_412.99, abs=0.1)
    assert clean_ord.total_us < serial_ord.total_us
    assert (
        fl.rotary_strip_widening_us(iv.lo, 35, base_compute_us=996.31).total_us
        < macro.total_us
        < fl.rotary_strip_widening_us(iv.hi, 35, base_compute_us=996.31).total_us
    )


def test_branchless_packed_v_sink_and_multi_task_split_red_to_green() -> None:
    """Branchless TDMA store hides under TU contraction; 5-task code split costs +75 us."""
    m = Machine(chips=1)
    iv = m.interval_pair()

    # RED: charging 4th TDMA store serially instead of hiding under 57.64 us TU flips ranking.
    red = ratchet.Pair(
        "naive_serial_tdma_sink_flip",
        ratchet.Arm("branchless_packed_v_sink", 8_792.0, 9_024.7),
        ratchet.Arm("standalone_pack_v", 9_024.7, 8_792.0),
        noise=5.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: 8.0 us TDMA << 57.64 us TU => 0.00 us Main idle, saving 232.7 us standalone pack.
    fused = fl.sink_fusion_and_task_split_us(
        m,
        blocks=148,
        contraction_us=57.64,
        total_tdma_us=8.0,
        fused_packed_sink=True,
        base_block_us=8_792.0,
    )
    unfused = fl.sink_fusion_and_task_split_us(
        m,
        blocks=148,
        contraction_us=57.64,
        total_tdma_us=8.0,
        fused_packed_sink=False,
        base_block_us=8_792.0,
    )
    assert fused.exposed_tdma_us == 0.0 and fused.tu_idle_us == 0.0 and fused.single_task_safe
    assert fused.total_us == pytest.approx(8_792.0, abs=0.1)
    assert unfused.total_us == pytest.approx(9_024.7, abs=0.1)

    # Multi-task code-region split: dead branch -> 5 tasks (+32 us gaps + 43 us boundary = +75 us).
    one_task = fl.sink_fusion_and_task_split_us(
        m, task_count=1, dead_branch_retained=False, base_block_us=86_835.0
    )
    five_task = fl.sink_fusion_and_task_split_us(
        m,
        task_count=5,
        dead_branch_retained=True,
        isolated_boundary_task=True,
        base_block_us=86_835.0,
    )
    assert one_task.single_task_safe and not five_task.single_task_safe
    assert five_task.inter_task_gap_us == pytest.approx(32.0, abs=0.1)
    assert five_task.isolated_boundary_us == pytest.approx(43.0, abs=0.1)
    assert five_task.total_us - one_task.total_us == pytest.approx(75.0, abs=0.1)
    assert (
        fl.sink_fusion_and_task_split_us(
            iv.lo, fused_packed_sink=False, base_block_us=8_792.0
        ).total_us
        < unfused.total_us
        < fl.sink_fusion_and_task_split_us(
            iv.hi, fused_packed_sink=False, base_block_us=8_792.0
        ).total_us
    )


def test_sub_stovrf_ve_fusion_and_cf_dm_barrier_rejections() -> None:
    """Sub StoVrf + 1-cmd VE saves 62.7 us; runtime if and cross-op slab add +386..404 us."""
    m = Machine(chips=1)
    iv = m.interval_pair()

    # RED: charging Sub StoVrf serially on top of Main VE flips 1-cmd vs 2-cmd ranking.
    red = ratchet.Pair(
        "naive_serial_sub_stovrf_flip",
        ratchet.Arm("sub_stovrf_1cmd_main", 17_758.6, 17_821.3),
        ratchet.Arm("main_2cmd_ve", 17_821.3, 17_758.6),
        noise=2.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: Sub StoVrf (0.42 us) hides under 1-cmd Main VE (0.968 us), saving 62.7 us on 259 blks.
    fused = fl.ve_stovrf_and_cf_barrier_us(m, 259, use_sub_stovrf=True, base_mlp_us=17_507.91)
    two_cmd = fl.ve_stovrf_and_cf_barrier_us(m, 259, use_sub_stovrf=False, base_mlp_us=17_507.91)
    cf_bar = fl.ve_stovrf_and_cf_barrier_us(
        m, 259, use_sub_stovrf=True, runtime_if_after_block0=True, base_mlp_us=17_507.91
    )
    dm_spill = fl.ve_stovrf_and_cf_barrier_us(
        m,
        259,
        use_sub_stovrf=True,
        cross_op_mutable_slab=True,
        slab_kib=196.0,
        base_mlp_us=17_507.91,
    )
    assert fused.exposed_sub_us == 0.0 and fused.cross_op_sram_safe
    assert not dm_spill.cross_op_sram_safe
    assert fused.total_us == pytest.approx(17_758.6, abs=0.2)
    assert two_cmd.total_us == pytest.approx(17_821.3, abs=0.2)
    assert cf_bar.total_us == pytest.approx(18_163.1, abs=0.2)
    assert dm_spill.total_us == pytest.approx(18_145.1, abs=0.2)
    assert fused.total_us < two_cmd.total_us < dm_spill.total_us < cf_bar.total_us
    assert (
        fl.ve_stovrf_and_cf_barrier_us(iv.lo, 259, base_mlp_us=17_507.91).total_us
        < fused.total_us
        < fl.ve_stovrf_and_cf_barrier_us(iv.hi, 259, base_mlp_us=17_507.91).total_us
    )


def test_wave19_laws_reject_invalid_parameters() -> None:
    """Wave 19 laws validate domain bounds at boundary entry."""
    m = Machine(chips=1)
    with pytest.raises(ValueError):
        fl.rotary_strip_vrf_bytes(0, 128)
    with pytest.raises(ValueError):
        fl.band_outer_and_shared_kv_window_us(m, bands=0)
    with pytest.raises(ValueError):
        fl.rotary_strip_widening_us(m, 0)
    with pytest.raises(ValueError):
        fl.sink_fusion_and_task_split_us(m, task_count=0)
    with pytest.raises(ValueError):
        fl.ve_stovrf_and_cf_barrier_us(m, 0)
