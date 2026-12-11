"""TDD RED->GREEN tests for Wave-10 packed GQA, Broadcast01, InterTranspose, and prefix laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import switch_laws as sw
from tests.calibration import sync_laws as sl


def test_gqa_packed_head_slots_and_double_buffer_red_to_green() -> None:
    """Packing 4 row-group tiles into idle KV-head PE slots cuts GQA 4.19x and layer 1.88x."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: unpacked KvHeads=2 leaves 3/4 of PE slots idle (285 GB/s gather, 1,133.4 us GQA).
    unpacked = sw.gqa_packed_head_slots_us(
        m, 2, 6, 256, 16, pack_factor=1, double_buffer=False, layer_base_us=827.38
    )
    # GREEN: 4-way packing + pair double-buffering saturates slices (867 GB/s, 270.4 us GQA).
    packed = sw.gqa_packed_head_slots_us(
        m, 2, 6, 256, 16, pack_factor=4, double_buffer=True, layer_base_us=774.22
    )

    assert unpacked.slice_utilization == pytest.approx(0.25)
    assert packed.slice_utilization == pytest.approx(1.0)
    assert unpacked.gather_gbps == pytest.approx(285.0, abs=0.5)
    assert packed.gather_gbps == pytest.approx(867.0, abs=0.5)
    assert 3.00 <= packed.gather_gbps / unpacked.gather_gbps <= 3.10
    assert 31.0 <= packed.gather_per_pass_us <= 38.0
    assert unpacked.tu_total_us / packed.tu_total_us == pytest.approx(4.0, abs=1e-6)
    assert 4.15 <= unpacked.attention_us / packed.attention_us <= 4.25
    assert packed.attention_us == pytest.approx(270.41, abs=0.10)
    assert unpacked.total_us == pytest.approx(1_960.82, abs=0.10)
    assert packed.total_us == pytest.approx(1_044.63, abs=0.10)
    assert (
        sw.gqa_packed_head_slots_us(
            iv.lo, 2, 6, 256, 16, pack_factor=4, double_buffer=True, layer_base_us=774.22
        ).total_us
        < packed.total_us
        < sw.gqa_packed_head_slots_us(
            iv.hi, 2, 6, 256, 16, pack_factor=4, double_buffer=True, layer_base_us=774.22
        ).total_us
    )
    assert (
        ratchet.Pair(
            "tp2_full_attn_packed4x_beats_unpacked",
            ratchet.Arm("packed4x", 1_044.63, packed.total_us),
            ratchet.Arm("unpacked", 1_960.82, unpacked.total_us),
            noise=3.0,
        ).status()
        == ratchet.RankStatus.OK
    )


def test_sharded_broadcast01_intertranspose_split3_and_dual_cluster_sigmoid_mul() -> None:
    """Broadcast01 beats CustomBroadcast 14.2x; InterTranspose beats TDMA 3.2-5.2x; 64L 1.54x."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    bc = sw.sharded_broadcast01_vs_custom_us(m, 8, 64, slice0=1, single_source_flits=1024)
    assert bc.prefer_bcast01
    assert bc.bcast01_us == pytest.approx(2.31, abs=0.02)
    assert bc.custom_bcast_us == pytest.approx(32.90, abs=0.05)
    assert 14.0 <= bc.speedup_vs_custom <= 14.5
    assert 3.5 <= bc.speedup_vs_hbm <= 3.75
    assert (
        sw.sharded_broadcast01_vs_custom_us(iv.lo, 8, 64, single_source_flits=1024).bcast01_us
        < bc.bcast01_us
        < sw.sharded_broadcast01_vs_custom_us(iv.hi, 8, 64, single_source_flits=1024).bcast01_us
    )

    it_silu = sw.intertranspose_vs_tdma_us(
        m, 1024, 16, fused_op="silu", occurrences=9, base_us=811.17
    )
    it_bf16 = sw.intertranspose_vs_tdma_us(m, 1024, 16, fused_op="bf16_cast")
    assert it_silu.prefer_inter_transpose and it_bf16.prefer_inter_transpose
    assert it_silu.tdma_per_op_us == pytest.approx(6.45, abs=0.05)
    assert it_silu.inter_per_op_us == pytest.approx(2.01, abs=0.03)
    assert it_bf16.inter_per_op_us == pytest.approx(1.23, abs=0.03)
    assert 3.15 <= it_silu.speedup <= 3.35
    assert 5.15 <= it_bf16.speedup <= 5.35
    assert it_silu.inter_total_us == pytest.approx(829.26, abs=0.10)
    assert it_silu.tdma_total_us == pytest.approx(869.06, abs=0.30)
    assert (
        sw.intertranspose_vs_tdma_us(iv.lo, 1024, 16, fused_op="silu").inter_per_op_us
        < it_silu.inter_per_op_us
        < sw.intertranspose_vs_tdma_us(iv.hi, 1024, 16, fused_op="silu").inter_per_op_us
    )

    sp7 = sw.hbm_multi_unit_split_us(m, 3_500_000, 7, zero_copy=False)
    sp0 = sw.hbm_multi_unit_split_us(m, 3_500_000, 7, zero_copy=True)
    assert sp7.latency_us == pytest.approx(33.81, abs=0.05)
    assert 205.0 <= sp7.effective_gbps <= 209.0
    assert sp0.latency_us == 0.0
    assert (
        sw.hbm_multi_unit_split_us(iv.lo, 3_500_000, 7).latency_us
        < sp7.latency_us
        < sw.hbm_multi_unit_split_us(iv.hi, 3_500_000, 7).latency_us
    )

    sm_dc = sw.dual_cluster_sigmoid_mul_us(m, 4_500_000, dual_cluster=True, serial_loops=6)
    sm_sc = sw.dual_cluster_sigmoid_mul_us(m, 4_500_000, dual_cluster=False, serial_loops=6)
    assert sm_dc.latency_us == pytest.approx(17.62, abs=0.05)
    assert sm_sc.latency_us == pytest.approx(35.79, abs=0.05)
    assert 2.00 <= sm_dc.speedup <= 2.06
    assert (
        sw.dual_cluster_sigmoid_mul_us(iv.lo, 4_500_000, dual_cluster=True).latency_us
        < sm_dc.latency_us
        < sw.dual_cluster_sigmoid_mul_us(iv.hi, 4_500_000, dual_cluster=True).latency_us
    )

    # True 64L hybrid projection: 48 linear-recurrence + 16 full-attention = 87.02 -> 56.52 ms.
    packed_attn = sw.gqa_packed_head_slots_us(
        m, 2, 6, 256, 16, pack_factor=4, double_buffer=True, layer_base_us=774.22
    )
    hybrid_fast_ms = (48.0 * it_silu.inter_total_us + 16.0 * packed_attn.total_us) / 1000.0
    assert hybrid_fast_ms == pytest.approx(56.52, abs=0.05)


def test_control_table_prologue_drain_and_per_cluster_prefix_ceiling_red_to_green() -> None:
    """Prologue sync drain flips ranking; DramReuse barriers cap per-cluster savings."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: naive un-drained per-cluster candidate flips against silicon when prologue emits syncs.
    red_flip = ratchet.Pair(
        "naive_prologue_sync_flip",
        ratchet.Arm("baseline_ctrl", 102_886.0, 102_886.0),
        ratchet.Arm("prologue_syncs", 103_303.0, 102_589.0),
        noise=30.0,
    )
    assert red_flip.status() == ratchet.RankStatus.FLIPPED

    # GREEN: control_table_prologue_drain_us captures +17.85 us/L (+714 us across 40L) drain.
    drain_exposed = sl.control_table_prologue_drain_us(
        m, cluster_syncs=2, core_syncs=5, extra_dmas=7, published_in_dispatch=False, layers=40
    )
    drain_fused = sl.control_table_prologue_drain_us(
        m, cluster_syncs=2, core_syncs=5, extra_dmas=7, published_in_dispatch=True, layers=40
    )
    assert drain_exposed.per_layer_drain_us == pytest.approx(17.85, abs=0.05)
    assert drain_exposed.total_drain_us == pytest.approx(714.0, abs=1.0)
    assert drain_fused.total_drain_us == 0.0 and drain_fused.hidden_in_dispatch
    assert (
        sl.control_table_prologue_drain_us(iv.lo, layers=40).total_drain_us
        < drain_exposed.total_drain_us
        < sl.control_table_prologue_drain_us(iv.hi, layers=40).total_drain_us
    )

    # Per-cluster prefix ceiling under 8 DramReuse scatter barriers across 3 decode cells.
    ctrl_1792 = sl.per_cluster_prefix_ceiling_us(
        m,
        total_lockstep_us=79.3,
        main_bound_inter_skew_us=15.925,
        dram_reuse_scatter_barriers=8,
        per_cluster_enabled=False,
        layers=40,
        baseline_total_us=102_874.0,
    )
    fused_1792 = sl.per_cluster_prefix_ceiling_us(
        m,
        total_lockstep_us=79.3,
        main_bound_inter_skew_us=15.925,
        dram_reuse_scatter_barriers=8,
        per_cluster_enabled=True,
        layers=40,
        baseline_total_us=102_874.0,
    )
    prologue_1792 = sl.per_cluster_prefix_ceiling_us(
        m,
        total_lockstep_us=79.3,
        main_bound_inter_skew_us=15.925,
        dram_reuse_scatter_barriers=8,
        per_cluster_enabled=True,
        prologue_drain_us=drain_exposed.per_layer_drain_us,
        layers=40,
        baseline_total_us=102_874.0,
    )
    disjoint_1792 = sl.per_cluster_prefix_ceiling_us(
        m,
        total_lockstep_us=79.3,
        main_bound_inter_skew_us=15.925,
        dram_reuse_scatter_barriers=0,
        per_cluster_enabled=True,
        layers=40,
        baseline_total_us=102_874.0,
    )

    # Naive 0.5x lockstep (~1,586 us) overestimates realized savings (285 us) by >5x.
    assert fused_1792.naive_half_lockstep_us * 40.0 >= 1_500.0
    assert fused_1792.net_saving_total_us == pytest.approx(285.0, abs=1.0)
    assert fused_1792.dram_reuse_coupling_us == pytest.approx(8.80, abs=0.05)
    assert disjoint_1792.net_saving_total_us > fused_1792.net_saving_total_us + 300.0
    assert fused_1792.total_us == pytest.approx(102_589.0, abs=1.0)
    assert ctrl_1792.total_us == pytest.approx(102_874.0, abs=1.0)
    assert prologue_1792.total_us == pytest.approx(103_303.0, abs=1.0)
    assert fused_1792.total_us < ctrl_1792.total_us < prologue_1792.total_us

    fused_1536 = sl.per_cluster_prefix_ceiling_us(
        m,
        total_lockstep_us=68.0,
        main_bound_inter_skew_us=16.95,
        dram_reuse_scatter_barriers=8,
        per_cluster_enabled=True,
        layers=40,
        baseline_total_us=91_500.0,
    )
    assert fused_1536.net_saving_total_us == pytest.approx(326.0, abs=1.0)
    assert fused_1536.total_us == pytest.approx(91_174.0, abs=1.0)
    assert (
        sl.per_cluster_prefix_ceiling_us(
            iv.lo,
            total_lockstep_us=79.3,
            main_bound_inter_skew_us=15.925,
            dram_reuse_scatter_barriers=8,
            per_cluster_enabled=True,
            layers=40,
            baseline_total_us=102_874.0,
        ).total_us
        < fused_1792.total_us
        < sl.per_cluster_prefix_ceiling_us(
            iv.hi,
            total_lockstep_us=79.3,
            main_bound_inter_skew_us=15.925,
            dram_reuse_scatter_barriers=8,
            per_cluster_enabled=True,
            layers=40,
            baseline_total_us=102_874.0,
        ).total_us
    )

    for pair in (
        ratchet.Pair(
            "percluster_dispatch_fused_beats_ctrl",
            ratchet.Arm("dispatch_fused", 102_589.0, fused_1792.total_us),
            ratchet.Arm("ctrl", 102_874.0, ctrl_1792.total_us),
            noise=30.0,
        ),
        ratchet.Pair(
            "percluster_dispatch_fused_beats_prologue_syncs",
            ratchet.Arm("dispatch_fused", 102_589.0, fused_1792.total_us),
            ratchet.Arm("prologue_syncs", 103_303.0, prologue_1792.total_us),
            noise=30.0,
        ),
        ratchet.Pair(
            "ctrl_beats_prologue_syncs",
            ratchet.Arm("ctrl", 102_886.0, ctrl_1792.total_us),
            ratchet.Arm("prologue_syncs", 103_303.0, prologue_1792.total_us),
            noise=30.0,
        ),
    ):
        assert pair.status() == ratchet.RankStatus.OK
