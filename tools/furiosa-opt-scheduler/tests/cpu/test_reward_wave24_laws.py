"""RED->GREEN unit tests for calibrated FP8 DPE, switch, StoS fanout, TP2, and skew laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import (
    decode_skew_laws as dsl,
    dpe_rate_laws as drl,
    expert_dispatch_laws as edl,
)


def test_tp2_1hop_bf16_reduce_small_rmsnorm_and_fp8_paged_items_red_to_green() -> None:
    """1-hop BF16 DM reduce, SmallRmsNorm, C0Dp, and FP8-KV PagedItems beat windowed baselines."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: ignoring 1-hop BF16 DM reduce and FP8-KV PagedItems LUT misranks windowed decode.
    red = ratchet.Pair(
        "naive_windowed_vs_items_flip",
        ratchet.Arm("fused_small8_items_d1_8k7", 8_407.0, 24_000.0),
        ratchet.Arm("windowed_d1_8k7", 174_570.0, 18_000.0),
        noise=200.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: calibrated TP2 collectives, SmallRmsNorm, PagedItems decode, and Shared-KV prefill.
    d1_1k5 = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="decode", live_rows=1, context_len=1_536
    )
    d8_1k5 = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="decode", live_rows=8, context_len=1_536
    )
    d1_8k7 = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="decode", live_rows=1, context_len=8_704
    )
    d1_unfused = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="decode", live_rows=1, context_len=1_536, use_c0_dp_small=False
    )
    d1_win = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="decode", live_rows=1, context_len=1_536, use_paged_items_lut=False
    )
    d1_slow_ar = dsl.tp2_small_batch_collective_and_items_us(
        m,
        workload="decode",
        live_rows=1,
        context_len=1_536,
        use_1hop_bf16_reduce=False,
        use_small_rms_norm=False,
    )
    d32_8k7 = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="decode", live_rows=32, context_len=8_704
    )
    d64_8k7 = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="decode", live_rows=64, context_len=8_704
    )
    p_h0 = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="prefill", live_rows=1_024, context_len=0
    )
    p_h5k = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="prefill", live_rows=1_024, context_len=5_120
    )
    p_h5k_base = dsl.tp2_small_batch_collective_and_items_us(
        m, workload="prefill", live_rows=1_024, context_len=5_120, use_paged_items_lut=False
    )

    assert d1_1k5.chip_once_ar_us == pytest.approx(2.90, abs=0.05)
    assert d1_slow_ar.chip_once_ar_us == pytest.approx(23.60, abs=0.05)
    assert d1_1k5.rms_norm_2x_layer_us == pytest.approx(12.00, abs=0.05)
    assert d1_slow_ar.rms_norm_2x_layer_us == pytest.approx(90.00, abs=0.05)
    assert d1_1k5.ar_norm_layer_us == pytest.approx(23.60, abs=0.05)
    assert d1_1k5.uses_zero_cycle_lut and not d1_win.uses_zero_cycle_lut
    assert d1_1k5.total_us == pytest.approx(7_940.0, abs=10.0)
    assert d8_1k5.total_us == pytest.approx(8_384.0, abs=10.0)
    assert d1_8k7.total_us == pytest.approx(8_407.0, abs=10.0)
    assert d1_1k5.total_us < d1_unfused.total_us < d1_win.total_us
    assert d1_1k5.total_us < d1_slow_ar.total_us
    assert d32_8k7.total_us < d64_8k7.total_us
    assert p_h0.total_us == pytest.approx(75_092.0, abs=50.0)
    assert p_h5k.total_us == pytest.approx(149_504.0, abs=100.0)
    assert p_h5k.total_us < p_h5k_base.total_us
    assert (
        dsl.tp2_small_batch_collective_and_items_us(iv.lo, live_rows=1, context_len=1_536).total_us
        < d1_1k5.total_us
        < dsl.tp2_small_batch_collective_and_items_us(
            iv.hi, live_rows=1, context_len=1_536
        ).total_us
    )


def test_fp8_dpe_output_rate_trf_reuse_half_bank_and_slice0_ring_cliff_red_to_green() -> None:
    """FP8 DPE K_slice=32 50% cap, Kq=64 reuse<4 stall, <=32 KiB TRF bank, and slice0=64 cliff."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: ignoring K_slice=32 output-rate ceiling predicts K=32 matches K=64 peak throughput.
    red = ratchet.Pair(
        "naive_fp8_kslice32_flip",
        ratchet.Arm("k64_reuse4_40l", 17_309.0, 18_500.0),
        ratchet.Arm("k32_cap_40l", 41_717.0, 17_500.0),
        noise=200.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: FP8 DPE output rate, reuse stall, half-TRF co-residency, 256B gather, and PipeState.
    k32 = drl.fp8_dpe_rate_and_trf_bank_us(m, k_slice=32, rows=192, trf_reuse=4)
    k64_r2 = drl.fp8_dpe_rate_and_trf_bank_us(
        m, k_slice=64, rows=192, trf_reuse=2, trf_a_kib=48.0, use_pipe_state=False
    )
    k64_r4 = drl.fp8_dpe_rate_and_trf_bank_us(
        m, k_slice=64, rows=192, trf_reuse=4, trf_a_kib=24.0, trf_b_kib=24.0, use_pipe_state=True
    )
    k64_1l = drl.fp8_dpe_rate_and_trf_bank_us(
        m, k_slice=64, rows=192, trf_reuse=4, trf_a_kib=24.0, trf_b_kib=24.0, use_pipe_state=False
    )
    k128_dn = drl.fp8_dpe_rate_and_trf_bank_us(m, k_slice=128, rows=176, is_down_proj=True)
    land_64b = drl.fp8_dpe_rate_and_trf_bank_us(m, rows=192, land_burst_bytes=64)

    assert k32.eff_macs_per_slice_cycle == pytest.approx(256.0)
    assert k64_r4.eff_macs_per_slice_cycle == pytest.approx(512.0)
    assert k128_dn.eff_macs_per_slice_cycle == pytest.approx(512.0)
    assert k64_r4.half_trf_co_resident and not k64_r2.half_trf_co_resident
    assert k64_r4.exposed_trf_hold_us == 0.0
    assert k64_r2.exposed_trf_hold_us == pytest.approx(5.97, abs=0.05)
    assert k64_r4.land_gather_us == pytest.approx(8.86, abs=0.05)
    assert land_64b.land_gather_us == pytest.approx(24.00, abs=0.05)
    assert k64_r4.restore_us == pytest.approx(25.67, abs=0.05)
    assert k64_r4.total_us == pytest.approx(17_309.0, abs=10.0)
    assert k64_1l.total_us == pytest.approx(19_666.0, abs=10.0)
    assert k64_r4.total_us < k64_1l.total_us < k64_r2.total_us < k32.total_us

    # Bucket-free monotonic curve across four batch regimes.
    r16 = drl.fp8_dpe_rate_and_trf_bank_us(m, rows=16)
    r148 = drl.fp8_dpe_rate_and_trf_bank_us(m, rows=148)
    r384 = drl.fp8_dpe_rate_and_trf_bank_us(m, rows=384)
    assert r16.total_us < r148.total_us < k64_r4.total_us < r384.total_us

    # SwitchConfig slice0=64 59 cy/flit cliff vs slice0=1.
    sw_96k = drl.switch_slice0_ring_hop_us(m, 98_304, slice0=64)
    sw_64_r384 = drl.switch_slice0_ring_hop_us(m, 26_976, slice0=64)
    sw_1_r384 = drl.switch_slice0_ring_hop_us(m, 25_344, slice0=1)
    assert sw_96k.high_ring_hop_cliff and not sw_96k.commit_prefix_truncates
    assert sw_96k.switch_us == pytest.approx(180.80, abs=0.5)
    assert sw_64_r384.switch_us == pytest.approx(49.63, abs=0.5)
    assert not sw_1_r384.high_ring_hop_cliff
    assert sw_1_r384.switch_us < 4.0 and sw_1_r384.switch_us * 12.0 < sw_64_r384.switch_us
    assert (
        drl.fp8_dpe_rate_and_trf_bank_us(iv.lo, rows=192).total_us
        < k64_r4.total_us
        < drl.fp8_dpe_rate_and_trf_bank_us(iv.hi, rows=192).total_us
    )


def test_stos_fanout_rowgroup_breakeven_and_single_expert_dispatch_red_to_green() -> None:
    """L20 StoS fanout cliff, L21 ReadRowGroups=2 B1 break-even, and L22 single-expert floor."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: pricing 32-64x on-chip StoS fanout at ~1 us flips HBM multicast vs StoS ranking.
    red_l20 = ratchet.Pair(
        "naive_stos_fanout_flip",
        ratchet.Arm("hbm_multicast_1280b", 4.85, 4.85),
        ratchet.Arm("stos_fanout_32x", 19.28, 1.00),
        noise=0.5,
    )
    assert red_l20.status() == ratchet.RankStatus.FLIPPED

    # GREEN L20: 1,280-B HBM multicast (4.85 us/E) beats 32x StoS fanout (19.28 us/E) by 4.0x.
    hbm_b16 = drl.stos_fanout_vs_hbm_multicast_us(
        m, fanout=32, src_slices=32, live_rows=16, active_experts=38, use_hbm_multicast=True
    )
    stos_b16 = drl.stos_fanout_vs_hbm_multicast_us(
        m, fanout=32, src_slices=32, live_rows=16, active_experts=38, use_hbm_multicast=False
    )
    assert hbm_b16.prefer_hbm_multicast
    assert hbm_b16.selected_expert_us == pytest.approx(4.85, abs=0.05)
    assert stos_b16.selected_expert_us == pytest.approx(19.28, abs=0.05)
    assert hbm_b16.total_us < stos_b16.total_us

    # GREEN L21: ReadRowGroups=2 hurts B1 (live<=8) and wins 2.15x at B128 (live>8).
    rg1_b1 = edl.row_group_weight_duplication_us(m, read_row_groups=1, live_rows=1)
    rg2_b1 = edl.row_group_weight_duplication_us(m, read_row_groups=2, live_rows=1)
    rg1_b128 = edl.row_group_weight_duplication_us(m, read_row_groups=1, live_rows=128)
    rg2_b128 = edl.row_group_weight_duplication_us(m, read_row_groups=2, live_rows=128)
    assert not rg2_b1.prefer_multi_row_group and rg2_b128.prefer_multi_row_group
    assert rg1_b1.total_us < rg2_b1.total_us
    assert rg2_b128.site_us == pytest.approx(61.30, abs=0.1)
    assert rg2_b128.site_us < rg1_b128.site_us

    # GREEN L22 + Shared-TRF: kept_dm beats c0_pair, compacted_c0 beats dense_r512, SG beats to_spm.
    kept = edl.single_expert_dispatch_vs_supergroup_us(
        m, mode="single_expert_kept_dm", active_experts=119, live_rows=128, shared_trf_qsa=True
    )
    c0_pair = edl.single_expert_dispatch_vs_supergroup_us(
        m, mode="single_expert_c0_pair", active_experts=119, live_rows=128, shared_trf_qsa=False
    )
    compacted = edl.single_expert_dispatch_vs_supergroup_us(
        m, mode="compacted_c0_wave", active_experts=128, live_rows=1_024
    )
    dense = edl.single_expert_dispatch_vs_supergroup_us(
        m, mode="dense_r512_base", active_experts=128, live_rows=1_024
    )
    sg = edl.single_expert_dispatch_vs_supergroup_us(
        m, mode="stacked_supergroup", active_experts=119, live_rows=128
    )
    assert kept.avoid_c0_pair_split
    assert sg.per_expert_us < kept.per_expert_us < c0_pair.per_expert_us
    assert kept.total_us < c0_pair.total_us
    assert compacted.total_us * 3.0 < dense.total_us
    assert kept.qsa_layer_us == pytest.approx(135.52, abs=0.1)
    assert c0_pair.qsa_layer_us == pytest.approx(849.14, abs=0.1)
    assert (
        edl.single_expert_dispatch_vs_supergroup_us(iv.lo, mode="single_expert_kept_dm").total_us
        < kept.total_us
        < edl.single_expert_dispatch_vs_supergroup_us(iv.hi, mode="single_expert_kept_dm").total_us
    )


def test_fixed_schedule_gather_drain_splitk_8x_stos_and_passes2_invariance_red_to_green() -> None:
    """Refutes Sub::StoVrf -> Main gather drain, WinQuad4 Split-K, 8x StoS, Passes==2 invariance."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: recommending post-softmax deferred load_packed flips B128@4k under order_source_graph.
    red = ratchet.Pair(
        "naive_deferred_gather_flip",
        ratchet.Arm("pre_attend_gather", 69_116.55, 72_500.0),
        ratchet.Arm("post_softmax_deferred", 71_656.22, 68_000.0),
        noise=100.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN Law 1: zero Sub::StoVrf still stalls Main lse 41.51 us (N=16) / 21.52 us (WinQuad4).
    pre_n16 = dsl.fixed_schedule_gather_drain_and_splitk_us(
        m,
        gather_plus_bias_us=61.41,
        qk_softmax_prefix_us=20.30,
        sub_stovrf_present=False,
        defer_load_packed=False,
        live_rows=128,
        rest_windows=7,
    )
    pre_n16_with_sub = dsl.fixed_schedule_gather_drain_and_splitk_us(
        m,
        gather_plus_bias_us=61.41,
        qk_softmax_prefix_us=20.30,
        sub_stovrf_present=True,
        defer_load_packed=False,
        live_rows=128,
        rest_windows=7,
    )
    def_n16 = dsl.fixed_schedule_gather_drain_and_splitk_us(
        m,
        gather_plus_bias_us=61.41,
        qk_softmax_prefix_us=20.30,
        sub_stovrf_present=False,
        defer_load_packed=True,
        live_rows=128,
        rest_windows=7,
    )
    wq4_span = dsl.fixed_schedule_gather_drain_and_splitk_us(
        m,
        gather_plus_bias_us=29.87,
        qk_softmax_prefix_us=8.75,
        sub_stovrf_present=False,
        live_rows=8,
        rest_windows=63,
        win_slot=4,
    )
    serial_32k = dsl.fixed_schedule_gather_drain_and_splitk_us(
        m, live_rows=8, rest_windows=63, win_slot=1
    )

    assert pre_n16.lse_total_us == pytest.approx(41.51, abs=0.05)
    assert pre_n16_with_sub.lse_total_us == pytest.approx(pre_n16.lse_total_us, abs=1e-9)
    assert wq4_span.lse_total_us == pytest.approx(21.52, abs=0.05)
    assert pre_n16.defer_load_packed_harmful
    assert pre_n16.tile_us < def_n16.tile_us
    assert pre_n16.total_us < def_n16.total_us
    # GREEN Law 2: WinQuad=4 Split-K cuts B8@32k 2.01x (65.33 -> 32.47 ms, 42.6 -> 14.2 us/win).
    assert wq4_span.kv_us_per_win == pytest.approx(14.20, abs=0.05)
    assert serial_32k.kv_us_per_win == pytest.approx(42.60, abs=0.05)
    assert wq4_span.total_us == pytest.approx(32_466.71, abs=50.0)
    assert wq4_span.total_us * 2.0 < serial_32k.total_us

    # GREEN Laws 3a, 3b, 4: direct P#32 beats 8x StoS, 4352B beats 2176B, Passes==2 invariant.
    dir_p32 = dsl.broadcast_stos_8x_and_passes2_invariance_us(
        m, in_dm_mode="direct_p32", swiglu_slice_bytes=4_352, passes=2, live_rows=1
    )
    dir_p32_reord = dsl.broadcast_stos_8x_and_passes2_invariance_us(
        m,
        in_dm_mode="direct_p32",
        swiglu_slice_bytes=4_352,
        passes=2,
        reorder_store_half_before_slab1=True,
        live_rows=1,
    )
    p4_reord = dsl.broadcast_stos_8x_and_passes2_invariance_us(
        m, passes=4, reorder_store_half_before_slab1=True
    )
    stos_8x = dsl.broadcast_stos_8x_and_passes2_invariance_us(
        m, in_dm_mode="stos_32_to_256_8x", swiglu_slice_bytes=2_176, passes=2, live_rows=1
    )
    assert dir_p32.in_dm_linear_us == pytest.approx(2.28, abs=0.05)
    assert stos_8x.in_dm_linear_us == pytest.approx(27.26, abs=0.05)
    assert dir_p32.swiglu_aligned_256b and not stos_8x.swiglu_aligned_256b
    assert dir_p32.swiglu_store_us == pytest.approx(6.00, abs=0.05)
    assert stos_8x.swiglu_store_us == pytest.approx(17.47, abs=0.05)
    assert dir_p32.step_64l_us < stos_8x.step_64l_us
    assert dir_p32.passes2_tdma_invariant and dir_p32_reord.passes2_reorder_delta_us == 0.0
    assert dir_p32.r1024_layer_us == pytest.approx(dir_p32_reord.r1024_layer_us, abs=1e-9)
    assert not p4_reord.passes2_tdma_invariant and p4_reord.passes2_reorder_delta_us < 0.0
    assert (
        dsl.broadcast_stos_8x_and_passes2_invariance_us(iv.lo, in_dm_mode="direct_p32").step_64l_us
        < dir_p32.step_64l_us
        < dsl.broadcast_stos_8x_and_passes2_invariance_us(
            iv.hi, in_dm_mode="direct_p32"
        ).step_64l_us
    )


def test_prefix_tier_theorem_84pct_skew_and_dual_switch_ep4_vs_2xtp2_red_to_green() -> None:
    """Prefix-Tier Theorem 2*sum(q_{8k})>=sum(q_{4j}), 84% skew, and dual-switch EP4 bisection."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: pricing EP4 with uniform 0%-skew counts falsely predicts EP4 beats TP4 on decode.
    red = ratchet.Pair(
        "naive_uniform_ep4_flip",
        ratchet.Arm("tp4_e8_k16", 17_840.0, 17_840.0),
        ratchet.Arm("ep4_e4_strided", 29_700.0, 17_309.0),
        noise=200.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: Prefix-Tier Theorem holds for every non-increasing histogram (excess >= 0).
    uniform_h = [64] * 64
    skewed_h = [3_432] + [max(1, 3_432 // (i + 2)) for i in range(63)]
    u_cost = edl.prefix_tier_and_ep4_skew_us(
        m, sharding="ep4_e4", ep_placement="uniform", histogram=uniform_h
    )
    sk_cost = edl.prefix_tier_and_ep4_skew_us(
        m, sharding="ep4_e4", ep_placement="strided", histogram=skewed_h
    )
    assert u_cost.ep4_vs_tp4_tier_excess == 0
    assert sk_cost.ep4_vs_tp4_tier_excess > 0

    # GREEN 4D decode: TP4 E8 (K=16) beats EP4 E4 (K=8) even under LPT, strided, and contiguous.
    tp4_4d = edl.prefix_tier_and_ep4_skew_us(m, sharding="tp4_e8", regime="decode_4d")
    ep4_lpt = edl.prefix_tier_and_ep4_skew_us(
        m, sharding="ep4_e4", regime="decode_4d", ep_placement="lpt_balanced"
    )
    ep4_str = edl.prefix_tier_and_ep4_skew_us(
        m, sharding="ep4_e4", regime="decode_4d", ep_placement="strided"
    )
    ep4_ctg = edl.prefix_tier_and_ep4_skew_us(
        m, sharding="ep4_e4", regime="decode_4d", ep_placement="contiguous"
    )
    assert tp4_4d.prefix_tiers_k == 16 and ep4_str.prefix_tiers_k == 8
    assert ep4_str.skew_factor == pytest.approx(1.485, abs=1e-4)
    assert ep4_ctg.skew_factor == pytest.approx(1.571, abs=1e-4)
    assert tp4_4d.total_us < ep4_lpt.total_us < ep4_str.total_us < ep4_ctg.total_us

    # GREEN 4P prefill: 2xTP2 RowW=512 DHeldHalf < 2xTP2 RowW=256 << dual-switch EP4 (+14.58 ms).
    tp2_w512 = edl.prefix_tier_and_ep4_skew_us(m, sharding="tp2x2_e4_w512", regime="prefill_4p")
    tp2_w256 = edl.prefix_tier_and_ep4_skew_us(m, sharding="tp2x2_e4_w256", regime="prefill_4p")
    ep4_4p_str = edl.prefix_tier_and_ep4_skew_us(
        m, sharding="ep4_e4", regime="prefill_4p", ep_placement="strided", dual_switch_pcie=True
    )
    assert tp2_w512.prefix_tiers_k == 32
    assert tp2_w512.pcie_bisection_us == 0.0 and tp2_w256.pcie_bisection_us == 0.0
    assert ep4_4p_str.pcie_bisection_us == pytest.approx(14_580.0, abs=1.0)
    assert tp2_w512.total_us == pytest.approx(37_490.0, abs=10.0)
    assert tp2_w256.total_us == pytest.approx(40_280.0, abs=10.0)
    assert tp2_w512.total_us < tp2_w256.total_us < ep4_4p_str.total_us
    assert (
        edl.prefix_tier_and_ep4_skew_us(
            iv.lo, sharding="ep4_e4", regime="prefill_4p", ep_placement="strided"
        ).total_us
        < ep4_4p_str.total_us
        < edl.prefix_tier_and_ep4_skew_us(
            iv.hi, sharding="ep4_e4", regime="prefill_4p", ep_placement="strided"
        ).total_us
    )
