"""TDD RED->GREEN tests for Wave-9 source-occupancy, ring diameter, scatter cliff, and sync laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import collective_laws as cl, routing_laws as rl
from tests.calibration import sync_laws as sl


def test_tdma_fanout_source_slice_occupancy_and_non_decoder_ring_wins() -> None:
    """Low source-slice occupancy (64 slices) throttles TDMA fanout to ~14.3 GiB/s (~1,121 us)."""
    m = Machine(chips=1)
    iv = m.interval_pair()

    # 4-point TDMA Replicated fanout law preserving Waves 4-8 while fixing narrow In=1024.
    f64 = rl.dm_to_dm_fanout_us(m, 131_072, 128, chunk_spread=16, source_slices=64)
    f256 = rl.dm_to_dm_fanout_us(m, 524_288, 64, chunk_spread=16, source_slices=256)
    f160 = rl.dm_to_dm_fanout_us(m, 655_360, 64, chunk_spread=32, source_slices=160)
    f224 = rl.dm_to_dm_fanout_us(m, 1_835_008, 16, chunk_spread=64, source_slices=224)

    # RED check: naive full-chip occupancy (source_slices=256) under-predicts 1024->1024 (~675 us).
    naive_1024 = rl.dm_to_dm_fanout_us(m, 131_072, 128, chunk_spread=16, source_slices=256)
    assert naive_1024 < 700.0
    # GREEN check: source_slices=64 hits measured ~1,121 us while preserving Waves 4-8 exactly.
    assert 1_100.0 <= f64 <= 1_140.0
    assert 1_320.0 <= f256 <= 1_410.0
    assert 810.0 <= f160 <= 870.0
    assert 280.0 <= f224 <= 310.0
    assert (
        rl.dm_to_dm_fanout_us(iv.lo, 131_072, 128, chunk_spread=16, source_slices=64)
        < f64
        < rl.dm_to_dm_fanout_us(iv.hi, 131_072, 128, chunk_spread=16, source_slices=64)
    )

    # Post-Norm Encoder (4x 1024->1024) and Cross-Attn Encoder-Decoder (6x 1024->1024).
    p_rep = rl.contraction_routing_cost(m, 1024, 1024, 2, 128, 1, "Replicated")
    p_rng = rl.contraction_routing_cost(m, 1024, 1024, 2, 128, 1, "Ring")
    assert 1_100.0 <= p_rep.total_us <= 1_145.0
    assert 18.0 <= p_rng.total_us <= 26.0

    enc_ring = 800.14 + 4.0 * p_rng.total_us
    enc_repl = 800.14 + 4.0 * p_rep.total_us
    assert 875.0 <= enc_ring <= 900.0
    assert 5_240.0 <= enc_repl <= 5_330.0
    assert 5.80 <= enc_repl / enc_ring <= 6.10

    encdec_ring = 1_419.56 + 6.0 * p_rng.total_us
    encdec_repl = 1_419.56 + 6.0 * p_rep.total_us
    assert 1_535.0 <= encdec_ring <= 1_565.0
    assert 8_100.0 <= encdec_repl <= 8_200.0
    assert 5.15 <= encdec_repl / encdec_ring <= 5.35

    pair_enc = ratchet.Pair(
        "postnorm_encoder_ring_beats_replicated",
        ratchet.Arm("ring", 886.3, enc_ring),
        ratchet.Arm("replicated", 5_282.3, enc_repl),
        noise=15.0,
    )
    pair_encdec = ratchet.Pair(
        "cross_attn_encdec_ring_beats_replicated",
        ratchet.Arm("ring", 1_548.8, encdec_ring),
        ratchet.Arm("replicated", 8_146.8, encdec_repl),
        noise=20.0,
    )
    assert pair_enc.status() == ratchet.RankStatus.OK
    assert pair_encdec.status() == ratchet.RankStatus.OK


def test_custom_broadcast_ring_diameter_and_supergroup_primitives() -> None:
    """CustomBroadcast scales 6.46x with ring diameter (256 -> 32); super-group VAU amortizes."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    r256 = rl.custom_broadcast_ring_us(m, 256, 8, source_slices=8)
    r32 = rl.custom_broadcast_ring_us(m, 32, 8, source_slices=8, pre_copy_bytes=16_384)
    assert not r256.intra_pe_ring and r32.intra_pe_ring
    assert 2.90 <= r256.switch_us <= 3.05
    assert 0.44 <= r32.switch_us <= 0.48
    assert 6.20 <= r256.switch_us / r32.switch_us <= 6.70
    assert r32.total_us < r256.switch_us - 2.3
    assert (
        rl.custom_broadcast_ring_us(iv.lo, 256, 8).switch_us
        < r256.switch_us
        < rl.custom_broadcast_ring_us(iv.hi, 256, 8).switch_us
    )

    down_512 = cl.inter_slice_reduce_main_us(m, 8, active_slices=512, rows=8, base_mac_us=0.386)
    down_256 = cl.inter_slice_reduce_main_us(m, 16, active_slices=256, rows=8, base_mac_us=0.386)
    assert down_512.total_us == pytest.approx(0.87, abs=0.02)
    assert down_512.total_us < down_256.total_us - 0.50

    vau_batched = cl.batched_vau_swiglu_us(m, 64, 8, invocations=1)
    vau_unbatched = cl.batched_vau_swiglu_us(m, 64, 8, invocations=8)
    assert vau_batched == pytest.approx(0.957, abs=0.01)
    assert vau_unbatched / vau_batched >= 10.0

    xchg = cl.dm_xcluster_exchange_us(m, 131_072)
    assert xchg == pytest.approx(1.587, abs=0.01)
    assert (
        cl.dm_xcluster_exchange_us(iv.lo, 131_072)
        < xchg
        < cl.dm_xcluster_exchange_us(iv.hi, 131_072)
    )


def test_dma_scatter_sub128b_cliff_and_tu_overlap_ranking() -> None:
    """DmaCommandScatter suffers 32x cliff at 64-B; 128-B hides under TU to beat both 256-B/64-B."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    s256 = sl.dma_scatter_burst_cliff_us(m, 262_144, 256, overlap_tu_us=12.6)
    s128 = sl.dma_scatter_burst_cliff_us(m, 262_144, 128, overlap_tu_us=12.6)
    s64 = sl.dma_scatter_burst_cliff_us(m, 262_144, 64, overlap_tu_us=12.6)

    assert s256.scatter_us == pytest.approx(0.963, abs=0.02)
    assert s128.scatter_us == pytest.approx(8.533, abs=0.05)
    assert s64.scatter_us == pytest.approx(30.77, abs=0.10)
    assert 8.5 <= s128.cliff_ratio <= 9.2
    assert 31.0 <= s64.cliff_ratio <= 33.0
    assert s256.hidden_under_tu and s128.hidden_under_tu and not s64.hidden_under_tu
    assert s128.exposed_us == 0.0 and s64.exposed_us >= 17.5
    assert (
        sl.dma_scatter_burst_cliff_us(iv.lo, 262_144, 64).scatter_us
        < s64.scatter_us
        < sl.dma_scatter_burst_cliff_us(iv.hi, 262_144, 64).scatter_us
    )

    # Full-layer ranking: 128-B hidden + halved VAU < 256-B full VAU < 64-B burst cliff.
    t_128 = 1_976.63 + 32.0 * s128.exposed_us
    t_256 = 1_976.63 + 32.0 * (s256.exposed_us + 1.57)
    t_64 = 1_976.63 + 32.0 * (s64.exposed_us + 1.57)
    assert t_128 < t_256 < t_64
    assert (
        ratchet.Pair(
            "scatter_128b_hidden_beats_64b_cliff",
            ratchet.Arm("128b_hidden", 1_976.63, t_128),
            ratchet.Arm("64b_cliff", 2_639.10, t_64),
            noise=15.0,
        ).status()
        == ratchet.RankStatus.OK
    )


def test_source_order_cluster_sync_stall_and_linear_wave_offsets() -> None:
    """Interleaving gather collapses 14.24 us sync stall; wave_offsets scales 73 us/wave."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    stalled = sl.source_order_cluster_sync_stall_us(m, 14.25, 0.0, groups=26, base_us=2_026.83)
    hidden = sl.source_order_cluster_sync_stall_us(m, 14.25, 18.0, groups=26, base_us=2_026.83)
    assert not stalled.stall_hidden and hidden.stall_hidden
    assert stalled.stall_per_group_us == pytest.approx(14.25)
    assert stalled.total_stall_us == pytest.approx(370.50)
    assert stalled.total_us == pytest.approx(2_397.33)
    assert hidden.total_us == pytest.approx(2_026.83)
    assert (
        sl.source_order_cluster_sync_stall_us(iv.lo, 14.25, 0.0, groups=26).total_stall_us
        < stalled.total_stall_us
        < sl.source_order_cluster_sync_stall_us(iv.hi, 14.25, 0.0, groups=26).total_stall_us
    )

    bal = sl.wave_offsets_extract_us(
        m, 1, active_experts=256, per_expert_us=5.15, wave_compaction_us=66.3, fixed_base_us=518.93
    )
    uni = sl.wave_offsets_extract_us(
        m, 32, active_experts=8, per_expert_us=5.15, wave_compaction_us=66.3, fixed_base_us=518.93
    )
    assert bal.extract_us == pytest.approx(73.0)
    assert uni.extract_us == pytest.approx(2_336.0)
    assert bal.total_us == pytest.approx(1_976.63, abs=0.5)
    assert uni.total_us == pytest.approx(6_294.96, abs=0.5)
    assert (
        sl.wave_offsets_extract_us(iv.lo, 32, active_experts=8, fixed_base_us=518.93).total_us
        < uni.total_us
        < sl.wave_offsets_extract_us(iv.hi, 32, active_experts=8, fixed_base_us=518.93).total_us
    )
