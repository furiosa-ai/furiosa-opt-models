"""TDD RED->GREEN tests for Chunk-scaled TDMA fanout, half-chip pass, and sync/gather laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import routing_laws as rl
from furiosa_opt_scheduler.search.codegen.contraction import RoutingKind, widest_contraction
from tests.calibration import sync_laws as sl


def test_chunk_scaled_tdma_fanout_three_point_law_and_spread_chunk() -> None:
    """TDMA Replicated fanout scales 1x/2x/4x across 32/64/128-B chunks and caps at 128 B."""
    m = Machine()
    iv = m.interval_pair()

    assert rl.spread_chunk(4096) == 16
    assert rl.spread_chunk(5120) == 32
    assert rl.spread_chunk(12288) == 48
    assert rl.spread_chunk(14336) == 64

    f16 = rl.dm_to_dm_fanout_us(m, 524_288, 64, chunk_spread=16)
    f32_b64 = rl.dm_to_dm_fanout_us(m, 655_360, 64, chunk_spread=32)
    f32_b32 = rl.dm_to_dm_fanout_us(m, 655_360, 32, chunk_spread=32)
    f48_b8 = rl.dm_to_dm_fanout_us(m, 1_572_864, 8, chunk_spread=48)
    f64_b16 = rl.dm_to_dm_fanout_us(m, 1_835_008, 16, chunk_spread=64)
    f64_b32 = rl.dm_to_dm_fanout_us(m, 1_835_008, 32, chunk_spread=64)
    f128_b16 = rl.dm_to_dm_fanout_us(m, 1_835_008, 16, chunk_spread=128)

    # 3-point silicon calibration: 32 B (~24.85 GB/s), 64 B (~49.7 GB/s), 128 B (~99.4 GB/s).
    assert 1_320.0 <= f16 <= 1_410.0
    assert 810.0 <= f32_b64 <= 870.0
    assert f32_b32 == pytest.approx(f32_b64 / 2.0)
    assert 202.0 <= f48_b8 <= 220.0
    assert 280.0 <= f64_b16 <= 310.0
    assert 570.0 <= f64_b32 <= 615.0
    # Capped at 128-B full burst (chunk_spread=64).
    assert f128_b16 == pytest.approx(f64_b16)

    for act_b, blk, cs, mid in (
        (524_288, 64, 16, f16),
        (655_360, 64, 32, f32_b64),
        (1_835_008, 16, 64, f64_b16),
    ):
        assert (
            rl.dm_to_dm_fanout_us(iv.lo, act_b, blk, chunk_spread=cs)
            < mid
            < rl.dm_to_dm_fanout_us(iv.hi, act_b, blk, chunk_spread=cs)
        )


def test_half_chip_multipass_overhead_and_wide_contraction_selection() -> None:
    """Half-chip ~22 us/pass overhead calibrates In>4096 deltas and blocks quarter-chip split."""
    m = Machine()
    iv = m.interval_pair()

    # Width=5120, Inter=14336 (gate_up + down_proj) halved blocks vs full-chip baseline.
    gu_full = rl.contraction_routing_cost(m, 5120, 28672, 4, 64, 4, "Replicated")
    gu_half = rl.contraction_routing_cost(m, 5120, 28672, 4, 32, 8, "Replicated")
    gu_quarter = rl.contraction_routing_cost(m, 5120, 28672, 4, 16, 16, "Replicated")
    dn_full = rl.contraction_routing_cost(m, 14336, 5120, 8, 32, 2, "Replicated")
    dn_half = rl.contraction_routing_cost(m, 14336, 5120, 8, 16, 4, "Replicated")

    assert 1_150.0 <= gu_full.total_us <= 1_240.0
    assert 910.0 <= gu_half.total_us <= 980.0
    assert -280.0 <= (gu_half.total_us - gu_full.total_us) <= -215.0
    assert gu_half.total_us < gu_quarter.total_us
    assert 730.0 <= dn_full.total_us <= 810.0
    assert 525.0 <= dn_half.total_us <= 595.0
    assert -240.0 <= (dn_half.total_us - dn_full.total_us) <= -185.0

    # Combined 1-layer saving ~-466 us (never over-predicting -970 us).
    wide_delta = (gu_half.total_us - gu_full.total_us) + (dn_half.total_us - dn_full.total_us)
    assert -500.0 <= wide_delta <= -420.0

    # Width=4096, Inter=14336 (Ring gate_up + half-chip down_proj) ~-1,477 us saving.
    gu4_a = rl.contraction_routing_cost(m, 4096, 28672, 4, 64, 2, "Replicated")
    gu4_b = rl.contraction_routing_cost(m, 4096, 28672, 4, 64, 2, "Ring")
    dn4_a = rl.contraction_routing_cost(m, 14336, 4096, 16, 16, 1, "Replicated")
    dn4_b = rl.contraction_routing_cost(m, 14336, 4096, 16, 8, 2, "Replicated")
    narrow_delta = (gu4_b.total_us - gu4_a.total_us) + (dn4_b.total_us - dn4_a.total_us)
    assert -1_520.0 <= narrow_delta <= -1_390.0

    assert (
        rl.contraction_routing_cost(iv.lo, 5120, 28672, 4, 32, 8, "Replicated").total_us
        < gu_half.total_us
        < rl.contraction_routing_cost(iv.hi, 5120, 28672, 4, 32, 8, "Replicated").total_us
    )

    row_gu5 = widest_contraction(5120, 28672)
    row_dn5 = widest_contraction(14336, 5120)
    assert row_gu5 is not None and (row_gu5.parts, row_gu5.blocks, row_gu5.passes) == (4, 32, 8)
    assert row_gu5.routing == RoutingKind.Replicated
    assert row_dn5 is not None and (row_dn5.parts, row_dn5.blocks, row_dn5.passes) == (8, 16, 4)
    assert row_dn5.routing == RoutingKind.Replicated


def test_merge_pending_rolled_or_scatter_dram_reuse_penalty_red_to_green() -> None:
    """Merging pre-loop ClusterSync into limit>1 rolled loop or scatter incurs ~83 us penalty."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    safe_flat = sl.merge_pending_sync_penalty_us(
        m, loop_limit=1, has_scatter=False, merge_attempted=True, base_us=32_617.0
    )
    guarded = sl.merge_pending_sync_penalty_us(
        m, loop_limit=6, has_scatter=True, merge_attempted=False, base_us=32_617.0
    )
    regressed = sl.merge_pending_sync_penalty_us(
        m,
        loop_limit=6,
        has_scatter=True,
        merge_attempted=True,
        extra_dram_reuse=3,
        extra_page_updates=10,
        extra_reuse_dma_waits=308,
        base_us=32_617.0,
    )
    scatter_only = sl.merge_pending_sync_penalty_us(
        m, loop_limit=1, has_scatter=True, merge_attempted=True
    )

    assert safe_flat.safe and safe_flat.penalty_us == 0.0
    assert guarded.safe and guarded.penalty_us == 0.0
    assert not regressed.safe and 79.0 <= regressed.penalty_us <= 87.0
    assert not scatter_only.safe and scatter_only.penalty_us > 0.0
    assert (
        sl.merge_pending_sync_penalty_us(
            iv.lo,
            loop_limit=6,
            has_scatter=True,
            merge_attempted=True,
            extra_dram_reuse=3,
            extra_page_updates=10,
            extra_reuse_dma_waits=308,
        ).penalty_us
        < regressed.penalty_us
        < sl.merge_pending_sync_penalty_us(
            iv.hi,
            loop_limit=6,
            has_scatter=True,
            merge_attempted=True,
            extra_dram_reuse=3,
            extra_page_updates=10,
            extra_reuse_dma_waits=308,
        ).penalty_us
    )

    pair = ratchet.Pair(
        "merge_pending_guarded_beats_rolled_scatter",
        ratchet.Arm("guarded", 32_617.0, guarded.total_us),
        ratchet.Arm("merged_into_loop_scatter", 32_700.0, regressed.total_us),
        noise=5.0,
    )
    assert pair.status() == ratchet.RankStatus.OK


def test_small_inline_prefix_gather_saturated_prefill_vs_latency_decode() -> None:
    """Small (<=32) Inline prefix gathers sit off 4096-row prefill critical path, win on decode."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # 4096-row compute/PCIe-saturated prefill: 7 small gathers off critical path -> ~0 us delta.
    pf_base = sl.inline_prefix_gather_us(
        m,
        listed_gathers=7,
        inline_gathers=0,
        entries_per_pe=32,
        critical_path_us=146_473.0,
        aux_base_us=1_200.0,
    )
    pf_opt = sl.inline_prefix_gather_us(
        m,
        listed_gathers=0,
        inline_gathers=7,
        entries_per_pe=32,
        critical_path_us=146_473.0,
        aux_base_us=1_200.0,
    )
    assert pf_base.off_critical_path and pf_opt.off_critical_path
    assert pf_opt.exposed_saving_us == 0.0
    assert pf_opt.wall_us == pytest.approx(146_473.0)
    assert abs(pf_opt.wall_us - 146_479.0) <= 10.0

    # Latency-sensitive decode: 11 small gathers exposed on critical path -> ~56 us win.
    dec_base = sl.inline_prefix_gather_us(
        m,
        listed_gathers=11,
        inline_gathers=0,
        entries_per_pe=32,
        critical_path_us=0.0,
        aux_base_us=103_284.0,
    )
    dec_opt = sl.inline_prefix_gather_us(
        m,
        listed_gathers=0,
        inline_gathers=11,
        entries_per_pe=32,
        critical_path_us=0.0,
        aux_base_us=103_284.0,
    )
    assert not dec_opt.off_critical_path and dec_opt.inline_eligible
    assert 45.0 <= dec_opt.exposed_saving_us <= 70.0
    assert dec_opt.wall_us < dec_base.wall_us - 45.0
    assert (
        sl.inline_prefix_gather_us(
            iv.lo, listed_gathers=0, inline_gathers=11, entries_per_pe=32, aux_base_us=103_284.0
        ).wall_us
        < dec_opt.wall_us
        < sl.inline_prefix_gather_us(
            iv.hi, listed_gathers=0, inline_gathers=11, entries_per_pe=32, aux_base_us=103_284.0
        ).wall_us
    )

    # Large gathers (>32 entries/PE) are not eligible for Inline promotion.
    large = sl.inline_prefix_gather_us(
        m, listed_gathers=0, inline_gathers=7, entries_per_pe=64, aux_base_us=1_000.0
    )
    assert not large.inline_eligible and large.exposed_saving_us == 0.0

    pair = ratchet.Pair(
        "inline_prefix_gather_beats_listed_on_decode",
        ratchet.Arm("inline_prefix", 103_289.0, dec_opt.wall_us),
        ratchet.Arm("listed_prefix", 103_343.0, dec_base.wall_us),
        noise=5.0,
    )
    assert pair.status() == ratchet.RankStatus.OK
