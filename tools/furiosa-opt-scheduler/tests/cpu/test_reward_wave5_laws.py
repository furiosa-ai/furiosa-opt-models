"""TDD RED->GREEN tests for multi-chip broadcast drain, cluster lockstep, and dispatch laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.ir.rlir import audit_rlir, load_rlir, resolve_trip_weights
from furiosa_opt_scheduler.machine import dispatch_laws as dl


def test_broadcast4_tdma_drains_inflight_pdma_red_to_green() -> None:
    """Issuing Broadcast TDMA right after Broadcast PDMA drains PDMA and flips naive overlap."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    pdma_us = dl.broadcast4_pdma_us(m, 3_145_728)
    tdma_us = dl.broadcast4_tdma_us(m, 1_572_864)
    assert 120.0 <= pdma_us <= 123.5
    assert 43.0 <= tdma_us <= 45.8
    assert (
        dl.broadcast4_pdma_us(iv.lo, 3_145_728) < pdma_us < dl.broadcast4_pdma_us(iv.hi, 3_145_728)
    )
    assert (
        dl.broadcast4_tdma_us(iv.lo, 1_572_864) < tdma_us < dl.broadcast4_tdma_us(iv.hi, 1_572_864)
    )

    red = ratchet.Pair(
        "early_tdma_naive_flip",
        ratchet.Arm("ctrl_order", 102_934.0, 102_934.0),
        ratchet.Arm("early_tdma", 105_698.0, 101_024.0),
        noise=50.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    ctrl = dl.broadcast4_tdma_drain_order_us(
        m, 3_145_728, 2_359_296, 58.0, tdma_before_local=False, layers=40, base_us=95_437.6
    )
    early = dl.broadcast4_tdma_drain_order_us(
        m, 3_145_728, 2_359_296, 58.0, tdma_before_local=True, layers=40, base_us=95_437.6
    )
    assert not ctrl.drained and early.drained
    assert early.drain_penalty_us == pytest.approx(58.0)
    assert early.total_us - ctrl.total_us == pytest.approx(2_320.0)
    green = ratchet.Pair(
        "early_tdma_green",
        ratchet.Arm("ctrl_order", 102_934.0, ctrl.total_us),
        ratchet.Arm("early_tdma", 105_698.0, early.total_us),
        noise=50.0,
    )
    assert green.status() == ratchet.RankStatus.OK


def test_pipelined_pdma_tdma_bubble_and_collective_branch_lowering() -> None:
    """Intervening TDMA creates a p=1 PCIe bubble; branch WAW sync and 0-trip loops add cost."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    clean = dl.pipelined_pdma_tdma_bubble_us(m, 170.7, 62.45, 156.7, layers=43, base_us=93_345.55)
    bub = dl.pipelined_pdma_tdma_bubble_us(
        m, 170.7, 62.45, 156.7, intervening_tdma_us=25.35, layers=43, base_us=93_345.55
    )
    post = dl.pipelined_pdma_tdma_bubble_us(
        m, 170.7, 62.45, 152.67, post_serial_tdma_us=41.95, layers=43, base_us=81_455.55
    )
    assert not clean.has_bubble and bub.has_bubble
    assert 480.0 <= bub.total_us - clean.total_us <= 500.0
    assert post.wall_layer_us > clean.wall_layer_us + 40.0
    assert (
        dl.pipelined_pdma_tdma_bubble_us(
            iv.lo, 170.7, 62.45, 156.7, intervening_tdma_us=25.35
        ).total_us
        < bub.wall_layer_us
        < dl.pipelined_pdma_tdma_bubble_us(
            iv.hi, 170.7, 62.45, 156.7, intervening_tdma_us=25.35
        ).total_us
    )

    c0 = dl.collective_branch_lowering_us(m, layers=40, base_us=102_934.0)
    c1 = dl.collective_branch_lowering_us(
        m,
        zero_trip_bcast_loops=1,
        overlapping_bcast_branches=1,
        fine_tile_splits=1,
        layers=40,
        base_us=102_934.0,
    )
    assert 440.0 <= c1 - c0 <= 470.0


def test_cluster_prefix_lockstep_padding_vs_per_cluster_capability() -> None:
    """Scalar commit_prefix locks +79.3 us/L (+3.25 ms / 41L) unless repacked and per-cluster."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    loads = (42.925, *(31.59642857 for _ in range(7)))
    locked = dl.cluster_prefix_lockstep_us(
        m,
        loads,
        per_cluster_prefix=False,
        repacked_groups=False,
        fixed_main_us=138.50,
        idle_us=33.28,
        layers=41,
    )
    repack_only = dl.cluster_prefix_lockstep_us(
        m,
        loads,
        per_cluster_prefix=False,
        repacked_groups=True,
        fixed_main_us=138.50,
        idle_us=33.28,
        layers=41,
    )
    unlocked = dl.cluster_prefix_lockstep_us(
        m,
        loads,
        per_cluster_prefix=True,
        repacked_groups=True,
        fixed_main_us=138.50,
        idle_us=33.28,
        layers=41,
    )
    assert locked.locked_by_scalar_prefix and repack_only.locked_by_scalar_prefix
    assert not unlocked.locked_by_scalar_prefix
    assert locked.lockstep_pad_us == pytest.approx(79.3, abs=0.05)
    assert locked.total_us - unlocked.total_us == pytest.approx(3_251.3, abs=2.0)
    assert locked.total_us / 41.0 == pytest.approx(515.18, abs=0.05)
    assert (
        dl.cluster_prefix_lockstep_us(iv.lo, loads, fixed_main_us=138.50, idle_us=33.28).total_us
        < locked.total_us / 41.0
        < dl.cluster_prefix_lockstep_us(iv.hi, loads, fixed_main_us=138.50, idle_us=33.28).total_us
    )
    with pytest.raises(ValueError, match="non-empty"):
        dl.cluster_prefix_lockstep_us(m, ())


def test_cluster_broadcast_hbm3_and_unpacked_fp8_expert_laws() -> None:
    """2-cluster broadcast doubles chip HBM3 reads; single-row unpacked FP8 hits ~72.4 us/expert."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    q_us = dl.cluster_broadcast_hbm_read_us(m, 31_457_280, 2, aligned_256b=True, static_us=26.20)
    gu_us = dl.cluster_broadcast_hbm_read_us(m, 6_553_600, 2, aligned_256b=True, static_us=5.67)
    dn_us = dl.cluster_broadcast_hbm_read_us(m, 3_276_800, 2, aligned_256b=True, static_us=2.84)
    tot_aligned = 2.0 * q_us + gu_us + dn_us
    assert 115.0 <= tot_aligned <= 118.5
    assert tot_aligned / 60.91 >= 1.90
    q_unaligned = dl.cluster_broadcast_hbm_read_us(m, 31_457_280, 2, aligned_256b=False)
    assert q_unaligned > q_us * 1.60
    assert (
        dl.cluster_broadcast_hbm_read_us(iv.lo, 31_457_280, 2)
        < q_us
        < dl.cluster_broadcast_hbm_read_us(iv.hi, 31_457_280, 2)
    )

    unpacked = dl.unpacked_fp8_block_expert_us(
        m, 2560, 640, active_experts=10, rows_per_expert=1, packed=False, per_expert_bytes=4_960_000
    )
    packed = dl.unpacked_fp8_block_expert_us(
        m, 2560, 640, active_experts=10, rows_per_expert=4, packed=True, per_expert_bytes=4_960_000
    )
    assert unpacked.tile_steps == 60
    assert 72.0 <= unpacked.per_expert_us <= 75.5
    assert unpacked.hbm_amplification >= 8.5
    assert packed.loop_overhead_us == 0.0 and packed.total_us < unpacked.total_us * 0.15
    assert (
        dl.unpacked_fp8_block_expert_us(iv.lo, 2560, 640, per_expert_bytes=4_960_000).per_expert_us
        < unpacked.per_expert_us
        < dl.unpacked_fp8_block_expert_us(
            iv.hi, 2560, 640, per_expert_bytes=4_960_000
        ).per_expert_us
    )


def test_dynamic_loop_tospm_law_and_nested_rlir_trip_propagation() -> None:
    """Dynamic CP to_spm loops price ~3.7 us/iter and multiply nested static*dynamic RLIR trips."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    lp = dl.dynamic_loop_tospm_us(m, 128, 128)
    assert lp.iterations == 16_384
    assert 60_500.0 <= lp.total_us <= 60_750.0
    assert (
        dl.dynamic_loop_tospm_us(iv.lo, 128, 128).total_us
        < lp.total_us
        < dl.dynamic_loop_tospm_us(iv.hi, 128, 128).total_us
    )

    raw = {
        "schema": "rlir-structure/v3",
        "commands": [
            {
                "path": "root/0",
                "kind": "loop",
                "context": "control",
                "trips": {"limit": 128, "dynamic": None},
                "detail": "LoopInterface { limit: 128, dynamic_limit: None }",
            },
            {
                "path": "root/0/1",
                "kind": "loop",
                "context": "control",
                "trips": {"limit": 128, "dynamic": 7},
                "detail": "LoopInterface { limit: 128, dynamic_limit: Some(T7) }",
            },
            {
                "path": "root/0/1/2",
                "kind": "CoreImpCmd",
                "context": "core",
                "begin": 0,
                "end": 100,
                "detail": "to_spm scalar extent sync",
            },
        ],
    }
    g = load_rlir(raw)
    res = resolve_trip_weights(g, trip_counts={"root/0/1": 128})
    assert res.weights["root/0/1/2"] == pytest.approx(16_384.0)
    aud = audit_rlir(g, m, trip_counts={"root/0/1": 128})
    assert aud.schedule_us == pytest.approx(60_620.8, rel=1e-3)
