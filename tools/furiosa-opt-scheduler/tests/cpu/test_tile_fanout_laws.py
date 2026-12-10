"""Tests for blockwise MoE tile-height, switch fanout, DMA FIFO hoist, and rolled-loop laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import DeltaInterval, DifferentialCheck, LawStatus, Machine
from furiosa_opt_scheduler.machine import laws, moe_laws


def test_tile_uniform() -> None:
    """Under uniform routing with zero splits, halving tile height 32->16 cuts per-block DMA."""
    m = Machine()
    b16 = laws.BlockTile(16, 144, split_blocks=0, block_weight_bytes=2_970_000, base_us=125.4)
    b32 = laws.BlockTile(32, 144, split_blocks=0, block_weight_bytes=2_970_000, base_us=125.4)

    assert b16.total_blocks == b32.total_blocks == 144
    assert b16.weight_us(m) == pytest.approx(b32.weight_us(m))
    assert b16.tile_dma_us(m) < b32.tile_dma_us(m)
    assert b16.cost(m) < b32.cost(m)
    assert (b16.cost(m) - b32.cost(m)) == pytest.approx(-36.0, abs=1e-6)


def test_tile_skewed() -> None:
    """Under skewed routing, hot-expert splits re-gather FP8 weights and reverse the tile win."""
    m = Machine()
    b32_p = laws.BlockTile(32, 196, split_blocks=0, block_weight_bytes=1_572_864, layers=40)
    b16_p = laws.BlockTile(16, 196, split_blocks=53, block_weight_bytes=1_572_864, layers=40)
    b16_d = laws.BlockTile(16, 196, split_blocks=58, block_weight_bytes=1_572_864, layers=40)

    assert b16_p.total_blocks == 249 and b16_d.total_blocks == 254
    assert b16_p.weight_us(m) > b32_p.weight_us(m)
    delta_p = b16_p.cost(m) - b32_p.cost(m)
    delta_d = b16_d.cost(m) - b32_p.cost(m)
    assert 2_000.0 <= delta_p <= 2_400.0
    assert 2_400.0 <= delta_d <= 2_800.0

    dc = DifferentialCheck.from_abba(
        DeltaInterval(delta_p - 250.0, delta_p + 250.0),
        (28_890.0, 31_140.0, 31_140.0, 28_890.0),
    )
    assert dc.status == LawStatus.CONSISTENT


def test_tile_bounds() -> None:
    """BlockTile handles zero blocks/bytes cleanly and rejects invalid tile geometry."""
    m = Machine()
    empty = laws.BlockTile(16, 0, split_blocks=0, block_weight_bytes=0, base_us=10.0)
    assert empty.weight_us(m) == 0.0 and empty.tile_dma_us(m) == 0.0
    assert empty.cost(m) == pytest.approx(10.0)
    assert moe_laws.BlockTile is laws.BlockTile

    with pytest.raises(ValueError, match="nonnegative"):
        laws.BlockTile(0, 16)
    with pytest.raises(ValueError, match="nonnegative"):
        laws.BlockTile(16, -1)
    with pytest.raises(ValueError, match="nonnegative"):
        laws.BlockTile(16, 16, split_blocks=-1)


def test_fanout_doubling() -> None:
    """Broadcast1 slice1=16 doubles switch traffic vs slice1=8 at constant slice1*slice0=32."""
    m = Machine()
    s8_256 = laws.SwitchFanout(80, slice1=8, slice0=4, ops=16, base_us=90.8, trf_pad_us=4.2)
    s16_256 = laws.SwitchFanout(80, slice1=16, slice0=2, ops=16, base_us=90.8, trf_pad_us=0.0)
    s8_512 = laws.SwitchFanout(80, slice1=8, slice0=4, ops=32, base_us=162.7, trf_pad_us=8.4)
    s16_512 = laws.SwitchFanout(80, slice1=16, slice0=2, ops=32, base_us=162.7, trf_pad_us=0.0)

    assert s8_256.fanout_mult == 1.0 and s16_256.fanout_mult == 2.0
    delta_256 = s16_256.cost(m) - s8_256.cost(m)
    delta_512 = s16_512.cost(m) - s8_512.cost(m)
    assert delta_256 == pytest.approx(26.52, abs=1e-6)
    assert delta_512 == pytest.approx(53.04, abs=1e-6)

    dc = DifferentialCheck.from_abba(
        DeltaInterval(delta_256 - 2.0, delta_256 + 2.0),
        (110.506, 137.75, 137.75, 110.506),
    )
    assert dc.status == LawStatus.CONSISTENT


def test_fanout_bounds() -> None:
    """SwitchFanout clamps fanout_mult at 1.0 for slice1<=8 and validates positive slices."""
    m = Machine()
    narrow = laws.SwitchFanout(64, slice1=4, slice0=8, ops=0, base_us=5.0)
    assert narrow.fanout_mult == 1.0 and narrow.switch_us(m) == 0.0
    assert narrow.cost(m) == pytest.approx(5.0)

    with pytest.raises(ValueError, match="nonnegative"):
        laws.SwitchFanout(64, slice1=0)
    with pytest.raises(ValueError, match="nonnegative"):
        laws.SwitchFanout(-1, slice1=8)


def test_fifo_hoist() -> None:
    """In-order DmaEngine FIFO orders after-urgent < late-exposed < hoisted-before-urgent."""
    after_sto = laws.dma_consumer_priority_us(
        3.37, 5.13, 10.0, urgent_first=True, issue_delay_us=0.0
    )
    late_dma = laws.dma_consumer_priority_us(
        3.37, 5.13, 10.0, urgent_first=True, issue_delay_us=7.7
    )
    hoist_sto = laws.dma_consumer_priority_us(
        3.37, 5.13, 10.0, urgent_first=False, issue_delay_us=0.0
    )

    assert after_sto.wall_us < late_dma.wall_us < hoist_sto.wall_us
    assert after_sto.regression_us == 0.0
    assert late_dma.regression_us == pytest.approx(2.83, abs=1e-6)
    assert hoist_sto.regression_us == pytest.approx(5.13, abs=1e-6)

    dc_256 = DifferentialCheck.from_abba(
        DeltaInterval(4.5, 5.6), (110.506, 115.26, 115.26, 110.506)
    )
    dc_512 = DifferentialCheck.from_abba(
        DeltaInterval(9.5, 11.5), (202.149, 212.88, 212.88, 202.149)
    )
    assert dc_256.status == LawStatus.CONSISTENT and dc_512.status == LawStatus.CONSISTENT

    with pytest.raises(ValueError, match="nonnegative"):
        laws.dma_consumer_priority_us(3.37, 5.13, 10.0, issue_delay_us=-0.1)


def test_rolled_prefill() -> None:
    """Rolled 64-row loops add +9.50 ms/chunk back-edge drain on R=1024; 256-row cuts it 5x."""
    m = Machine()
    static_1k = laws.RolledLoop(1024, 1024, 1024, 360, compute_us=5000.0, base_us=377_080.0)
    chunk_256 = laws.RolledLoop(1024, 1024, 256, 360, compute_us=5000.0, base_us=377_080.0)
    chunk_64 = laws.RolledLoop(1024, 1024, 64, 360, compute_us=5000.0, base_us=377_080.0)

    assert static_1k.iters == 1 and chunk_256.iters == 4 and chunk_64.iters == 16
    assert static_1k.drain_us(m) == 0.0
    assert chunk_256.drain_us(m) == pytest.approx(1_900.8, abs=1e-6)
    assert chunk_64.drain_us(m) == pytest.approx(9_504.0, abs=1e-6)
    assert static_1k.cost(m) < chunk_256.cost(m) < chunk_64.cost(m)

    pf16 = laws.RolledLoop(1024, 1024, 64, 360, chunks=16)
    assert pf16.drain_us(m) == pytest.approx(16.0 * 9_504.0, abs=1e-6)

    dc = DifferentialCheck.from_abba(
        DeltaInterval(chunk_64.drain_us(m) - 500.0, chunk_64.drain_us(m) + 500.0),
        (382_080.0, 391_600.0, 391_600.0, 382_080.0),
    )
    assert dc.status == LawStatus.CONSISTENT


def test_rolled_decode() -> None:
    """Sparse decode runs 1 rolled iter with zero back-edge drain and rejects live > envelope."""
    m = Machine()
    r64 = laws.RolledLoop(1024, 1, 64, 360, compute_us=3392.0, base_us=30_268.0)
    r256 = laws.RolledLoop(1024, 1, 256, 360, compute_us=3392.0, base_us=30_268.0)
    r1024 = laws.RolledLoop(1024, 1, 1024, 360, compute_us=3392.0, base_us=30_268.0)

    assert r64.iters == r256.iters == r1024.iters == 1
    assert r64.drain_us(m) == r256.drain_us(m) == r1024.drain_us(m) == 0.0
    assert r64.cost(m) < r256.cost(m) < r1024.cost(m)

    zero = laws.RolledLoop(1024, 0, 64, 360, compute_us=3392.0)
    assert zero.iters == 0 and zero.active_compute_us() == 0.0 and zero.drain_us(m) == 0.0

    with pytest.raises(ValueError, match="live_rows"):
        laws.RolledLoop(256, 512, 64, 10)
    with pytest.raises(ValueError, match="nonnegative"):
        laws.RolledLoop(256, 16, 0, 10)


def test_interval_monotone() -> None:
    """BlockTile, SwitchFanout, and RolledLoop preserve lo <= nom <= hi under interval_pair."""
    m = Machine()
    iv = m.interval_pair()
    models = (
        laws.BlockTile(16, 196, split_blocks=53, block_weight_bytes=1_572_864, layers=40),
        laws.SwitchFanout(80, slice1=16, slice0=2, ops=16, base_us=90.8),
        laws.RolledLoop(1024, 1024, 64, 360, compute_us=5000.0, base_us=377_080.0),
    )
    for model in models:
        lo_v, nom_v, hi_v = model.cost(iv.lo), model.cost(m), model.cost(iv.hi)
        assert lo_v <= nom_v + 1e-12
        assert nom_v <= hi_v + 1e-12
