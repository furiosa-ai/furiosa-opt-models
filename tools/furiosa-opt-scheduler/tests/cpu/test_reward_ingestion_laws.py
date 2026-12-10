"""TDD RED->GREEN unit tests for FIFO, VPU, shadow-cap, slab, WAR-alias, and mass-channel laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import fifo_laws as fl, laws, tile_laws as tl, vpu_laws as vl


def test_pcie_chunked_send_saturation_and_coalescing_red_to_green() -> None:
    """PCIe-out saturation gives zero Main-hoist return and flags 2-chunk coalescing regression."""
    m = Machine()
    # Prior naive law: assumes 2-chunk coalescing only saves syncs and hoisting Main saves 4 ms.
    naive_1chunk = 149_538.0
    naive_2chunk = naive_1chunk - 2_000.0
    red_pair = ratchet.Pair(
        "pcie4_chunk_coalesce_red",
        ratchet.Arm("1chunk", 149_538.0, naive_1chunk),
        ratchet.Arm("2chunk", 153_380.0, naive_2chunk),
        noise=200.0,
    )
    assert red_pair.status() == ratchet.RankStatus.FLIPPED

    one = fl.ChunkedSendLoop(1_046_528, 4, main_chunk_us=69.3, coalesce_chunks=1, layers=40)
    hoisted = fl.ChunkedSendLoop(1_046_528, 4, main_chunk_us=0.0, coalesce_chunks=1, layers=40)
    two = fl.ChunkedSendLoop(1_046_528, 4, main_chunk_us=69.3, coalesce_chunks=2, layers=40)
    c1, ch, c2 = one.evaluate(m), hoisted.evaluate(m), two.evaluate(m)

    assert c1.pcie_bound and ch.pcie_bound
    assert c1.loop_us == pytest.approx(11_136.5, rel=0.01)
    assert ch.loop_us == pytest.approx(c1.loop_us)
    assert c2.prologue_us > 0.0 and c2.total_us > c1.total_us
    assert (c2.total_us - c1.total_us) == pytest.approx(2_736.0, rel=0.02)

    two_measured = fl.ChunkedSendLoop(
        1_046_528, 4, main_chunk_us=69.3, coalesce_chunks=2, prologue_chunk_us=97.2, layers=40
    ).evaluate(m)
    assert (two_measured.total_us - c1.total_us) == pytest.approx(3_840.0, rel=0.01)

    green_pair = ratchet.Pair(
        "pcie4_chunk_coalesce_green",
        ratchet.Arm("1chunk", 149_538.0, 138_400.0 + c1.total_us),
        ratchet.Arm("2chunk", 153_380.0, 138_400.0 + c2.total_us),
        noise=200.0,
    )
    assert green_pair.status() == ratchet.RankStatus.OK


def test_single_gather_fifo_serialization_red_to_green() -> None:
    """Single DmaCommandGather FIFO rejects hoisting a non-urgent gather inside a saturated tail."""
    m = Machine()
    # Prior naive law: treated 31.1 us hoisted gather as hidden in 88 us Main-idle window.
    red_pair = ratchet.Pair(
        "gather_fifo_red",
        ratchet.Arm("ordered", 149_538.0, 149_538.0),
        ratchet.Arm("hoisted", 150_568.0, 148_200.0),
        noise=100.0,
    )
    assert red_pair.status() == ratchet.RankStatus.FLIPPED

    ordered = fl.GatherFifoWindow((31.1,), 35.7, 52.8, hoisted_us=0.0, layers=40, base_us=148_978.0)
    hoisted = fl.GatherFifoWindow(
        (31.1,), 35.7, 52.8, hoisted_us=31.1, layers=40, base_us=148_978.0
    )
    co, ch = ordered.evaluate(m), hoisted.evaluate(m)
    assert co.saturated and ch.saturated
    assert ch.hoist_delay_us == pytest.approx(40 * 31.1)
    assert co.total_us < ch.total_us
    green_pair = ratchet.Pair(
        "gather_fifo_green",
        ratchet.Arm("ordered", 149_538.0, co.total_us),
        ratchet.Arm("hoisted", 150_568.0, ch.total_us),
        noise=100.0,
    )
    assert green_pair.status() == ratchet.RankStatus.OK


def test_runtime_if_dma_drain_and_capability_flag() -> None:
    """Runtime-if drains in-flight DMA when capability flag is set and lifts cleanly when False."""
    m = Machine()
    drained = fl.RuntimeIfDrain(200.0, 40, if_branch_drains_dma=True, base_us=149_210.0).evaluate(m)
    lifted = fl.RuntimeIfDrain(200.0, 40, if_branch_drains_dma=False, base_us=149_210.0).evaluate(m)
    assert drained.drained and drained.drain_us == pytest.approx(440.0)
    assert drained.cancelled_overlap_us == pytest.approx(200.0)
    assert drained.total_us == pytest.approx(149_850.0)
    assert not lifted.drained and lifted.drain_us == 0.0 and lifted.total_us == 149_210.0


def test_row_tile_quantization_floor_and_static_cliff() -> None:
    """64-row tile quantization reproduces 5T->6T->7T floor and eliminates static 384-row cliff."""
    m = Machine()
    f1280 = tl.RowTileFloor(rows=1280).evaluate(m)
    f1408 = tl.RowTileFloor(rows=1408).evaluate(m)
    f1536 = tl.RowTileFloor(rows=1536).evaluate(m)
    f1664_floor = tl.RowTileFloor(rows=1664).evaluate(m)
    f1792_floor = tl.RowTileFloor(rows=1792).evaluate(m)

    assert f1280.tile_floor_us == pytest.approx(81_550.0)
    assert f1408.tile_floor_us == pytest.approx(88_260.0)
    assert f1536.tile_floor_us == pytest.approx(91_790.0)
    assert f1664_floor.tile_floor_us == pytest.approx(98_500.0)
    assert f1792_floor.tile_floor_us == pytest.approx(102_030.0)

    clean = tl.RowTileFloor(rows=1664, extra_pass_us=1_850.0, cliff_penalty_us=0.0).evaluate(m)
    cliff = tl.RowTileFloor(rows=1664, extra_pass_us=1_850.0, cliff_penalty_us=2_600.0).evaluate(m)
    assert clean.total_us < cliff.total_us
    assert (cliff.total_us - clean.total_us) == pytest.approx(2_600.0)


def test_shadow_split_tile_overflow_red_to_green() -> None:
    """Widening tile 0 past pre-PDMA shadow_budget_us delays PDMA launch and flips naive savings."""
    m = Machine()
    # Prior naive law: counted only eliminated second pass (-1.0 ms), ignoring 44 us shadow cap.
    red = ratchet.Pair(
        "shadow_red",
        ratchet.Arm("row384", 100_360.0, 100_360.0),
        ratchet.Arm("row448", 100_895.0, 99_360.0),
        noise=50.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    r384 = tl.ShadowSplitTile(42.0, 21.0, 44.0, 65.0, second_pass_overhead_us=2.0, layers=43)
    r448 = tl.ShadowSplitTile(56.0, 0.0, 44.0, 65.0, second_pass_overhead_us=2.0, layers=43)
    c384, c448 = r384.evaluate(m), r448.evaluate(m)
    assert not c384.overflows_shadow and c448.overflows_shadow
    assert c448.pre_pdma_delay_us == pytest.approx(43 * 12.0)
    assert c384.total_us < c448.total_us


def test_sub_broadcast01_slowdown_and_early_gather_cphold() -> None:
    """Broadcast01 fill on Sub is 2.6x slower than Main, plus +18.4 us/tile early-gather CP-hold."""
    m = Machine()
    ctrl = vl.SubBroadcast01Fill(0.2275, on_sub=False, tiles=1000, early_gather_tiles=0).evaluate(m)
    sub_bad = vl.SubBroadcast01Fill(
        0.2275, on_sub=True, tiles=1000, early_gather_tiles=106
    ).evaluate(m)
    assert sub_bad.fill_us == pytest.approx(ctrl.fill_us * 2.6)
    assert sub_bad.cp_hold_us == pytest.approx(106 * 18.4)
    assert (sub_bad.total_us - ctrl.total_us) == pytest.approx(2_314.4, rel=0.02)


def test_vpu_narrow_reduce_sto_trf_arbitration_and_tail_accounting() -> None:
    """VPU 4-lane narrow reduce floors near 700 us (never 19 us) and StoTrf adds +3.6 us/slab."""
    m = Machine()
    vpu = vl.VpuNarrowReduce(
        per_slice_vecs=10_938, reduce_passes=16, logic_chain_ops=3, setup_us_per_pass=6.95
    ).evaluate(m)
    assert vpu.alu_floor_us == pytest.approx(700.03, rel=0.01)
    assert vpu.total_us == pytest.approx(832.83, rel=0.01)

    arb_on = vl.StoTrfArbitration(16.0, concurrent_main_dm_read=True).evaluate(m)
    arb_off = vl.StoTrfArbitration(16.0, concurrent_main_dm_read=False).evaluate(m)
    assert arb_on.arbitration_us == pytest.approx(57.6)
    assert arb_off.arbitration_us == 0.0

    # Tail savings from eliminating HBM spill are ~610 us, not 1.2..1.8 ms, when VPU+aux are kept.
    sram_res = vl.TailHeadAccounting(
        2_310.0, vpu.total_us, 331.5, 421.0, sto_trf_slabs=16.0, hbm_spill_bytes=0
    ).evaluate(m)
    hbm_spill = vl.TailHeadAccounting(
        2_310.0, vpu.total_us, 331.5, 421.0, sto_trf_slabs=16.0, hbm_spill_bytes=357_000_000
    ).evaluate(m)
    assert sram_res.tail_us > 3_900.0
    assert (hbm_spill.tail_us - sram_res.tail_us) == pytest.approx(610.2, rel=0.02)


def test_collective_engine_tdma_vs_pdma_and_fine_tile_regression() -> None:
    """Stock TDMA collectives serialize with GEMM (+10.8 ms) and regress under 37-tile split."""
    m = Machine()
    tdma_mono = fl.CollectiveEngineOverlap(
        11_980.0, 11_810.0, engine=fl.CollectiveEngine.TDMA_SHARED_FIFO, tiles=1
    ).evaluate(m)
    tdma_37 = fl.CollectiveEngineOverlap(
        11_980.0,
        11_810.0,
        engine=fl.CollectiveEngine.TDMA_SHARED_FIFO,
        tiles=37,
        tile_prologue_us=32.0,
    ).evaluate(m)
    pdma = fl.CollectiveEngineOverlap(
        11_980.0,
        11_810.0,
        engine=fl.CollectiveEngine.PCIE_PDMA,
        tiles=10,
        tile_prologue_us=1_030.0,
    ).evaluate(m)
    assert not tdma_mono.overlapped and pdma.overlapped
    assert (tdma_37.wall_us - tdma_mono.wall_us) == pytest.approx(1_540.8, rel=0.01)
    assert (tdma_mono.wall_us - pdma.wall_us) == pytest.approx(10_726.0, rel=0.02)


def test_loop_war_alias_and_attention_mass_channel_and_dm_slab() -> None:
    """Producer-first avoids WAR aliasing; TU Ch=136 beats VE weight sum; 294 KiB slab cannot DB."""
    m = Machine()
    # 1) Loop WAR aliasing when drop precedes producer (+8.39 us/odd trip + 1.43 us Sub TRF fill).
    good_loop = tl.LoopWarAlias(
        16.94, 9.39, 19.58, trips=126, producer_before_drop=True, base_us=236.0
    ).evaluate(m)
    war_loop = tl.LoopWarAlias(
        16.94,
        8.39,
        19.58,
        trips=126,
        producer_before_drop=False,
        trf_fill_on_sub=True,
        base_us=236.0,
    ).evaluate(m)
    assert not good_loop.has_war_alias and war_loop.has_war_alias
    assert good_loop.even_trip_us == pytest.approx(36.52, abs=0.01)
    assert war_loop.war_penalty_us == pytest.approx(63 * 8.39)
    assert good_loop.total_us < war_loop.total_us

    # 2) 1-pass attention: Ch=136 extra TU mass (+1.06 us) beats Ch=128 + 2nd VE read (+8.9 us).
    tu_mass = tl.AttentionMassChoice(
        16.94, 17.15, 8.72, mode=tl.AttentionMassMode.TU_EXTRA_CHANNELS
    ).evaluate(m)
    ve_sum = tl.AttentionMassChoice(
        16.94, 17.15, 8.72, mode=tl.AttentionMassMode.VE_WEIGHT_SUM
    ).evaluate(m)
    assert tu_mass.sub_exposed_us == 0.0
    assert ve_sum.sub_exposed_us > 0.0
    assert tu_mass.trip_us == pytest.approx(36.53, abs=0.02)
    assert tu_mass.trip_us < ve_sum.trip_us

    # 3) Per-slice DM slab capacity (294 KiB > 256 KiB half-DM) & drop-before-store penalty.
    clean_b = tl.DmSlabBoundary(301_056, 23.5, 62.0, drop_slab_before_store=False, boundaries=6)
    drop_b = tl.DmSlabBoundary(301_056, 23.5, 62.0, drop_slab_before_store=True, boundaries=6)
    small_b = tl.DmSlabBoundary(262_144, 23.5, 62.0, drop_slab_before_store=True, boundaries=6)
    c_clean, c_drop, c_small = clean_b.evaluate(m), drop_b.evaluate(m), small_b.evaluate(m)
    assert not c_clean.can_double_buffer and c_small.can_double_buffer
    assert c_drop.shifted_store_us == pytest.approx(141.0)
    assert c_clean.total_us < c_drop.total_us
    assert c_small.shifted_store_us == 0.0

    # 4) Verify re-exports through machine.laws.
    assert laws.ChunkedSendLoop is fl.ChunkedSendLoop
    assert laws.VpuNarrowReduce is vl.VpuNarrowReduce
    assert laws.AttentionMassChoice is tl.AttentionMassChoice
