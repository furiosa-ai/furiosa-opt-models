"""Unit, property, and regression tests for engine placement, micro-arch, and residency laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.ir.program import AxisCut, ShapeTemplate, Space
from furiosa_opt_scheduler.machine import Machine, laws
from furiosa_opt_scheduler.search.space import translayout


def test_switch_fabric_parity_vs_local_to_trf_and_counted_sto_trf() -> None:
    """Switch-bound ops run at Main/Sub parity; local ToTrf is 3x faster on Main; StoTrf Sub."""
    m = Machine()
    for op in (
        laws.TransferOp.BROADCAST1,
        laws.TransferOp.INTER_TRANSPOSE,
        laws.TransferOp.CUSTOM_BROADCAST,
    ):
        assert laws.is_switch_bound_transfer(op)
        main_c = laws.transfer_engine_us(m, op, 6.17, engine=laws.TransferEngine.MAIN)
        sub_c = laws.transfer_engine_us(m, op, 6.17, engine=laws.TransferEngine.SUB)
        assert main_c.switch_bound and sub_c.switch_bound
        assert sub_c.latency_us == pytest.approx(main_c.latency_us)

    assert not laws.is_switch_bound_transfer(laws.TransferOp.LOCAL_TO_TRF)
    loc_m = laws.transfer_engine_us(
        m, laws.TransferOp.LOCAL_TO_TRF, 1.5, engine=laws.TransferEngine.MAIN
    )
    loc_s = laws.transfer_engine_us(
        m, laws.TransferOp.LOCAL_TO_TRF, 1.5, engine=laws.TransferEngine.SUB
    )
    assert not loc_m.switch_bound
    assert loc_s.latency_us == pytest.approx(3.0 * loc_m.latency_us)

    assert not laws.is_switch_bound_transfer(laws.TransferOp.COUNTED_STO_TRF)
    sto_s = laws.transfer_engine_us(
        m, laws.TransferOp.COUNTED_STO_TRF, 21.35, engine=laws.TransferEngine.SUB
    )
    assert sto_s.engine == laws.TransferEngine.SUB and sto_s.latency_us == pytest.approx(21.35)
    with pytest.raises(ValueError, match="Sub-only"):
        laws.transfer_engine_us(
            m, laws.TransferOp.COUNTED_STO_TRF, 21.35, engine=laws.TransferEngine.MAIN
        )


def test_switch_vs_tdma_requires_slice0_one_and_full_32b_fetch() -> None:
    """Broadcast1/InterTranspose beat TDMA only when slice0 == 1 and fetch_bytes == 32."""
    m = Machine()
    payload_b = 2_621_440
    fast_sw = laws.broadcast(m, 420, 8, 1, fetch_bytes=32)
    win = laws.switch_vs_tdma_choice(m, fast_sw, payload_b, fanout=16, slice0=1, fetch_bytes=32)
    assert win.prefer_switch and win.reason == "switch_optimal"
    assert win.switch_us < win.tdma_us

    for s0 in (2, 4, 32, 64):
        ser = laws.switch_vs_tdma_choice(
            m, fast_sw * s0, payload_b, fanout=16, slice0=s0, fetch_bytes=32
        )
        assert not ser.prefer_switch and ser.reason == "slice0_serialization"

    for fb in (8, 16):
        sub = laws.switch_vs_tdma_choice(m, fast_sw, payload_b, fanout=16, slice0=1, fetch_bytes=fb)
        assert not sub.prefer_switch and sub.reason == "sub_flit_fetch"


def test_translayout_parity_slice0_64_cliff_and_256b_strided_dm_transpose() -> None:
    """SLICE_SWITCH gives Main/Sub parity, penalizes slice0=64, and prices 256B DM transpose."""
    m = Machine()
    nb = 10_485_760
    src = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 336), ("D", 16384)),
        (AxisCut("U", 4, "slice"), AxisCut("R", 4, "slice")),
        512,
        256,
        False,
        nb,
    )
    dst = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 336), ("D", 16384)),
        (AxisCut("H", 8, "slice"), AxisCut("K", 2, "slice")),
        512,
        256,
        False,
        nb,
    )
    by_mode = {o.mode: o for o in translayout.options(src, dst, m)}
    assert by_mode["switch_sub"].total_us == pytest.approx(by_mode["switch_main"].total_us)
    # 10.5 MiB strided 256 B DM->DM transpose (~0.25 TB/s -> ~42.4 us) loses to HBM repack (~24 us).
    assert by_mode["sram_tdma"].total_us == pytest.approx(
        laws.dm_strided_transpose_us(m, nb, chunk_bytes=256)
    )
    assert by_mode["sram_tdma"].total_us > 40.0
    assert by_mode["hbm_repack"].total_us < by_mode["sram_tdma"].total_us * 0.7

    # InterTranspose with slice0 = 64 triggers the severe ring-switch serialization cliff.
    s64_src = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 512), ("D", 4096)),
        (AxisCut("R", 64, "slice"),),
        512,
        256,
        False,
        4_194_304,
    )
    s64_dst = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 512), ("D", 4096)),
        (AxisCut("D", 8, "slice"),),
        512,
        256,
        False,
        4_194_304,
    )
    s64_modes = {o.mode: o for o in translayout.options(s64_src, s64_dst, m)}
    assert s64_modes["hbm_repack"].total_us < s64_modes["switch_main"].total_us * 0.25
    chosen = translayout.resolve(s64_src, s64_dst, m)
    assert chosen is not None and chosen.mode == "hbm_repack"

    # Switch-free DIRECT_TU local transfer keeps ~3.0x Main speedup over Sub.
    loc_a = ShapeTemplate(
        Space.DM, "bf16", (("Rows", 64), ("D", 4096)), (), 512, 256, False, 524288
    )
    loc_b = ShapeTemplate(
        Space.DM, "bf16", (("Rows", 64), ("D", 4096)), (), 256, 256, False, 524288
    )
    loc_modes = {o.mode: o for o in translayout.options(loc_a, loc_b, m)}
    assert loc_modes["switch_sub"].total_us == pytest.approx(
        m.local_to_trf_main_speedup * loc_modes["direct_tu"].total_us
    )


def test_te_f8_packet_ceiling_and_ve_i32_four_wide_reduce_floors() -> None:
    """TE f8e4m3 caps at max_in_rows=8 (8 B/cy); VE i32 intra-reduce caps at 4-wide."""
    m = Machine()
    # 40,960 B/slice at 8 B/cycle = 5.12 us irreducible TE packet floor.
    floor_us = laws.te_f8_transpose_us(m, 40_960, in_rows=8)
    assert floor_us == pytest.approx(5.12, abs=1e-6)
    assert laws.te_f8_transpose_us(m, 40_960, in_rows=4) == pytest.approx(2.0 * floor_us)
    assert laws.te_f8_transpose_us(m, 40_960, in_rows=8, tu_cmds=1) == pytest.approx(
        floor_us + m.tu_start_us
    )
    with pytest.raises(ValueError, match="max_in_rows|in_rows"):
        laws.te_f8_transpose_us(m, 40_960, in_rows=16)

    # 32,768 i32 elems/slice at 4-wide = 8.192 us compute floor.
    assert laws.ve_i32_intra_reduce_us(m, 32_768, lane_width=4) == pytest.approx(8.192, abs=1e-6)
    # 28-step bisection (16*512 = 8,192 elems/slice/step) vs split 56-step (4,096 elems/step):
    # Sub shares the single VE, so splitting doubles per-step setup without parallelizing compute.
    single_28 = laws.ve_i32_intra_reduce_us(m, 8_192, steps=28, setup_us_per_step=0.525)
    split_56 = laws.ve_i32_intra_reduce_us(m, 4_096, steps=56, setup_us_per_step=0.525)
    assert 71.5 <= single_28 <= 72.5
    assert split_56 - single_28 == pytest.approx(28 * 0.525, abs=1e-6)
    with pytest.raises(ValueError, match="lane_width"):
        laws.ve_i32_intra_reduce_us(m, 8_192, lane_width=8)


def test_gather_issuer_hold_and_zero_dma_ahead_placement_law() -> None:
    """DmaCommandGather pays zero stall only with zero queued DMA ahead and no compute behind."""
    m = Machine()
    clean = laws.gather_issuer_stall_us(m, queued_dma_us=0.0, active_compute_behind=False)
    assert clean.zero_dma_ahead and clean.total_stall_us == 0.0

    ahead_of_compute = laws.gather_issuer_stall_us(m, queued_dma_us=0.0, active_compute_behind=True)
    assert not ahead_of_compute.zero_dma_ahead
    assert ahead_of_compute.issuer_hold_us == pytest.approx(m.gather_issuer_hold_us)
    assert ahead_of_compute.total_stall_us == pytest.approx(m.gather_issuer_hold_us)

    behind_dma = laws.gather_issuer_stall_us(m, queued_dma_us=29.0, active_compute_behind=False)
    assert not behind_dma.zero_dma_ahead
    assert behind_dma.drain_us == pytest.approx(29.0)
    assert behind_dma.total_stall_us == pytest.approx(29.0 + m.gather_issuer_hold_us)


def test_single_wave_r512_residency_dominates_multi_tile_hbm_and_avoids_cliff() -> None:
    """For R <= 512 fitting per-slice DM, 1-row/slice single-wave strictly beats HBM round-trip."""
    m = Machine()
    row_b = 32_768
    for rows in (64, 128, 320, 336, 352, 512):
        ch = laws.single_wave_residency_choice(m, rows, row_b, multi_tile_rows=64, sync_count=1)
        assert ch.mode == "single_wave_resident"
        assert ch.waves == 1
        assert ch.single_wave_us == 0.0
        assert ch.saved_us == pytest.approx(ch.multi_tile_us)
        assert ch.multi_tile_us > 0.0

    # Remainder-tile cliff between R=320 (5 tiles) and R=336 (6 tiles) vanishes in single-wave DM.
    c320 = laws.single_wave_residency_choice(m, 320, row_b, multi_tile_rows=64)
    c336 = laws.single_wave_residency_choice(m, 336, row_b, multi_tile_rows=64)
    assert c336.multi_tile_us > c320.multi_tile_us
    assert c336.single_wave_us == c320.single_wave_us == 0.0

    # Exceeding slices_per_chip (R > 512) or per-slice SRAM capacity requires multi-wave HBM.
    over_rows = laws.single_wave_residency_choice(m, 1024, row_b)
    assert over_rows.mode == "multi_tile_hbm" and over_rows.waves == 2 and over_rows.saved_us == 0.0
    over_sram = laws.single_wave_residency_choice(m, 256, m.sram_pages * m.sram_page_bytes + 1)
    assert over_sram.mode == "multi_tile_hbm" and over_sram.saved_us == 0.0


def test_new_engine_and_microarch_laws_monotonic_under_interval_pair() -> None:
    """Every newly added micro-architecture law satisfies law(lo) <= law(nominal) <= law(hi)."""
    m = Machine()
    pair = m.interval_pair()
    samples = [
        lambda x: laws.te_f8_transpose_us(x, 40_960, in_rows=8, tu_cmds=1),
        lambda x: laws.ve_i32_intra_reduce_us(x, 8_192, steps=28, setup_us_per_step=0.5),
        lambda x: laws.dm_strided_transpose_us(x, 10_485_760, chunk_bytes=256),
        lambda x: laws.dm_strided_transpose_us(x, 4_194_304, cross_cluster=True),
        lambda x: laws.gather_issuer_stall_us(x, 12.0, active_compute_behind=True).total_stall_us,
        lambda x: laws.single_wave_residency_choice(x, 336, 32_768).multi_tile_us,
        lambda x: (
            laws.switch_vs_tdma_choice(x, 4.0, 2_621_440, 16, slice0=1, fetch_bytes=32).tdma_us
        ),
    ]
    for fn in samples:
        lo_v, nom_v, hi_v = fn(pair.lo), fn(m), fn(pair.hi)
        assert lo_v <= nom_v + 1e-12
        assert nom_v <= hi_v + 1e-12
