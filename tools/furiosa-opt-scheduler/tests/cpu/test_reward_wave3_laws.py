"""TDD RED->GREEN tests for Wave-3 silicon reward laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import laws
from tests.calibration import fifo_laws, step_laws


def test_strided_sram_to_dram_store_monotonicity_and_burst_dm_alignment() -> None:
    """Sub-64B and unaligned stores are strictly dominated by 256-B aligned BurstDm stores."""
    m = Machine()
    iv = m.interval_pair()
    b8 = laws.strided_sram_to_dram_store(m, 81920, 8, active_slices=128, static_us=323.32)
    b16 = laws.strided_sram_to_dram_store(m, 81920, 16, active_slices=128)
    b32 = laws.strided_sram_to_dram_store(m, 81920, 32, active_slices=128)
    b64 = laws.strided_sram_to_dram_store(m, 81920, 64, active_slices=128)
    b256 = laws.strided_sram_to_dram_store(m, 81920, 256, active_slices=128)
    assert b8 > b16 > b32 > b64 > b256 > 0.0
    assert b8 > 323.32 * 1.30
    assert laws.strided_sram_to_dram_store(m, 81920, 8, active_slices=64) > b8
    assert laws.strided_sram_to_dram_store(m, 163840, 8, active_slices=128) > b8
    assert laws.strided_sram_to_dram_store(m, 0, 8, active_slices=128) == 0.0

    lo = laws.strided_sram_to_dram_store(iv.lo, 81920, 8, active_slices=128)
    hi = laws.strided_sram_to_dram_store(iv.hi, 81920, 8, active_slices=128)
    assert lo < b8 < hi

    # Aligned BurstDm 3072B store beats unaligned 384B store even with repack overhead.
    aligned = laws.strided_sram_to_dram_store(
        m, 1572864, 3072, active_slices=512, aligned_256b=True, repack_us=8.21
    )
    unaligned = laws.strided_sram_to_dram_store(
        m, 1572864, 384, active_slices=512, aligned_256b=False
    )
    assert aligned < unaligned
    assert (
        laws.strided_sram_to_dram_store(iv.lo, 1572864, 3072, active_slices=512, aligned_256b=True)
        < laws.strided_sram_to_dram_store(m, 1572864, 3072, active_slices=512, aligned_256b=True)
        < laws.strided_sram_to_dram_store(
            iv.hi, 1572864, 3072, active_slices=512, aligned_256b=True
        )
    )


def test_unaligned_weight_read_and_pe_dm_write_floor() -> None:
    """Unaligned row-major HBM reads pay ~2x amplification; PE DM write port caps at 128 GB/s."""
    m = Machine()
    iv = m.interval_pair()
    unaligned = laws.unaligned_dram_to_sram_read(
        m, 31457280, 320, aligned_256b=False, static_us=41.343
    )
    aligned = laws.unaligned_dram_to_sram_read(
        m, 31457280, 512, aligned_256b=True, static_us=41.343
    )
    assert unaligned == pytest.approx(2.0 * aligned)
    assert (
        laws.unaligned_dram_to_sram_read(iv.lo, 31457280, 320, aligned_256b=False, static_us=41.343)
        < unaligned
        < laws.unaligned_dram_to_sram_read(
            iv.hi, 31457280, 320, aligned_256b=False, static_us=41.343
        )
    )
    assert laws.unaligned_dram_to_sram_read(m, 0, 320) == 0.0

    # Per-PE DM write port is 64 B/cycle @ 2 GHz = 128 GB/s -> 128 KiB takes 1.024 us.
    floor_us = laws.pe_dm_write_floor_us(m, 131_072)
    assert floor_us == pytest.approx(131_072 / 128_000.0)
    assert (
        laws.pe_dm_write_floor_us(iv.lo, 131_072)
        < floor_us
        < laws.pe_dm_write_floor_us(iv.hi, 131_072)
    )
    assert laws.pe_dm_write_floor_us(m, 0) == 0.0


def test_pcie_rs_ag_allreduce_beats_f32_recursive_doubling() -> None:
    """4-chip BF16 ReduceScatter+AllGather strictly beats FP32 recursive doubling."""
    m = Machine(chips=4)
    iv = m.interval_pair()
    gather = fifo_laws.pcie_dram_to_dram_gather_us(m, 491_520, static_us=7.446)
    assert 10.5 <= gather <= 12.0
    assert (
        fifo_laws.pcie_dram_to_dram_gather_us(iv.lo, 491_520, static_us=7.446)
        < gather
        < fifo_laws.pcie_dram_to_dram_gather_us(iv.hi, 491_520, static_us=7.446)
    )

    rs_ag = fifo_laws.pcie_allreduce_algorithm_us(m, 983_040, algorithm="rs_ag", chips=4)
    doubling = fifo_laws.pcie_allreduce_algorithm_us(
        m, 2_621_440, algorithm="recursive_doubling", chips=4
    )
    assert rs_ag < doubling - 60.0
    pair = ratchet.Pair(
        "rs_ag_vs_doubling",
        ratchet.Arm("rs_ag", 41.77, rs_ag),
        ratchet.Arm("doubling", 115.08, doubling),
        noise=2.0,
    )
    assert pair.status() == ratchet.RankStatus.OK
    assert (
        fifo_laws.pcie_allreduce_algorithm_us(iv.lo, 983_040, algorithm="rs_ag", chips=4)
        < rs_ag
        < fifo_laws.pcie_allreduce_algorithm_us(iv.hi, 983_040, algorithm="rs_ag", chips=4)
    )


def test_rolled_loop_parity_and_sub_window_compatibility_laws() -> None:
    """Odd-peel 2x-unroll DMA collision and complementary Sub VE/Transpose placement laws."""
    m = Machine()
    iv = m.interval_pair()
    even = step_laws.rolled_loop_parity_penalty_us(m, 14, 2, 25.33, units=7, base_us=4710.82)
    odd = step_laws.rolled_loop_parity_penalty_us(m, 15, 2, 25.33, units=7, base_us=4710.82)
    assert even == pytest.approx(4710.82)
    assert odd == pytest.approx(4710.82 + 7 * 25.33)
    assert (
        step_laws.rolled_loop_parity_penalty_us(iv.lo, 15, 2, 25.33, units=7)
        < odd - 4710.82
        < step_laws.rolled_loop_parity_penalty_us(iv.hi, 15, 2, 25.33, units=7)
    )

    assert (
        laws.sub_window_compatibility_stall_us(m, "calculate_no_ve", "ve_pointwise", 16.94, 0.51)
        == 0.0
    )
    assert (
        laws.sub_window_compatibility_stall_us(
            m, "multiply_with_ve", "transpose_switch", 18.21, 1.38
        )
        == 0.0
    )
    tr_stall = laws.sub_window_compatibility_stall_us(
        m, "calculate_no_ve", "transpose_switch", 16.94, 1.38
    )
    ve_stall = laws.sub_window_compatibility_stall_us(
        m, "multiply_with_ve", "ve_pointwise", 18.21, 0.51
    )
    assert tr_stall > 0.0 and ve_stall > 0.0
    assert (
        laws.sub_window_compatibility_stall_us(
            iv.lo, "calculate_no_ve", "transpose_switch", 16.94, 1.38
        )
        < tr_stall
        < laws.sub_window_compatibility_stall_us(
            iv.hi, "calculate_no_ve", "transpose_switch", 16.94, 1.38
        )
    )


def test_binary_tail_pack_carried_trf_fill_and_slab_prefetch_hol() -> None:
    """Binary-tail pack floor, carried TRF Register fill, and 4-quarter paced slab prefetch."""
    m = Machine()
    iv = m.interval_pair()
    tail_only = laws.binary_tail_pack_us(m, 0, 34, skipped_tail_checks=130)
    full_pack = laws.binary_tail_pack_us(m, 261_600_000, 34, skipped_tail_checks=130)
    assert 140.0 <= tail_only <= 146.0
    assert tail_only < full_pack
    assert (
        laws.binary_tail_pack_us(iv.lo, 0, 34, 130)
        < tail_only
        < laws.binary_tail_pack_us(iv.hi, 0, 34, 130)
    )

    carried = laws.main_sub_trf_overlap_us(
        m, 76.46, 2.85, groups=37, passes=4, loop_carried_trf_fill=True
    )
    post_edge = laws.main_sub_trf_overlap_us(
        m, 76.46, 2.85, groups=37, passes=4, loop_carried_trf_fill=False
    )
    assert carried.wall_us < post_edge.wall_us
    assert post_edge.serialized_penalty_us == pytest.approx(4 * 18 * 2.85)

    paced = fifo_laws.slab_prefetch_hol_stall_us(m, 71.64, 4, 23.1, 1.6, 44.2, 6, base_us=11569.0)
    mono = fifo_laws.slab_prefetch_hol_stall_us(m, 71.64, 1, 23.1, 1.6, 44.2, 6, base_us=11569.0)
    assert paced == pytest.approx(11569.0)
    assert mono > paced + 300.0
    assert (
        fifo_laws.slab_prefetch_hol_stall_us(iv.lo, 71.64, 1, 23.1, 1.6, 44.2, 6)
        < mono - 11569.0
        < fifo_laws.slab_prefetch_hol_stall_us(iv.hi, 71.64, 1, 23.1, 1.6, 44.2, 6)
    )
