"""Tests for silicon-verified group gather, scalar queue, DM scatter, prefix, and VE laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import (
    DeltaInterval,
    DifferentialCheck,
    Interval,
    LawStatus,
    Machine,
    SpanCheck,
    VeStage,
    six_axis_catalog,
)
from furiosa_opt_scheduler.machine import laws


def test_early_gather_short_contraction_threshold() -> None:
    """Short contractions (< gather_us) require early gather at group start to avoid spill."""
    m = Machine()

    # Single-group 15 us contraction vs 22 us gather + 9 us restore: delaying spills +7.0 us.
    early_1g = laws.early_gather_short_contraction_us(
        m,
        22.0,
        9.0,
        15.0,
        groups=1,
        delay_after_contraction=False,
        static_predicts_delay_win=True,
    )
    late_1g = laws.early_gather_short_contraction_us(
        m,
        22.0,
        9.0,
        15.0,
        groups=1,
        delay_after_contraction=True,
        static_predicts_delay_win=True,
    )
    assert early_1g.short_contraction and early_1g.prefer_early_gather
    assert early_1g.static_artifact_overridden
    assert early_1g.placement == "early_overlaps_restore_and_contraction"
    assert early_1g.early_total_us == pytest.approx(24.0, abs=1e-6)
    assert late_1g.delayed_total_us == pytest.approx(31.0, abs=1e-6)
    assert late_1g.spill_us == pytest.approx(7.0, abs=1e-6)
    assert late_1g.placement == "delayed_spills_past_contraction"

    # Multi-group silicon sweep: +7.05 us (4 pairs) and +22.3 us (5 pairs / 10 smaller groups).
    late_4p = laws.early_gather_short_contraction_us(
        m, 22.0, 9.0, 20.24, groups=4, delay_after_contraction=True
    )
    assert late_4p.spill_us == pytest.approx(7.04, abs=1e-6)
    dc_4p = DifferentialCheck.from_abba(
        DeltaInterval(late_4p.spill_us - 0.5, late_4p.spill_us + 0.5),
        (431.28, 438.33, 438.33, 431.28),
    )
    assert dc_4p.status == LawStatus.CONSISTENT

    late_5p = laws.early_gather_short_contraction_us(
        m, 22.0, 9.0, 17.54, groups=5, delay_after_contraction=True
    )
    assert late_5p.spill_us == pytest.approx(22.30, abs=1e-6)
    dc_5p = DifferentialCheck.from_abba(
        DeltaInterval(late_5p.spill_us - 1.0, late_5p.spill_us + 1.0),
        (501.66, 523.96, 523.96, 501.66),
    )
    assert dc_5p.status == LawStatus.CONSISTENT

    # Long contraction (>= 40 us and >= gather) hides delayed gather with zero spill.
    long_c = laws.early_gather_short_contraction_us(
        m, 22.0, 9.0, 45.0, groups=4, delay_after_contraction=True
    )
    assert not long_c.short_contraction and not long_c.prefer_early_gather
    assert long_c.spill_us == 0.0
    assert long_c.placement == "long_contraction_hides_delayed"

    zero_g = laws.early_gather_short_contraction_us(m, 0.0, 9.0, 15.0)
    assert zero_g.placement == "no_gather" and zero_g.spill_us == 0.0


def test_to_spm_behind_inflight_gather() -> None:
    """Scalar to_spm read after in-flight gather queues behind gather (+10.54 us regression)."""
    m = Machine()
    pair = m.interval_pair()
    assert m.scalar_to_spm_us == pytest.approx(0.48, abs=1e-9)

    # Reading scalar before gather or deferring only next-half-step scalar incurs 0 us stall.
    before = laws.to_spm_behind_inflight_gather_us(
        m, 22.0, elapsed_before_issue_us=19.85, issued_after_gather=False, sites=4
    )
    next_half = laws.to_spm_behind_inflight_gather_us(
        m,
        22.0,
        elapsed_before_issue_us=19.85,
        issued_after_gather=True,
        needed_before_gather_done=False,
        sites=4,
    )
    assert (
        before.stall_us == 0.0 and before.read_before_gather_ok and not before.queued_behind_gather
    )
    assert next_half.stall_us == 0.0 and next_half.read_before_gather_ok

    # Issuing scalar to_spm behind an in-flight 22 us gather stalls dependent prefix ops.
    lo = laws.to_spm_behind_inflight_gather_us(
        pair.lo, 22.0 * 0.95, elapsed_before_issue_us=19.85, issued_after_gather=True, sites=4
    )
    nom = laws.to_spm_behind_inflight_gather_us(
        m, 22.0, elapsed_before_issue_us=19.85, issued_after_gather=True, sites=4
    )
    hi = laws.to_spm_behind_inflight_gather_us(
        pair.hi, 22.0 * 1.05, elapsed_before_issue_us=19.85, issued_after_gather=True, sites=4
    )
    assert nom.queued_behind_gather and not nom.read_before_gather_ok
    assert nom.stall_us == pytest.approx(10.52, abs=1e-6)
    assert lo.stall_us <= nom.stall_us <= hi.stall_us

    dc = DifferentialCheck.from_abba(
        DeltaInterval(lo.stall_us, hi.stall_us), (416.56, 427.10, 427.10, 416.56)
    )
    assert dc.status == LawStatus.CONSISTENT

    # Once elapsed compute exceeds gather, only the scalar read itself is exposed (no queueing).
    drained = laws.to_spm_behind_inflight_gather_us(
        m, 22.0, elapsed_before_issue_us=25.0, issued_after_gather=True, sites=1
    )
    assert not drained.queued_behind_gather and drained.read_before_gather_ok
    assert drained.stall_us == pytest.approx(m.scalar_to_spm_us, abs=1e-6)


def test_dm_256m_fused_weight_vs_scatter_overlap() -> None:
    """Doubling fused weights (48->96 MiB) leaves 24 MiB (<32 MiB out+sums), serializing scatter."""
    m = Machine()
    mib = 1024 * 1024
    assert m.dm_bytes == 256 * mib

    # 136 MiB base live + 96 MiB fused weights = 232 MiB -> 24 MiB free < out(16) + sums(16).
    tradeoff = laws.dm_weight_scatter_tradeoff(
        m,
        136 * mib,
        48 * mib,
        96 * mib,
        out_bytes=16 * mib,
        sums_bytes=16 * mib,
        scatter_us=13.7,
    )
    assert tradeoff.fused_free_bytes == 24 * mib
    assert tradeoff.separate_free_bytes == 72 * mib
    assert not tradeoff.fused_allows_overlap and tradeoff.separate_allows_overlap
    assert tradeoff.fused_fits_serialized
    assert tradeoff.serialized_scatter_penalty_us == pytest.approx(13.7, abs=1e-6)
    assert tradeoff.net_fused_delta_us == pytest.approx(13.7, abs=1e-6)
    assert tradeoff.prefer_separate_buffers
    assert tradeoff.reason == "fused_forces_serial_scatter"

    dc = DifferentialCheck.from_abba(
        DeltaInterval(tradeoff.net_fused_delta_us - 0.7, tradeoff.net_fused_delta_us + 0.7),
        (418.28, 431.94, 431.94, 418.28),
    )
    assert dc.status == LawStatus.CONSISTENT

    # Lower base live (100 MiB) leaves 60 MiB >= 32 MiB, so fused overlaps scatter cleanly.
    fits = laws.dm_weight_scatter_tradeoff(
        m,
        100 * mib,
        48 * mib,
        96 * mib,
        out_bytes=16 * mib,
        sums_bytes=16 * mib,
        scatter_us=13.7,
        fused_compute_saving_us=4.0,
    )
    assert fits.fused_allows_overlap and not fits.prefer_separate_buffers
    assert fits.serialized_scatter_penalty_us == 0.0
    assert fits.net_fused_delta_us == pytest.approx(-4.0, abs=1e-6)
    assert fits.reason == "fused_overlaps_scatter"

    # Base live 148 MiB leaves only 12 MiB < 16 MiB, so fused exceeds DM capacity even serialized.
    overflow = laws.dm_weight_scatter_tradeoff(
        m,
        148 * mib,
        48 * mib,
        96 * mib,
        out_bytes=16 * mib,
        sums_bytes=16 * mib,
        scatter_us=13.7,
    )
    assert not overflow.fused_fits_serialized and overflow.prefer_separate_buffers
    assert overflow.reason == "fused_exceeds_dm_capacity"


def test_outer_axis_prefix_fusion_over_micro_tile_loop() -> None:
    """Single outer-axis prefix pass beats rolled u=4..8 micro-tile loops linearly & cuts PE-6."""
    m = Machine()
    pair = m.interval_pair()

    # Silicon ABBA receipts for u = 4, 5, 6, 8: (-7.008, -10.158, -11.874, -16.364 us/L).
    cases = (
        (4, 85.976, 78.968, 0.177),
        (5, 94.276, 84.118, 0.319),
        (6, 101.342, 89.469, 0.248),
        (8, 116.118, 99.754, 0.173),
    )
    for tiles, base_us, opt_us, noise_us in cases:
        lo = laws.outer_axis_prefix_fusion_us(pair.lo, tiles)
        nom = laws.outer_axis_prefix_fusion_us(m, tiles)
        hi = laws.outer_axis_prefix_fusion_us(pair.hi, tiles)
        assert nom.mode == "outer_axis_prefix" and nom.fusable and nom.dominates
        assert nom.code_bytes_saved == 2_568
        assert lo.saved_us <= nom.saved_us <= hi.saved_us
        dc = DifferentialCheck.from_abba(
            DeltaInterval(-hi.saved_us, -lo.saved_us),
            (base_us, opt_us, opt_us + noise_us, base_us),
        )
        assert dc.status == LawStatus.CONSISTENT

    # 3-layer scaling preserves exact 1.00x per-layer ratio and -6,288 B code savings.
    lo_3l = laws.outer_axis_prefix_fusion_us(pair.lo, 8, layers=3, code_bytes_per_layer=2_096)
    nom_3l = laws.outer_axis_prefix_fusion_us(m, 8, layers=3, code_bytes_per_layer=2_096)
    hi_3l = laws.outer_axis_prefix_fusion_us(pair.hi, 8, layers=3, code_bytes_per_layer=2_096)
    assert nom_3l.code_bytes_saved == 6_288
    assert nom_3l.saved_us == pytest.approx(3.0 * laws.outer_axis_prefix_fusion_us(m, 8).saved_us)
    sc_3l = SpanCheck.evaluate(
        "outer_axis_prefix_3l_saving_us",
        Interval(lo_3l.saved_us, hi_3l.saved_us),
        3.0 * 16.311,
        noise_us=0.52,
        wait_free=True,
    )
    assert sc_3l.status == LawStatus.CONSISTENT

    # Single tile or non-DM outer axis stays rolled with 0 saving.
    not_dm = laws.outer_axis_prefix_fusion_us(m, 6, outer_axis_in_dm=False)
    one_tile = laws.outer_axis_prefix_fusion_us(m, 1, outer_axis_in_dm=True)
    assert not not_dm.fusable and not not_dm.dominates and not_dm.saved_us == 0.0
    assert not one_tile.dominates and one_tile.saved_us == 0.0


def test_ve_fpdiv_to_fp_non_fusable_and_short_kernel_cold_entry() -> None:
    """VE forbids FpDiv->Fp in one pass; isolated <30 us kernels must include cold entry DMA."""
    m = Machine()
    pair = m.interval_pair()

    # Fp -> FpDiv is monotonic and fusable; FpDiv -> Fp (MulF) requires two passes.
    ok_fp = laws.check_ve_stage_fusion(m, (VeStage.FP, VeStage.FP_DIV))
    assert ok_fp.fusable_single_pass and ok_fp.required_passes == 1 and ok_fp.extra_pass_us == 0.0

    bad_fp = laws.check_ve_stage_fusion(m, (VeStage.FP_DIV, VeStage.FP))
    assert not bad_fp.fusable_single_pass and bad_fp.required_passes == 2
    assert bad_fp.extra_pass_us == pytest.approx(m.tu_start_us, abs=1e-6)
    assert bad_fp.reason == "fpdiv_to_fp_loopback_forbidden"

    chain_bad = laws.check_ve_stage_fusion(m, (VeStage.FP, VeStage.FP_DIV, VeStage.FP))
    assert (
        not chain_bad.fusable_single_pass and chain_bad.reason == "fpdiv_to_fp_loopback_forbidden"
    )

    # Isolated <30 us kernel: 16.03 us compute floor + 4.84 us cold entry DMA = 20.87 us floor.
    cold = laws.short_kernel_cold_entry_floor_us(m, 16.03, 0.87 + 3.97)
    assert cold.cold_entry_required
    assert cold.effective_floor_us == pytest.approx(20.87, abs=1e-6)
    assert cold.cold_entry_share == pytest.approx(4.84 / 20.87, abs=1e-6)
    sc = SpanCheck.evaluate(
        "short_kernel_isolated_floor_us",
        Interval(16.03 * 0.97 + 4.84 * 0.95, 16.03 * 1.03 + 4.84 * 1.05),
        20.783,
        noise_us=0.22,
        wait_free=True,
    )
    assert sc.status == LawStatus.CONSISTENT

    # Steady-state prefetched or >=30 us kernels do not add exposed cold entry DMA.
    prefetched = laws.short_kernel_cold_entry_floor_us(m, 16.03, 4.84, steady_state_prefetched=True)
    longer = laws.short_kernel_cold_entry_floor_us(m, 30.13, 4.84)
    assert not prefetched.cold_entry_required and prefetched.effective_floor_us == pytest.approx(
        16.03
    )
    assert not longer.cold_entry_required and longer.effective_floor_us == pytest.approx(30.13)

    # Extra pass penalty scales monotonically with Machine.interval_pair().
    assert (
        laws.check_ve_stage_fusion(pair.lo, (VeStage.FP_DIV, VeStage.FP)).extra_pass_us
        <= bad_fp.extra_pass_us
        <= laws.check_ve_stage_fusion(pair.hi, (VeStage.FP_DIV, VeStage.FP)).extra_pass_us
    )


def test_group_and_prefix_laws_preserve_interval_monotonicity_and_catalog() -> None:
    """Group, scalar-queue, DM scatter, prefix, and VE laws stay monotone and catalog-wired."""
    m = Machine(chips=4)
    assert Machine.from_json(m.to_dict()) == m
    pair = m.interval_pair()
    mib = 1024 * 1024
    checks = (
        lambda x: (
            laws.early_gather_short_contraction_us(
                x,
                laws.indirect_dma_floor_overhead(x, 16_000_000).gather_us,
                9.0,
                15.0,
                groups=4,
                delay_after_contraction=True,
            ).spill_us
        ),
        lambda x: (
            laws.early_gather_short_contraction_us(
                x,
                laws.indirect_dma_floor_overhead(x, 16_000_000).gather_us,
                9.0,
                15.0,
                groups=4,
                delay_after_contraction=True,
            ).wall_us
        ),
        lambda x: (
            laws.to_spm_behind_inflight_gather_us(
                x,
                laws.indirect_dma_floor_overhead(x, 16_000_000).gather_us,
                elapsed_before_issue_us=12.0,
                issued_after_gather=True,
                sites=4,
            ).stall_us
        ),
        lambda x: (
            laws.dm_weight_scatter_tradeoff(
                x,
                136 * mib,
                48 * mib,
                96 * mib,
                out_bytes=16 * mib,
                sums_bytes=16 * mib,
                scatter_us=laws.indirect_dma_floor_overhead(x, 0, 10_000_000).scatter_us,
            ).serialized_scatter_penalty_us
        ),
        lambda x: laws.outer_axis_prefix_fusion_us(x, 8, layers=3).saved_us,
        lambda x: laws.check_ve_stage_fusion(x, (VeStage.FP_DIV, VeStage.FP)).extra_pass_us,
        lambda x: (
            laws.short_kernel_cold_entry_floor_us(
                x, 16.03, x.one_slice_load_us + laws.burst(x, 2_000_000)
            ).effective_floor_us
        ),
    )
    for fn in checks:
        lo_v, nom_v, hi_v = fn(pair.lo), fn(m), fn(pair.hi)
        assert lo_v <= nom_v + 1e-12
        assert nom_v <= hi_v + 1e-12

    cat = {v.name: v for v in six_axis_catalog(m)}
    assert "early_gather_short_contraction" in cat["switch_and_trf_contention_guard"].domain
    assert "scalar_to_spm_before_gather" in cat["switch_and_trf_contention_guard"].domain
    assert "ve_fp_before_fpdiv_order" in cat["switch_and_trf_contention_guard"].domain
    assert "separate_weight_scatter_overlap" in cat["tensor_residency"].domain
    assert "outer_axis_prefix_pass" in cat["loop_unroll_mode"].domain
