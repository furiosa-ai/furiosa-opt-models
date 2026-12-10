"""Tests for silicon-verified overlap, lowering, static-clock, and span-loop laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import (
    DeltaInterval,
    DifferentialCheck,
    Interval,
    LawStatus,
    Machine,
    SpanCheck,
    six_axis_catalog,
)
from furiosa_opt_scheduler.machine import laws


def test_interleaved_store_before_inter_slice_reduce_and_zero_trip_clock_artifact() -> None:
    """Interleaved stores serialize inter-slice reduces (+3.5 us/store); 0-trip stalls overlap."""
    m = Machine()
    pair = m.interval_pair()

    # 9 interleaved HBM stores inside an inter-slice-reducing contraction burst add ~31.5 us.
    lo = laws.interleaved_store_reduce_penalty_us(pair.lo, 9, 121.67, 149.57)
    nom = laws.interleaved_store_reduce_penalty_us(m, 9, 121.67, 149.57)
    hi = laws.interleaved_store_reduce_penalty_us(pair.hi, 9, 121.67, 149.57)
    batched = laws.interleaved_store_reduce_penalty_us(
        m, 9, 121.67, 149.57, batched_outside_burst=True
    )
    assert nom.serialized and nom.prefer_batched
    assert nom.penalty_us == pytest.approx(31.5, abs=1e-6)
    assert batched.penalty_us == 0.0 and not batched.serialized
    assert lo.penalty_us <= nom.penalty_us <= hi.penalty_us

    dc = DifferentialCheck.from_abba(
        DeltaInterval(lo.penalty_us, hi.penalty_us), (150.155, 181.664, 181.565, 150.155)
    )
    assert dc.status == LawStatus.CONSISTENT

    # Apparent +26.64 us static gap after a 0-trip loop on 94%-Main-saturated silicon is artifact.
    art = laws.zero_trip_clock_artifact(26.64, 67.82, 63.58, has_zero_trip_loop_before=True)
    assert art.is_artifact and art.reason == "zero_trip_static_clock_artifact"
    assert art.main_saturation_ratio >= 0.93
    assert art.real_headroom_us == pytest.approx(4.24, abs=1e-6)

    real_gap = laws.zero_trip_clock_artifact(26.64, 96.65, 49.51, has_zero_trip_loop_before=True)
    assert not real_gap.is_artifact and real_gap.reason == "not_main_saturated"

    no_loop = laws.zero_trip_clock_artifact(26.64, 67.82, 63.58, has_zero_trip_loop_before=False)
    assert not no_loop.is_artifact and no_loop.reason == "no_zero_trip_loop"

    with pytest.raises(ValueError, match="saturation_threshold"):
        laws.zero_trip_clock_artifact(
            10.0, 50.0, 48.0, has_zero_trip_loop_before=True, saturation_threshold=1.5
        )


def test_main_trf_read_sub_trf_write_overlap_and_sub_vrf_hoist() -> None:
    """Launching Main before disjoint Sub ToTrf hides 100% of Sub; VRF hoist+defer hides Sub."""
    m = Machine()

    # 15 groups x 2.2 us Sub (ToTrf 1.6 + VRF scales 0.6) hidden under 60 us Main saves 33.0 us.
    sub_first = laws.main_sub_trf_overlap_us(
        m,
        60.0,
        1.6,
        sub_vrf_scale_us=0.6,
        disjoint_trf_halves=True,
        main_before_sub=False,
        groups=15,
    )
    main_first = laws.main_sub_trf_overlap_us(
        m,
        60.0,
        1.6,
        sub_vrf_scale_us=0.6,
        disjoint_trf_halves=True,
        main_before_sub=True,
        groups=15,
    )
    assert main_first.overlapped and not main_first.trf_conflict
    assert main_first.hidden_sub_us == pytest.approx(33.0, abs=1e-6)
    assert sub_first.serialized_penalty_us == pytest.approx(33.0, abs=1e-6)
    delta = main_first.wall_us - sub_first.wall_us
    dc_trf = DifferentialCheck.from_abba(
        DeltaInterval(delta - 2.0, delta + 2.0), (1016.321, 983.522, 983.522, 1016.321)
    )
    assert dc_trf.status == LawStatus.CONSISTENT

    same_half = laws.main_sub_trf_overlap_us(
        m, 60.0, 2.0, disjoint_trf_halves=False, main_before_sub=True
    )
    assert same_half.trf_conflict and not same_half.overlapped

    # Hoisting 1.45 us Sub Broadcast1->Vrf ahead of 14 us ToTrf + deferring 3.8 us Sub under Main.
    unopt = laws.sub_vrf_hoist_overlap_us(
        32.0,
        1.45,
        14.0,
        deferred_sub_vrf_us=3.8,
        hoist_vrf_before_totrf=False,
        defer_sub_after_main=False,
    )
    opt = laws.sub_vrf_hoist_overlap_us(
        32.0,
        1.45,
        14.0,
        deferred_sub_vrf_us=3.8,
        hoist_vrf_before_totrf=True,
        defer_sub_after_main=True,
    )
    assert opt.fully_hidden and opt.exposed_sub_us == 0.0
    assert unopt.exposed_sub_us == pytest.approx(5.25, abs=1e-6)
    dc_hoist = DifferentialCheck.from_abba(
        DeltaInterval(opt.wall_us - unopt.wall_us - 0.5, opt.wall_us - unopt.wall_us + 0.5),
        (290.403, 285.168, 285.168, 290.403),
    )
    assert dc_hoist.status == LawStatus.CONSISTENT


def test_dma_consumer_priority_under_gather_and_closure_branch_exit_3l() -> None:
    """Urgent bulk DMA beats non-urgent gather (+20 us); closure runtime-if cancels 45% in 3L."""
    m = Machine()

    ok = laws.dma_consumer_priority_us(23.0, 22.0, 24.0, urgent_first=True, prior_compute_us=25.0)
    bad = laws.dma_consumer_priority_us(23.0, 22.0, 24.0, urgent_first=False, prior_compute_us=25.0)
    assert ok.regression_us == 0.0 and ok.urgent_first
    assert bad.regression_us == pytest.approx(20.0, abs=1e-6)
    dc_dma = DifferentialCheck.from_abba(
        DeltaInterval(bad.regression_us - 1.0, bad.regression_us + 1.0),
        (290.403, 310.493, 310.493, 290.403),
    )
    assert dc_dma.status == LawStatus.CONSISTENT

    # Runtime if inside overlapped Sub closure passes 1L (-2.50 us) but cancels 45% in 3L (-1.38).
    nested = laws.closure_branch_exit_3l(m, -2.50, runtime_if_inside_closure=True)
    assert nested.predicted_3l_delta_us == pytest.approx(-1.375, abs=1e-6)
    assert nested.effective_ratio == pytest.approx(0.55, abs=1e-6)
    assert not nested.passes_3l_gate and nested.hoist_if_outside

    hoisted = laws.closure_branch_exit_3l(
        m, -2.072, runtime_if_inside_closure=False, delta_3l_us=-1.972
    )
    assert hoisted.passes_3l_gate and not hoisted.hoist_if_outside
    assert 0.92 <= hoisted.effective_ratio <= 1.08

    with pytest.raises(ValueError, match="finite"):
        laws.closure_branch_exit_3l(m, float("nan"), runtime_if_inside_closure=False)


def test_early_gather_issue_and_small_before_large_gather_under_contraction() -> None:
    """Early/2-ahead paged gather beats post-contraction (-38.5 us); small-first saves -5.7 us."""
    m = Machine()

    # 7 rounds of 29.2 us paged gather vs 14.8 us compute (5.5 restore + 9.3 contraction).
    early = laws.early_gather_round_us(
        m, 29.2, 5.5, 9.3, issue_mode="early_before_restore", rounds=7
    )
    two_ahead = laws.early_gather_round_us(
        m, 29.2, 5.5, 9.3, issue_mode="two_ahead_pingpong", rounds=7, extra_window_us=9.7
    )
    post = laws.early_gather_round_us(m, 29.2, 5.5, 9.3, issue_mode="post_contraction", rounds=7)
    branched = laws.early_gather_round_us(
        m, 29.2, 5.5, 6.2, issue_mode="branched_in_closure", rounds=7
    )
    post_short = laws.early_gather_round_us(
        m, 29.2, 5.5, 6.2, issue_mode="post_contraction", rounds=7
    )
    assert early.per_round_us == pytest.approx(29.2, abs=1e-6)
    assert two_ahead.per_round_us == pytest.approx(29.2, abs=1e-6)
    assert early.overhead_us == 0.0
    assert (early.total_us - post.total_us) == pytest.approx(-38.5, abs=1e-6)
    assert (branched.total_us - post_short.total_us) == pytest.approx(43.4, abs=1e-6)

    dc_early = DifferentialCheck.from_abba(
        DeltaInterval(-41.0, -37.0), (242.9, 204.4, 204.4, 242.9)
    )
    assert dc_early.status == LawStatus.CONSISTENT

    # Under >=50 us contraction, small immediate gathers ahead of 29.2 us gather save 5.7 us.
    small_first = laws.multi_gather_order_us(
        m, 50.0, 2.0, 29.2, 15.0, small_first=True, prior_dma_us=24.5
    )
    large_first = laws.multi_gather_order_us(
        m, 50.0, 2.0, 29.2, 15.0, small_first=False, prior_dma_us=24.5
    )
    assert small_first.qualifies_long_window and small_first.overhead_us == 0.0
    assert large_first.overhead_us == pytest.approx(5.7, abs=1e-6)
    dc_order = DifferentialCheck.from_abba(DeltaInterval(-6.2, -5.2), (82.71, 76.67, 76.67, 82.71))
    assert dc_order.status == LawStatus.CONSISTENT


def test_symbolic_loop_lowering_and_pipelined_even_odd_span_loop() -> None:
    """Multi-way symbolic bounds blow up lowering; unified even+odd tail dominates serial loop."""
    m = Machine()
    pair = m.interval_pair()

    ok = laws.symbolic_loop_lowering(m, symbolic_ternary_depth=1, base_lower_s=19.5)
    assert ok.legal and not ok.blowup_risk and ok.estimated_lower_s == pytest.approx(19.5)

    blowup = laws.symbolic_loop_lowering(m, symbolic_ternary_depth=2, base_lower_s=19.5)
    assert blowup.legal and blowup.blowup_risk and blowup.estimated_lower_s > 280.0

    table = laws.symbolic_loop_lowering(
        m, symbolic_ternary_depth=0, runtime_indexed_table_in_loop=True, base_lower_s=19.5
    )
    assert table.legal and table.blowup_risk

    nonzero_lb = laws.symbolic_loop_lowering(
        m, symbolic_ternary_depth=0, dynamic_nonzero_lower_bound=True
    )
    assert not nonzero_lb.legal and nonzero_lb.reason == "dynamic_nonzero_lower_bound_rejected"

    # 23 layers x 15 rounds (14 even pipelined + 1 branchless odd tail) vs 10-branch serial loop.
    lo15 = laws.span_loop_fallback_choice(pair.lo, 15, 87.671, 87.671, layers=23)
    nom15 = laws.span_loop_fallback_choice(m, 15, 87.671, 87.671, layers=23)
    hi15 = laws.span_loop_fallback_choice(pair.hi, 15, 87.671, 87.671, layers=23)
    assert nom15.dominates and nom15.mode == "unified_even_odd_tail"
    assert nom15.even_rounds == 14 and nom15.has_odd_tail
    assert nom15.code_bytes_saved == 8_448
    assert lo15.saved_us <= nom15.saved_us <= hi15.saved_us

    sc15 = SpanCheck.evaluate(
        "span_loop_15r_saving_us",
        Interval(lo15.saved_us, hi15.saved_us),
        7_600.0,
        noise_us=100.0,
        wait_free=True,
    )
    assert sc15.status == LawStatus.CONSISTENT

    nom13 = laws.span_loop_fallback_choice(m, 13, 87.671, 87.671, layers=23)
    assert nom13.even_rounds == 12 and nom13.has_odd_tail
    assert 6_400.0 <= nom13.saved_us <= 6_900.0


def test_overlap_and_lowering_laws_preserve_interval_monotonicity_and_catalog() -> None:
    """Overlap and span-loop laws stay monotone under interval_pair() and JSON roundtrip."""
    m = Machine(chips=4)
    assert Machine.from_json(m.to_dict()) == m
    pair = m.interval_pair()
    checks = (
        lambda x: laws.interleaved_store_reduce_penalty_us(x, 9, 121.67, 149.57).total_us,
        lambda x: (
            laws.main_sub_trf_overlap_us(
                x, 60.0, 2.0, disjoint_trf_halves=False, main_before_sub=True
            ).wall_us
        ),
        lambda x: (
            laws.sub_vrf_hoist_overlap_us(
                32.0,
                x.broadcast1_tile_us * 20.0,
                14.0,
                deferred_sub_vrf_us=3.8,
                hoist_vrf_before_totrf=False,
            ).wall_us
        ),
        lambda x: (
            laws.dma_consumer_priority_us(
                laws.indirect_dma_floor_overhead(x, 10_000_000).gather_us,
                22.0,
                24.0,
                urgent_first=False,
            ).wall_us
        ),
        lambda x: (
            laws.early_gather_round_us(
                x, 12.0, 5.5, 9.3, issue_mode="early_before_restore", rounds=7
            ).total_us
        ),
        lambda x: (
            laws.multi_gather_order_us(
                x,
                50.0,
                2.0,
                laws.indirect_dma_floor_overhead(x, 20_400_000, random_512b_paged=True).gather_us,
                15.0,
                small_first=False,
                prior_dma_us=24.5,
            ).wall_us
        ),
        lambda x: (
            laws.span_loop_fallback_choice(x, 15, 87.671, 87.671, layers=23).serial_fallback_us
        ),
        lambda x: laws.span_loop_fallback_choice(x, 15, 87.671, 87.671, layers=23).saved_us,
    )
    for fn in checks:
        lo_v, nom_v, hi_v = fn(pair.lo), fn(m), fn(pair.hi)
        assert lo_v <= nom_v + 1e-12
        assert nom_v <= hi_v + 1e-12

    cat = {v.name: v for v in six_axis_catalog(m)}
    assert "main_before_sub_disjoint_trf" in cat["switch_and_trf_contention_guard"].domain
    assert "unified_even_odd_tail" in cat["loop_unroll_mode"].domain
