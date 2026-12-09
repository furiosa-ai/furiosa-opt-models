"""Tests for six-axis hardware search variables, contention guards, and calibrated laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import (
    LoopCandidate,
    Machine,
    SearchAxis,
    SearchSpec,
    describe_search_space,
    six_axis_catalog,
)
from furiosa_opt_scheduler.cost.timeline import TimelineStep, simulate_timeline
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import laws
from furiosa_opt_scheduler.search.space import translayout
from furiosa_opt_scheduler.search.space.ops import populate_candidates


def test_seventh_translayout_path_one_slice_sub_broadcast_beats_tdma() -> None:
    """1-slice load (0.52 us) + Sub CustomBroadcast(256) (2.31 us) beats 5.71 us TDMA bcast."""
    m = Machine()
    ch = laws.small_broadcast_choice(m, 96, overlap_dma_us=4.01, active_slices=256)
    assert ch.path == "one_slice_sub_bcast"
    assert ch.tdma_us == pytest.approx(5.71, abs=1e-6)
    assert ch.sub_bcast_us == pytest.approx(2.31, abs=1e-6)
    assert ch.exposed_us == pytest.approx(0.52, abs=1e-6)
    assert ch.saved_us == pytest.approx(5.19, abs=1e-6)

    src = ShapeTemplate(Space.HBM, "fp32", (("M", 6), ("V", 4)), (), 1, 96, False, 96)
    dst = ShapeTemplate(Space.DM, "fp32", (("M", 6), ("V", 4)), (), 256, 96, False, 96)
    opts = {o.mode: o for o in translayout.options(src, dst, m)}
    assert {"one_slice_sub_bcast", "tdma_broadcast"} <= set(opts)
    assert opts["one_slice_sub_bcast"].total_us == pytest.approx(0.52 + 2.31, abs=1e-6)
    assert opts["tdma_broadcast"].total_us == pytest.approx(5.71, abs=1e-6)
    assert opts["one_slice_sub_bcast"].total_us < opts["tdma_broadcast"].total_us * 0.6


def test_strided_128b_view_store_vs_reverse_read_asymmetry() -> None:
    """Strided 128 B/slice HBM view store (6.24 us/64 KiB) is >8x slower than reverse read."""
    m = Machine()
    st = laws.strided_view_transfer_us(m, 65_536, slice_stride_bytes=128, is_store=True)
    rd = laws.strided_view_transfer_us(m, 65_536, slice_stride_bytes=128, is_store=False)
    assert st.latency_us == pytest.approx(6.24, abs=1e-6)
    assert rd.latency_us == pytest.approx(0.75, abs=1e-6)
    assert st.asymmetry_ratio > 8.0

    src = ShapeTemplate(Space.DM, "bf16", (("Rows", 256), ("C", 128)), (), 256, 128, False, 65_536)
    dst = ShapeTemplate(Space.HBM, "bf16", (("Rows", 256), ("C", 128)), (), 256, 128, False, 65_536)
    opt = translayout.resolve(src, dst, m)
    assert opt is not None and opt.mode == "dma_store"
    assert opt.total_us == pytest.approx(6.24, abs=1e-6)


def test_switch_ring_and_trf_half_contention_guards_and_fragmentation() -> None:
    """Overlapping Main/Sub switch or same-half TRF adds penalty; disjoint halves stay clean."""
    m = Machine()
    sw_hit = laws.switch_ring_contention_us(m, 4.0, 2.31, 2.31, exposed_bcast_count=2)
    assert sw_hit.has_contention and sw_hit.penalty_us == pytest.approx(m.switch_ring_contention_us)
    assert sw_hit.exposed_bcast_us == pytest.approx(2.0 * m.exposed_custom_bcast_256_us)

    trf_same = laws.trf_half_contention_us(m, 0, 0, 3.0)
    trf_disjoint = laws.trf_half_contention_us(m, 0, 1, 3.0)
    trf_dual_wr = laws.trf_half_contention_us(m, 0, 1, 3.0, concurrent_writes=True)
    assert trf_same.has_hazard and trf_same.penalty_us == pytest.approx(m.trf_write_contention_us)
    assert not trf_disjoint.has_hazard and trf_disjoint.penalty_us == 0.0
    assert trf_dual_wr.has_hazard and trf_dual_wr.reason == "simultaneous_trf_write"

    # Separate 4 KiB + 2 KiB buffers fragment aligned 32 KiB slots; fused 6 KiB keeps one free.
    frag = laws.check_trf_allocation(m, (4.0, 2.0), required_aligned_slot_kib=32.0)
    fused = laws.check_trf_allocation(m, (6.0,), required_aligned_slot_kib=32.0)
    assert not frag.fits_aligned_slot and frag.reason == "split_frag"
    assert fused.fits_aligned_slot and fused.free_aligned_slots == 1

    # Timeline simulation enforces switch-ring and same-half TRF contention penalties.
    ov_steps = (
        TimelineStep("main_sw", Engine.MAIN, 5.0, (), 0, 0, 1, 0, switch_active=True, trf_half=0),
        TimelineStep("sub_sw", Engine.SUB, 5.0, (), 0, 0, 1, 1, switch_active=True, trf_half=0),
    )
    clean_steps = (
        TimelineStep("main_sw", Engine.MAIN, 5.0, (), 0, 0, 1, 0, switch_active=True, trf_half=0),
        TimelineStep("sub_sw", Engine.SUB, 5.0, (0,), 0, 0, 1, 1, switch_active=True, trf_half=1),
    )
    tl_ov = simulate_timeline(ov_steps, m)
    tl_clean = simulate_timeline(clean_steps, m)
    assert tl_ov.contention_us == pytest.approx(
        m.switch_ring_contention_us + m.trf_write_contention_us
    )
    assert tl_clean.contention_us == 0.0
    assert tl_clean.makespan_us < tl_ov.makespan_us


def test_in_dm_fold_weight_packing_grp_fp8_and_loop_code_budget() -> None:
    """In-DM fold, folded weight packing, grouped-FP8, and PE code-budget unrolling work."""
    m = Machine()
    fold = laws.in_dm_substep_fold_choice(
        m, 65_536, 12.2, working_bytes_per_slice=16_384, extra_bcasts_saved=2
    )
    assert fold.fold_in_dm and fold.saved_us > 10.0

    two_p = laws.weight_packing_choice(m, 1_572_864, allow_prepack=False)
    folded = laws.weight_packing_choice(m, 1_572_864, allow_prepack=True)
    assert two_p.param_compat and not folded.param_compat
    assert folded.weight_bytes == two_p.weight_bytes // 2
    assert folded.total_us < two_p.total_us

    loops = (
        LoopCandidate("hot_band", trips=2, extra_code_bytes=4_000, hot=True),
        LoopCandidate("hot_score", trips=5, extra_code_bytes=8_000, hot=True),
        LoopCandidate("hot_huge", trips=8, extra_code_bytes=60_000, hot=True),
        LoopCandidate("cold_fallback", trips=36, extra_code_bytes=12_000, hot=False),
    )
    plan = laws.select_loop_unrolls(m, base_code_bytes=2_440_000, loops=loops)
    assert plan.fits_budget and plan.total_code_bytes <= m.pe_code_budget_bytes
    assert set(plan.unrolled) == {"hot_band", "hot_score"}
    assert set(plan.rolled) == {"hot_huge", "cold_fallback"}
    assert plan.saved_us == pytest.approx(5.0 * m.loop_barrier_drain_us)

    sh = ContractionShape(m=320, k=4096, n=4096, groups=1)
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 320, "K": 4096}), 2_621_440),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 4096, "N": 4096}),
            33_554_432,
            weight_bytes=33_554_432,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 320, "N": 4096}),
            2_621_440,
            contraction=sh,
        ),
        3: TensorSpec(3, "z", Space.DM, "bf16", FrozenMapping({"Rows": 320, "N": 4096}), 2_621_440),
    }
    ops = (
        Op(
            "proj_wp",
            "mm",
            OpRole.PROJ,
            (0, 1),
            (2,),
            shape=sh,
            attrs=FrozenMapping({"precisions": ("bf16", "grp_fp8"), "allow_weight_packing": True}),
        ),
        Op(
            "substep_ve",
            "ve",
            OpRole.VE,
            (2,),
            (3,),
            attrs=FrozenMapping({"in_dm_fold": True}),
        ),
    )
    prog = Program("six_axis_ops", (0, 1), (3,), ops, FrozenMapping(ts))
    doms = populate_candidates(prog, m)
    assert any("_grpfp8_" in c.name for c in doms["proj_wp"])
    assert any("_folded_" in c.name for c in doms["proj_wp"])
    assert any(c.name == "ve_in_dm_fold" for c in doms["substep_ve"])

    space = describe_search_space(prog, SearchSpec(machine=m))
    assert space.axes_covered() == frozenset(SearchAxis)
    assert len(six_axis_catalog(m)) >= 12
    assert all(b.single_wave_eligible for b in space.bindings)
    assert space.pe_code_budget_bytes == 2_460_000


def test_new_laws_preserve_machine_interval_monotonicity() -> None:
    """Every newly added hardware law satisfies law(lo) <= law(nom) <= law(hi)."""
    m = Machine(chips=4)
    pair = m.interval_pair()
    checks = (
        lambda x: laws.small_broadcast_choice(x, 96, overlap_dma_us=1.0).exposed_us,
        lambda x: laws.small_broadcast_choice(x, 96, overlap_dma_us=0.0).tdma_us,
        lambda x: laws.strided_view_transfer_us(x, 65_536, is_store=True).latency_us,
        lambda x: laws.strided_view_transfer_us(x, 65_536, is_store=False).latency_us,
        lambda x: (
            laws.switch_ring_contention_us(x, 4.0, 2.3, 2.0, exposed_bcast_count=1).penalty_us
        ),
        lambda x: laws.trf_half_contention_us(x, 0, 0, 2.0).penalty_us,
        lambda x: (
            laws.in_dm_substep_fold_choice(
                x, 65_536, 10.0, working_bytes_per_slice=16_384
            ).hbm_roundtrip_us
        ),
        lambda x: laws.weight_packing_choice(x, 1_572_864, allow_prepack=False).total_us,
    )
    for fn in checks:
        assert fn(pair.lo) <= fn(m) + 1e-12
        assert fn(m) <= fn(pair.hi) + 1e-12
