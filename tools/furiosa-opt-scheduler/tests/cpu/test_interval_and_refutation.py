"""Unit tests for Interval max-plus semiring, Machine.interval_pair, and refutation checks."""

from __future__ import annotations

from dataclasses import replace

import pytest

from furiosa_opt_scheduler import (
    DeltaInterval,
    DifferentialCheck,
    Interval,
    LawStatus,
    Machine,
    SearchSpec,
    SpanCheck,
    WindowCheck,
    WindowSample,
    prove_interval_bounds,
    solve,
)
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import laws
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.space.ops import populate_all


def test_interval_semiring_invariants_and_max_plus_monotonicity() -> None:
    """Interval enforces 0 <= lo <= hi and encloses add, max_with, scale, and signed diff."""
    with pytest.raises(ValueError, match="0.0 <= lo <= hi"):
        Interval(-0.1, 1.0)
    with pytest.raises(ValueError, match="0.0 <= lo <= hi"):
        Interval(5.0, 4.0)
    with pytest.raises(ValueError, match="finite"):
        Interval(0.0, float("inf"))
    with pytest.raises(ValueError, match="nonnegative"):
        Interval(1.0, 2.0).scale(-1.0)
    with pytest.raises(ValueError, match="lo <= hi"):
        DeltaInterval(2.0, -1.0)

    a = Interval(10.0, 14.0)
    b = Interval(8.0, 12.0)
    assert a.width == pytest.approx(4.0)
    assert a.mid == pytest.approx(12.0)
    assert a.relative_width == pytest.approx(4.0 / 12.0)
    assert Interval.point(0.0).relative_width == 0.0

    added = a.add(b)
    maxed = a.max_with(b)
    scaled = a.scale(2.5)
    diff = b.diff(a)
    assert diff == DeltaInterval(-6.0, 2.0)
    for x in (10.0, 11.7, 14.0):
        for y in (8.0, 9.5, 12.0):
            assert added.contains(x + y)
            assert maxed.contains(max(x, y))
            assert scaled.contains(2.5 * x)
            assert diff.contains(y - x)


def test_machine_interval_pair_monotonicity_across_primitive_laws() -> None:
    """Every primitive law satisfies law(lo) <= law(nominal) <= law(hi) under interval_pair()."""
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\)"):
        Machine(mac_rel_uncertainty=-0.01)
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\)"):
        Machine(dma_rel_uncertainty=1.0)

    m = Machine(chips=4)
    pair = m.interval_pair()
    samples = [
        lambda x: laws.mac(x, 64 * 4096 * 4096, fp8=True, tu_cmds=4),
        lambda x: laws.ve(x, 8192, sub=True),
        lambda x: laws.sfu(x, 4096, sub=True),
        lambda x: laws.sto_trf(x, 4.0, sub_strided=True),
        lambda x: laws.wy_chunk_recurrence(x, 128),
        lambda x: laws.gdn_decode_step(x, 16 * 1024 * 1024, 64).dma_us,
        lambda x: laws.gdn_decode_step(x, 16 * 1024 * 1024, 64).main_us,
        lambda x: laws.gather(x, 8 * 1024 * 1024, 64, trusted=False, slice_kib=96),
        lambda x: laws.gather(x, 8 * 1024 * 1024, random_512b=True),
        lambda x: laws.burst(x, 2 * 1024 * 1024, fanout=8, run_bytes=8),
        lambda x: laws.store(x, 1024 * 1024, 128, active_slices=32),
        lambda x: laws.broadcast(x, 256, 8, 16, mode="flits", sub=True),
        lambda x: laws.broadcast(x, 128, 1, 8, mode="tiles"),
        lambda x: laws.transpose(x, 1024, 2, 2, inner_stride_bytes=512, fetch_bytes=8, ppc=2),
        lambda x: laws.inter_transpose(x, 64, 8, 8),
        lambda x: laws.sram_tdma_copy(x, 2 * 1024 * 1024, cross_cluster=True),
        lambda x: laws.custom_broadcast(x, 16384, ring_size=256),
        lambda x: laws.pcie_pair(x, 4 * 1024 * 1024),
        lambda x: laws.pcie_p2p(x, 4 * 1024 * 1024, to_hbm=False),
        lambda x: laws.pcie_cross_pair(x, 4 * 1024 * 1024, 2),
        lambda x: laws.chip_reduce(x, 4 * 1024 * 1024, 2, 2, scatter=False),
        lambda x: laws.collective_topology_us(x, 4 * 1024 * 1024, "EP4"),
        lambda x: laws.tdma_chip_shuffle(x, 512 * 1024),
        lambda x: laws.pdma_hbm_shuffle(x, 512 * 1024),
        lambda x: laws.intra_node_shuffle_us(x, 512 * 1024).latency_us,
    ]
    for fn in samples:
        lo_v, nom_v, hi_v = fn(pair.lo), fn(m), fn(pair.hi)
        assert lo_v <= nom_v + 1e-12
        assert nom_v <= hi_v + 1e-12
    assert laws.mac(pair.lo, 64 * 4096 * 4096) < laws.mac(pair.hi, 64 * 4096 * 4096)
    assert laws.gather(pair.lo, 8 * 1024 * 1024) < laws.gather(pair.hi, 8 * 1024 * 1024)

    exact = Machine(
        mac_rel_uncertainty=0.0,
        dma_rel_uncertainty=0.0,
        collective_rel_uncertainty=0.0,
        switch_rel_uncertainty=0.0,
    )
    zpair = exact.interval_pair()
    assert zpair.lo == exact
    assert zpair.hi == exact


def test_prove_interval_bounds_encloses_flat_and_hierarchical_schedules() -> None:
    """prove_interval_bounds certifies l_phys <= u_lo <= u_nominal <= u_phys on flat and Fold IR."""
    sh = ContractionShape(64, 1024, 1024)
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "K": 1024}), 64 * 1024 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 1024, "N": 1024}),
            1024 * 1024 * 2,
            weight_bytes=1024 * 1024 * 2,
        ),
        2: TensorSpec(
            2,
            "h",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 64, "N": 1024}),
            64 * 1024 * 2,
            contraction=sh,
        ),
        3: TensorSpec(
            3, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "N": 1024}), 64 * 1024 * 2
        ),
    }
    body = (
        Op("proj0", "proj", OpRole.PROJ, (0, 1), (2,), shape=sh),
        Op("norm0", "norm", OpRole.NORM, (2,), (3,)),
    )
    flat = Program("flat_iv", (0, 1), (3,), body, FrozenMapping(ts))
    folded = Program(
        "fold_iv",
        (0, 1),
        (3,),
        (Fold("layers", "L", 3, (0,), (0,), (3,), (3,), body),),
        FrozenMapping(ts),
    )

    m = Machine(chips=4)
    for prog in (flat, folded):
        sol = solve(prog, SearchSpec(m))
        iv = prove_interval_bounds(prog, sol, m)
        assert iv.verified
        assert iv.l_phys_us <= iv.x_interval.lo + 1e-4
        assert iv.x_interval.lo <= sol.upper_bound_us + 1e-4
        assert sol.upper_bound_us <= iv.u_phys_us + 1e-4
        assert iv.physical_envelope == Interval(iv.l_phys_us, iv.u_phys_us)
        assert iv.suboptimality_bound_us == pytest.approx(iv.u_phys_us - iv.l_phys_us)

    zero_m = Machine(
        chips=4,
        mac_rel_uncertainty=0.0,
        dma_rel_uncertainty=0.0,
        collective_rel_uncertainty=0.0,
        switch_rel_uncertainty=0.0,
    )
    sol_z = solve(flat, SearchSpec(zero_m))
    iv_z = prove_interval_bounds(flat, sol_z, zero_m)
    assert iv_z.verified
    assert iv_z.x_interval.lo == pytest.approx(sol_z.upper_bound_us, rel=1e-4)
    assert iv_z.x_interval.hi == pytest.approx(sol_z.upper_bound_us, rel=1e-4)


def test_window_check_rejects_plus_14ms_minus_19ms_cancellation() -> None:
    """Opposite-sign window misses (+14 ms and -19 ms) immediately fail and report L1/WAPE."""
    w1 = WindowSample(
        "attn_window", Interval(19_000.0, 21_000.0), measured_us=35_000.0, noise_us=50.0
    )
    w2 = WindowSample(
        "mlp_window", Interval(49_000.0, 51_000.0), measured_us=30_000.0, noise_us=50.0
    )
    chk = WindowCheck.evaluate((w1, w2))
    assert not chk.passed
    assert chk.status == LawStatus.LOWER_LAW_REFUTED
    assert len(chk.violations) == 2
    assert {v.status for v in chk.violations} == {
        LawStatus.UPPER_LAW_REFUTED,
        LawStatus.LOWER_LAW_REFUTED,
    }
    assert chk.l1_abs_residual_us == pytest.approx(15_000.0 + 20_000.0)
    assert chk.wape == pytest.approx(35_000.0 / 65_000.0)

    upper_only = WindowCheck.evaluate((w1,))
    assert upper_only.status == LawStatus.UPPER_LAW_REFUTED

    ok = WindowCheck.evaluate(
        (
            WindowSample("w_ok_1", Interval(950.0, 1050.0), measured_us=1060.0, noise_us=20.0),
            WindowSample("w_ok_2", Interval(1900.0, 2100.0), measured_us=1890.0, noise_us=20.0),
        )
    )
    assert ok.passed
    assert ok.status == LawStatus.CONSISTENT
    assert not ok.violations

    with pytest.raises(ValueError, match="at least one window"):
        WindowCheck.evaluate(())


def test_span_check_wait_contaminated_vs_wait_free_semantics() -> None:
    """Raw hardware spans only check lower bound; wait_free=True also enforces the upper bound."""
    pred = Interval(100.0, 120.0)
    raw_delayed = SpanCheck.evaluate(
        "tu_delayed", pred, span_us=260.0, noise_us=5.0, wait_free=False
    )
    assert raw_delayed.passed
    assert raw_delayed.status == LawStatus.CONSISTENT
    assert raw_delayed.upper_margin_us is None

    raw_too_fast = SpanCheck.evaluate("tu_fast", pred, span_us=85.0, noise_us=5.0, wait_free=False)
    assert not raw_too_fast.passed
    assert raw_too_fast.status == LawStatus.LOWER_LAW_REFUTED

    wf_slow = SpanCheck.evaluate("tu_wf_slow", pred, span_us=140.0, noise_us=5.0, wait_free=True)
    assert not wf_slow.passed
    assert wf_slow.status == LawStatus.UPPER_LAW_REFUTED
    assert wf_slow.upper_margin_us is not None and wf_slow.upper_margin_us < 0.0

    wf_ok = SpanCheck.evaluate("tu_wf_ok", pred, span_us=123.0, noise_us=5.0, wait_free=True)
    assert wf_ok.passed
    assert wf_ok.status == LawStatus.CONSISTENT


def test_differential_check_abba_soundness_and_refutation() -> None:
    """ABBA delta outside [delta_lo - noise, delta_hi + noise] triggers DELTA_REFUTED."""
    base = Interval(1000.0, 1060.0)
    cand = Interval(850.0, 900.0)
    pred_delta = cand.diff(base)
    assert pred_delta == DeltaInterval(-210.0, -100.0)

    ok = DifferentialCheck.evaluate(pred_delta, delta_silicon_us=-160.0, abba_noise_us=15.0)
    assert ok.passed
    assert ok.status == LawStatus.CONSISTENT

    refuted = DifferentialCheck.evaluate(pred_delta, delta_silicon_us=-40.0, abba_noise_us=15.0)
    assert not refuted.passed
    assert refuted.status == LawStatus.DELTA_REFUTED

    abba_ok = DifferentialCheck.from_abba(pred_delta, (1020.0, 870.0, 875.0, 1025.0))
    assert abba_ok.passed
    abba_bad = DifferentialCheck.from_abba(pred_delta, (1020.0, 1005.0, 1010.0, 1025.0))
    assert abba_bad.status == LawStatus.DELTA_REFUTED


def test_high_row_sram_liveness_spills_legally_under_page_cap() -> None:
    """High-row DAG whose DM-only tensors exceed sram_pages still finds a verified legal plan."""
    rows, dim = 1024, 4096
    nb = rows * dim * 2
    sh = ContractionShape(rows, dim, dim)
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "K": dim}), nb),
        1: TensorSpec(
            1,
            "w1",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": dim, "N": dim}),
            dim * dim * 2,
            weight_bytes=dim * dim * 2,
        ),
        2: TensorSpec(
            2,
            "w2",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": dim, "N": dim}),
            dim * dim * 2,
            weight_bytes=dim * dim * 2,
        ),
        3: TensorSpec(
            3, "a", Space.DM, "bf16", FrozenMapping({"Rows": rows, "N": dim}), nb, contraction=sh
        ),
        4: TensorSpec(
            4, "b", Space.DM, "bf16", FrozenMapping({"Rows": rows, "N": dim}), nb, contraction=sh
        ),
        5: TensorSpec(5, "c", Space.DM, "bf16", FrozenMapping({"Rows": rows, "N": dim}), nb),
        6: TensorSpec(6, "y", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "N": dim}), nb),
    }
    ops = (
        Op("p1", "proj", OpRole.PROJ, (0, 1), (3,), shape=sh),
        Op("p2", "proj", OpRole.PROJ, (0, 2), (4,), shape=sh),
        Op("n1", "norm", OpRole.NORM, (3,), (5,)),
        Op("add", "add", OpRole.ADD, (4, 5), (6,)),
    )
    prog = Program("high_row_spill", (0, 1, 2), (6,), ops, FrozenMapping(ts))
    m = Machine(chips=4, sram_pages=6)
    sol = solve(prog, SearchSpec(m))
    assert sol.verdict.verified
    iv = prove_interval_bounds(prog, sol, m)
    assert iv.verified


def test_prove_interval_bounds_handles_heterogeneous_fold_entry_and_backedge_bridges() -> None:
    """Fold entry noop plus back-edge DMA bridge on the same op port verifies on lo/hi."""
    rows, dim = 64, 1024
    nb = rows * dim * 2
    sh = ContractionShape(rows, dim, dim)
    for init_space, carry_space in ((Space.DM, Space.HBM), (Space.HBM, Space.DM)):
        ts = {
            0: TensorSpec(
                0, "x_init", init_space, "bf16", FrozenMapping({"Rows": rows, "H": dim}), nb
            ),
            1: TensorSpec(
                1,
                "w",
                Space.HBM,
                "bf16",
                FrozenMapping({"K": dim, "N": dim}),
                dim * dim * 2,
                weight_bytes=dim * dim * 2,
            ),
            2: TensorSpec(2, "ci", init_space, "bf16", FrozenMapping({"Rows": rows, "H": dim}), nb),
            3: TensorSpec(
                3, "normed", Space.DM, "bf16", FrozenMapping({"Rows": rows, "K": dim}), nb
            ),
            4: TensorSpec(
                4,
                "co",
                carry_space,
                "bf16",
                FrozenMapping({"Rows": rows, "N": dim}),
                nb,
                contraction=sh,
            ),
            5: TensorSpec(5, "y", carry_space, "bf16", FrozenMapping({"Rows": rows, "N": dim}), nb),
        }
        body = (
            Op("blk.norm", "norm", OpRole.NORM, (2,), (3,)),
            Op("blk.proj", "proj", OpRole.PROJ, (3, 1), (4,), shape=sh),
        )
        fold = Fold("layers", "L", 3, (0,), (2,), (4,), (5,), body, max_back_edge_pages=4)
        prog = Program(
            f"hetero_fold_{init_space.value.lower()}",
            (0, 1),
            (5,),
            (fold,),
            FrozenMapping(ts),
        )
        m = Machine(chips=1)
        sol = solve(prog, SearchSpec(m))
        pack = populate_all(prog, m, chips=1)
        norm_c = next(c for c in pack.raw["blk.norm"] if c.in_cuts[0].space == init_space)
        proj_c = next(c for c in pack.raw["blk.proj"] if c.out_cuts[0].space == carry_space)
        chosen = FrozenMapping({"blk.norm": norm_c.name, "blk.proj": proj_c.name})
        rep = replay_program_primal(prog, chosen, pack.raw, m)
        assert rep.timeline is not None and not rep.errors
        cert = replace(
            sol.certificate,
            chosen=chosen,
            upper_bound_us=rep.timeline.makespan_us,
            edge_bridges=FrozenMapping(),
        )
        assert verify_certificate(prog, cert, pack.raw, m).verified
        iv = prove_interval_bounds(prog, replace(sol, certificate=cert), m)
        assert iv.verified
        assert iv.l_phys_us <= iv.x_interval.lo + 1e-4
        assert iv.x_interval.lo <= cert.upper_bound_us + 1e-4
        assert cert.upper_bound_us <= iv.u_phys_us + 1e-4
