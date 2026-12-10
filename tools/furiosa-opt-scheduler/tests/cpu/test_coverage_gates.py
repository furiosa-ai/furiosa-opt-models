"""Contract tests for search coverage, additive resource floors, scoped bounds, and gates."""

from __future__ import annotations

import math

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler.cost.coverage import (
    GapSplit,
    ResourceFloor,
    ScopedBound,
    ScopeVerdict,
    SearchAxis,
    SearchCoverage,
    StepCoverage,
)
from furiosa_opt_scheduler.cost.diagnose import Admission, Phase, ScopeBlock, Step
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
from furiosa_opt_scheduler.search.proof.cert import HierarchicalCertificate, ProofCertificate


def make_step() -> Step:
    front = Phase("front", 50.0, 55.0, 90.0, 95.0, 100.0, noise=1.0)
    tail = Phase("tail", 20.0, 22.0, 30.0, 31.0, 32.0, noise=1.0)
    return Step.run((front, tail))


def test_coverage_presets() -> None:
    """Single-stream coverage omits parallelism and step overlap; full coverage is global."""
    single = SearchCoverage.single_stream()
    assert not single.is_global
    assert single.has(SearchAxis.LEAF_TILING)
    assert single.has(SearchAxis.RESIDENCY_FUSION)
    assert single.missing_axes == frozenset((SearchAxis.PARALLELISM, SearchAxis.STEP_OVERLAP))

    full = SearchCoverage.full()
    assert full.is_global
    assert not full.missing_axes
    assert full.has(SearchAxis.PARALLELISM)
    assert full.has(SearchAxis.STEP_OVERLAP)


def test_floor_additivity() -> None:
    """Additive engine work vector keeps L_work monotonic while serial execution exceeds L_work."""
    work_f = ResourceFloor(main_us=30.0, sub_us=5.0, dma_us=40.0, collective_us=10.0)
    work_g = ResourceFloor(main_us=29.4, sub_us=8.0, dma_us=12.0, collective_us=15.0)
    joined = work_f + work_g

    assert joined.main_us == pytest.approx(59.4)
    assert joined.sub_us == pytest.approx(13.0)
    assert joined.dma_us == pytest.approx(52.0)
    assert joined.collective_us == pytest.approx(25.0)
    assert joined.total_us == pytest.approx(59.4)

    serial_us = work_f.total_us + work_g.total_us
    assert joined.total_us <= serial_us
    assert serial_us == pytest.approx(69.4)
    assert serial_us > joined.total_us


def test_floor_dominant() -> None:
    """Engine-LB parsing normalizes names, picks the dominant engine, and rejects bad inputs."""
    floor = ResourceFloor.from_engine_lbs({"Main": 12.0, "DMA": 48.5, "Sub": 9.0, "Sync": 99.0})
    assert floor.dominant_engine == "DMA"
    assert floor.total_us == pytest.approx(48.5)

    lower = ResourceFloor.from_engine_lbs({"collective": 33.0, "main": 10.0})
    assert lower.dominant_engine == "Collective"
    assert lower.total_us == pytest.approx(33.0)

    with pytest.raises(ValueError):
        ResourceFloor(main_us=-1.0)
    with pytest.raises(ValueError):
        ResourceFloor(dma_us=math.nan)


def test_gap_telescoping() -> None:
    """ScopedBound.split accounts for measured - L_work exactly across three additive terms."""
    floor = ResourceFloor(main_us=59.4, dma_us=42.0)
    bound = ScopedBound(
        floor=floor,
        graph_lb_us=111.5,
        graph_ub_us=118.0,
        coverage=SearchCoverage.single_stream(),
    )
    split: GapSplit = bound.split(126.4)
    rebuilt = split.barrier_gap_us + split.solver_gap_us + split.impl_gap_us
    assert split.work_floor_us == pytest.approx(59.4)
    assert split.barrier_gap_us == pytest.approx(52.1)
    assert split.solver_gap_us == pytest.approx(6.5)
    assert split.impl_gap_us == pytest.approx(8.4)
    assert split.total_gap_us == pytest.approx(67.0)
    assert rebuilt == pytest.approx(split.total_gap_us)


def test_overlap_trigger() -> None:
    """step_overlap_missing flags serial_ratio > 1.20x only when STEP_OVERLAP is closed."""
    floor = ResourceFloor(main_us=59.4)
    closed = ScopedBound(floor, 111.5, 115.0, SearchCoverage.single_stream())
    assert closed.serial_ratio == pytest.approx(111.5 / 59.4)
    assert closed.step_overlap_missing
    assert closed.split(120.0).step_overlap_missing

    opened = ScopedBound(floor, 56.7, 76.9, SearchCoverage.full())
    assert opened.serial_ratio == pytest.approx(56.7 / 59.4)
    assert not opened.step_overlap_missing
    assert not opened.split(78.4).step_overlap_missing

    open_high = ScopedBound(floor, 111.5, 115.0, SearchCoverage.full())
    assert not open_high.step_overlap_missing

    tight = ScopedBound(floor, 70.0, 72.0, SearchCoverage.single_stream())
    assert tight.serial_ratio < 1.20
    assert not tight.step_overlap_missing


def test_blocks_target() -> None:
    """blocks_target fires iff L_work <= target < L_graph with a closed graph axis."""
    floor = ResourceFloor(main_us=59.4)
    closed = ScopedBound(floor, 111.5, 118.0, SearchCoverage.single_stream())
    assert closed.blocks_target(78.4)
    assert closed.blocks_target(59.4)
    assert not closed.blocks_target(50.0)
    assert not closed.blocks_target(111.5)
    assert not closed.blocks_target(120.0)

    opened = ScopedBound(floor, 111.5, 118.0, SearchCoverage.full())
    assert not opened.blocks_target(78.4)


def test_bound_validation() -> None:
    """ScopedBound rejects inverted bounds and negative or non-finite numbers."""
    floor = ResourceFloor(main_us=10.0)
    cov = SearchCoverage.single_stream()
    with pytest.raises(ValueError):
        ScopedBound(floor, 20.0, 15.0, cov)
    with pytest.raises(ValueError):
        ScopedBound(floor, -1.0, 10.0, cov)
    bound = ScopedBound(floor, 12.0, 14.0, cov)
    with pytest.raises(ValueError):
        bound.split(-0.1)
    with pytest.raises(ValueError):
        bound.blocks_target(math.inf)


def test_scope_partial() -> None:
    """StepCoverage flags PARTIAL_SCOPE when prologue or epilogue ops exceed the threshold."""
    step_ops = {"embed": 12.0, "attn": 50.0, "mlp": 60.0, "lm_head": 18.0}
    audit = StepCoverage.audit(("attn", "mlp"), step_ops, max_uncovered_ratio=0.05)
    assert audit.verdict == ScopeVerdict.PARTIAL_SCOPE
    assert audit.uncovered_ops == frozenset(("embed", "lm_head"))
    assert audit.covered_us == pytest.approx(110.0)
    assert audit.uncovered_us == pytest.approx(30.0)
    assert audit.total_us == pytest.approx(140.0)
    assert audit.uncovered_ratio == pytest.approx(30.0 / 140.0)


def test_scope_full() -> None:
    """StepCoverage passes FULL_STEP when all ops are modeled or uncovered share is within cap."""
    step_ops = {"embed": 2.0, "attn": 50.0, "mlp": 48.0}
    full = StepCoverage.audit(("embed", "attn", "mlp"), step_ops)
    assert full.verdict == ScopeVerdict.FULL_STEP
    assert not full.uncovered_ops
    assert full.uncovered_ratio == pytest.approx(0.0)

    within = StepCoverage.audit(("attn", "mlp"), step_ops, max_uncovered_ratio=0.05)
    assert within.verdict == ScopeVerdict.FULL_STEP
    assert within.uncovered_ratio == pytest.approx(0.02)

    with pytest.raises(ValueError):
        StepCoverage.audit(("attn",), {})
    with pytest.raises(ValueError):
        StepCoverage.audit(("attn",), step_ops, max_uncovered_ratio=1.5)


def test_reject_partial() -> None:
    """Step.admit_scoped rejects local claims when whole-step coverage is PARTIAL_SCOPE."""
    step = make_step()
    bound = ScopedBound(ResourceFloor(main_us=59.4), 56.7, 76.9, SearchCoverage.full())
    partial = StepCoverage.audit(("front",), {"front": 100.0, "epilogue": 25.0})

    res = step.admit_scoped(("front",), 20.0, bound, target_us=78.4, scope=partial)
    assert not res.admitted
    assert res.block == ScopeBlock.PARTIAL_SCOPE
    assert res.reason == "partial_step_scope"
    assert res.base is None


def test_reject_barrier() -> None:
    """Step.admit_scoped rejects leaf patching when L_work <= target < L_graph with closed axes."""
    step = make_step()
    bound = ScopedBound(ResourceFloor(main_us=59.4), 111.5, 118.0, SearchCoverage.single_stream())
    full = StepCoverage.audit(("front", "tail"), {"front": 100.0, "tail": 32.0})

    res = step.admit_scoped(("front",), 20.0, bound, target_us=78.4, scope=full)
    assert not res.admitted
    assert res.block == ScopeBlock.OPEN_GRAPH_AXIS
    assert res.reason == "open_graph_axis_first"
    assert res.missing_axes == frozenset((SearchAxis.PARALLELISM, SearchAxis.STEP_OVERLAP))
    assert res.base is None


def test_admit_open() -> None:
    """Once STEP_OVERLAP is open and L_graph <= target, admit_scoped delegates to Amdahl."""
    step = make_step()
    open_cov = SearchCoverage(
        frozenset((SearchAxis.LEAF_TILING, SearchAxis.RESIDENCY_FUSION, SearchAxis.STEP_OVERLAP))
    )
    bound = ScopedBound(ResourceFloor(main_us=59.4), 56.7, 76.9, open_cov)
    full = StepCoverage.audit(("front", "tail"), {"front": 100.0, "tail": 32.0})

    ok = step.admit_scoped(("front",), 20.0, bound, target_us=78.4, scope=full)
    assert ok.admitted
    assert ok.block == ScopeBlock.NONE
    assert ok.base is not None and ok.base.status == Admission.OK

    too_high = step.admit_scoped(("front",), 80.0, bound, target_us=78.4, scope=full)
    assert not too_high.admitted
    assert too_high.block == ScopeBlock.NONE
    assert too_high.base is not None and too_high.base.status == Admission.AMDAHL


def test_solve_flat() -> None:
    """ScopedBound.from_certificate consumes a real flat fos.solve ProofCertificate."""
    sh = ContractionShape(64, 512, 512, fp8=True, sharded=True)
    ts = {
        0: TensorSpec(0, "a", Space.DM, "fp8", FrozenMapping({"Rows": 64, "K": 512}), 32768),
        1: TensorSpec(
            1, "w", Space.HBM, "fp8", FrozenMapping({"K": 512, "N": 512}), 262144, 262144
        ),
        2: TensorSpec(
            2, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65536, 0, sh
        ),
    }
    prog = Program(
        "flat_mm",
        (0, 1),
        (2,),
        (Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    sol = fos.solve(prog, fos.SearchSpec())
    assert isinstance(sol.certificate, ProofCertificate)
    bound = ScopedBound.from_certificate(sol.certificate, SearchCoverage.single_stream())
    assert bound.floor.total_us <= bound.graph_lb_us + 1e-6
    assert bound.graph_lb_us <= bound.graph_ub_us + 1e-6
    split = bound.split(bound.graph_ub_us + 2.5)
    rebuilt = split.barrier_gap_us + split.solver_gap_us + split.impl_gap_us
    assert rebuilt == pytest.approx(split.total_gap_us)


def test_solve_loop() -> None:
    """ScopedBound.from_certificate consumes a real hierarchical fos.solve certificate."""
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 65536)
        for i in range(4)
    }
    body = Op("ve0", "ve", OpRole.VE, (1,), (2,))
    fold = Fold("blk", "L", 2, (0,), (1,), (2,), (3,), (body,), max_back_edge_pages=4)
    prog = Program("loop_ve", (0,), (3,), (fold,), FrozenMapping(ts))
    sol = fos.solve(prog, fos.SearchSpec())
    assert isinstance(sol.certificate, HierarchicalCertificate)
    bound = ScopedBound.from_certificate(sol.certificate, SearchCoverage.single_stream())
    assert bound.graph_lb_us == pytest.approx(sol.lower_bound_us)
    assert bound.graph_ub_us == pytest.approx(sol.upper_bound_us)
    assert bound.floor.total_us >= 0.0


def test_public_exports() -> None:
    """Top-level exports preserve existing six-axis SearchAxis while exposing coverage types."""
    assert fos.SearchAxis is not fos.cost.SearchAxis
    assert fos.cost.SearchAxis is fos.coverage.SearchAxis
    assert fos.ScopedBound is ScopedBound
    assert fos.StepCoverage is StepCoverage
    assert fos.ResourceFloor is ResourceFloor
    assert fos.ScopeBlock is ScopeBlock
