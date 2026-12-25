"""TDD tests for O(1) bottom-up steady-state loop folding over resolved VISA statement trees."""

from __future__ import annotations

import time

import pytest

from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.cost.visa_events import Unroller, build_event_graph, takes_then
from furiosa_opt_scheduler.cost.visa_fold import (
    FoldedCost,
    Folder,
    FoldGraph,
    FoldSpan,
    price_resolved_stmts,
    simulate_folded,
)
from furiosa_opt_scheduler.cost.visa_fold_graph import Composer
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.visa.program import (
    ProgBranch,
    ProgCmd,
    ProgFor,
    ProgStmt,
    VisaProgram,
)
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.direct import optimize_visa_program

MIB = 1 << 20
MACHINE = Machine()


def dpe(macs: int = 2_000_000_000) -> wk.Dpe:
    return wk.Dpe("dpe", macs, Scalar.BF16, ComputeUnit.MAIN, rows=64, uses_ve=False)


def read(size: int, channel: Engine = Engine.TDMA) -> wk.Hbm:
    assert channel is Engine.TDMA or channel is Engine.PDMA
    return wk.Hbm("read", size, 256, HbmDirection.READ, channel)


def ve(unit: ComputeUnit = ComputeUnit.MAIN, ops: int = 50_000_000) -> wk.Ve:
    return wk.Ve("ve", ops, 0, unit)


def reference_cost(
    stmts: tuple[ProgStmt, ...],
    runtime: dict[int, bool] | None = None,
) -> FoldedCost:
    """Computes exact unrolled ground truth via `build_event_graph` + `simulate_fluid`."""
    prog = VisaProgram("ref", MACHINE.chips, (), stmts)
    built = build_event_graph(prog, {}, runtime)
    assert isinstance(built, Ok), built
    sim = simulate_fluid(built.value, MACHINE)
    assert isinstance(sim, Ok), sim
    spans, total = sim.value
    busy = dict.fromkeys(Engine, 0.0)
    for span in spans:
        busy[span.engine] += (span.end.midpoint - span.start.midpoint).microseconds
    return FoldedCost(total, tuple(busy.items()), built.value.memory.dm)


def assert_cost_matches(
    got: FoldedCost, ref: FoldedCost, *, rel: float = 1e-6, busy_rel: float | None = None
) -> None:
    """Asserts makespan bounds, per-engine busy microseconds, and exact DM match `ref`."""
    assert got.total.lower.microseconds == pytest.approx(ref.total.lower.microseconds, rel=rel)
    assert got.total.upper.microseconds == pytest.approx(ref.total.upper.microseconds, rel=rel)
    assert got.total.midpoint.microseconds == pytest.approx(
        ref.total.midpoint.microseconds, rel=rel
    )
    assert got.dm_bytes == ref.dm_bytes
    got_busy, ref_busy = dict(got.busy), dict(ref.busy)
    assert set(got_busy) == set(ref_busy)
    b_tol = rel if busy_rel is None else busy_rel
    for engine in Engine:
        assert got_busy[engine] == pytest.approx(ref_busy[engine], rel=b_tol, abs=1e-9)


def test_1d_pipelined_loop_matches_unrolled_fluid() -> None:
    """Given a 20-trip TDMA||MAIN pipelined loop, folding matches full unrolling within 1e-6."""
    body = (
        ProgCmd(1, "load", (), (read(12 * MIB),), uses=(100,), defs=(1,), dm_bytes=12 * MIB),
        ProgCmd(2, "mac", (), (dpe(1_200_000_000),), uses=(1,), defs=(2,), dm_bytes=2 * MIB),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "in", (), (), defs=(100,), dm_bytes=0),
        ProgFor(0, 20, body, ()),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    assert_cost_matches(got.value, reference_cost(stmts))


def test_1d_compute_bound_phase_beating_loop_stays_within_half_percent() -> None:
    """When fast TDMA beats against MAIN launch on DM port, folding stays within 0.5%."""
    body = (
        ProgCmd(1, "load", (), (read(4 * MIB),), uses=(100,), defs=(1,), dm_bytes=4 * MIB),
        ProgCmd(2, "mac", (), (dpe(1_200_000_000),), uses=(1,), defs=(2,), dm_bytes=2 * MIB),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "in", (), (), defs=(100,), dm_bytes=0),
        ProgFor(0, 20, body, ()),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    assert_cost_matches(got.value, reference_cost(stmts), rel=5e-3)
    fixed = optimize_visa_program(VisaProgram("fixed", 1, (), stmts), MACHINE)
    assert isinstance(fixed, Ok)
    assert fixed.value.total == reference_cost(stmts).total


def test_switch_overlap() -> None:
    """Choices must preserve contention between a streamed fetch and concurrent reductions."""
    fetch = wk.Switch("fetch", 512 * 4096, 32, "Broadcast01", 1, 4096, slice1=32)
    score = wk.Dpe("score", 2_684_354_560, Scalar.BF16, ComputeUnit.MAIN, fetch=fetch)
    reduce = wk.Ve("reduce", 655360, 1, ComputeUnit.SUB, inter_slice=True)
    body = (
        ProgCmd(0, "load", (), (read(4 * MIB),), defs=(1,)),
        ProgCmd(1, "score", (), (score.mapped(MACHINE.chip, 8),), uses=(1,), defs=(2,)),
        ProgCmd(2, "reduce", (), (reduce,), uses=(2,)),
    )
    stmts = (ProgFor(0, 20, body),)
    choice = ProgBranch("pipeline", None, stmts, stmts)
    selected = optimize_visa_program(VisaProgram("select", 1, ("pipeline",), (choice,)), MACHINE)
    assert isinstance(selected, Ok)
    assert selected.value.total == reference_cost(stmts).total


def test_1d_serialized_war_loop_preserves_makespan_and_engine_busy() -> None:
    """Given a 20-trip WAR-serialized loop, makespan and non-inflated TDMA busy match unrolled."""
    body = (
        ProgCmd(2, "load", (), (read(2 * MIB),), uses=(100,), mutates=(10,)),
        ProgCmd(3, "mac", (), (dpe(2_000_000_000),), uses=(10,), mutates=(11,)),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "buf", (), (), defs=(10,), dm_bytes=2 * MIB),
        ProgCmd(1, "acc", (), (), defs=(11,), dm_bytes=2 * MIB),
        ProgFor(0, 20, body, ((10, 10, 10), (11, 11, 11))),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    assert_cost_matches(got.value, reference_cost(stmts))


def test_2d_nested_pipelined_loop_matches_unrolled_fluid() -> None:
    """Given a 10x15 nested pipelined loop, bottom-up folding matches full unrolling within 1e-6."""
    inner_body = (
        ProgCmd(1, "load", (), (read(12 * MIB),), uses=(100,), defs=(1,), dm_bytes=12 * MIB),
        ProgCmd(2, "mac", (), (dpe(1_200_000_000),), uses=(1,), defs=(2,), dm_bytes=2 * MIB),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "in", (), (), defs=(100,), dm_bytes=0),
        ProgFor(0, 10, (ProgFor(1, 15, inner_body, ()),), ()),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    assert_cost_matches(got.value, reference_cost(stmts), rel=1e-6, busy_rel=5e-3)


def test_2d_nested_ve_loop_matches_unrolled_makespan_and_busy_to_1e6() -> None:
    """Given a 10x15 TDMA||VE nested loop, both makespan and per-engine busy match within 1e-6."""
    inner_body = (
        ProgCmd(1, "load", (), (read(12 * MIB),), uses=(100,), defs=(1,), dm_bytes=12 * MIB),
        ProgCmd(
            2, "ve", (), (ve(ComputeUnit.MAIN, 20_000_000),), uses=(1,), defs=(2,), dm_bytes=MIB
        ),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "in", (), (), defs=(100,), dm_bytes=0),
        ProgFor(0, 10, (ProgFor(1, 15, inner_body, ()),), ()),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    assert_cost_matches(got.value, reference_cost(stmts))


def test_2d_nested_loop_with_outer_pre_post_and_phi_matches_unrolled() -> None:
    """Given a 10x15 loop with outer pre/post ops and carried phi, folding matches unrolled."""
    inner_body = (
        ProgCmd(3, "ld", (), (read(12 * MIB),), uses=(20,), defs=(30,), dm_bytes=2 * MIB),
        ProgCmd(4, "mac", (), (dpe(1_000_000_000),), uses=(30,), mutates=(21,)),
    )
    outer_body = (
        ProgCmd(2, "pre", (), (read(MIB),), uses=(100,), defs=(20,), dm_bytes=MIB),
        ProgFor(1, 15, inner_body, ((21, 11, 21),)),
        ProgCmd(5, "post", (), (ve(ComputeUnit.MAIN, 10_000_000),), uses=(21,), mutates=(12,)),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "acc", (), (), defs=(11,), dm_bytes=4 * MIB),
        ProgCmd(1, "out", (), (), defs=(12,), dm_bytes=4 * MIB),
        ProgFor(0, 10, outer_body, ((11, 11, 11), (12, 12, 12))),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    assert_cost_matches(got.value, reference_cost(stmts), rel=1e-6, busy_rel=5e-3)


def test_peak_dm_conserves_outer_live_and_carried_phi_without_double_count() -> None:
    """Peak DM sums outer live buffers with inner peaks and never double-counts carried phi init."""
    body = (
        ProgCmd(2, "step", (), (read(16 * MIB),), uses=(100, 20), defs=(21,), dm_bytes=10 * MIB),
        ProgCmd(3, "tmp", (), (ve(),), uses=(21,), defs=(22,), dm_bytes=8 * MIB),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "outer", (), (), defs=(100,), dm_bytes=50 * MIB),
        ProgCmd(1, "init", (), (), defs=(10,), dm_bytes=10 * MIB),
        ProgFor(0, 12, body, ((20, 10, 21),)),
        ProgCmd(4, "tail", (), (ve(),), uses=(100, 20), defs=(30,), dm_bytes=4 * MIB),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    ref = reference_cost(stmts)
    assert_cost_matches(got.value, ref)
    assert got.value.dm_bytes == 70 * MIB


@pytest.mark.parametrize("trips", [0, 1, 2, 3])
def test_small_loops_preserve_exact_unrolled_cost(trips: int) -> None:
    """Loops with `trips <= 3` run through exact unrolling with zero approximation."""
    body = (
        ProgCmd(1, "load", (), (read(2 * MIB),), uses=(100,), defs=(1,), dm_bytes=2 * MIB),
        ProgCmd(2, "mac", (), (dpe(1_000_000_000),), uses=(1,), defs=(2,), dm_bytes=MIB),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "in", (), (), defs=(100,), dm_bytes=MIB),
        ProgFor(0, trips, body, ((5, 100, 2),)),
        ProgCmd(3, "out", (), (ve(),), uses=(5,), defs=(6,), dm_bytes=MIB),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    assert_cost_matches(got.value, reference_cost(stmts), rel=1e-12)


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("trips", range(7))
@pytest.mark.parametrize("initial", [10, 20])
def test_exit_rotation(width: int, trips: int, initial: int) -> None:
    """A rotation preserves each input's identity, including across consecutive runs."""
    phis = tuple((20 + i, initial + i, 20 + (i + 1) % width) for i in range(width))
    stmts = (ProgFor(0, trips, (), phis),)
    exact, folded = Unroller({}), Composer(takes_then)
    inputs = range(initial, initial + width)
    exact.slots(inputs)
    folded.slots(inputs)

    exact.walk(stmts, ())
    blocks = Folder(MACHINE, {}).fold_stmts(stmts)
    assert isinstance(blocks, Ok), blocks
    folded.walk(blocks.value)

    for lhs, _, _ in phis:
        assert folded.bound[lhs] == exact.bound[lhs]


def test_exit_sources() -> None:
    """A carried selection keeps both external inputs and distinct generations of a fresh result."""
    body = (ProgCmd(1, "load", (), (read(MIB),), defs=(30,)),)
    phis = ((20, 10, 21), (21, 11, 22), (22, 12, 23), (23, 13, 30), (20, 10, 10))
    stmts = (ProgFor(0, 5, body, phis),)
    blocks = Folder(MACHINE, {}).fold_stmts(stmts)
    assert isinstance(blocks, Ok), blocks
    folded = Composer(takes_then)
    folded.walk(blocks.value)
    assert set(folded.bound[10]) <= set(folded.bound[20])
    assert set(folded.bound[20]).isdisjoint(folded.slots((11, 12, 13)))
    assert len(folded.slots((20, 21, 22, 23))) == 5
    assert folded.bound[23] == folded.bound[30]


def test_gather_reuse() -> None:
    """The next table write waits for Gather while the previous result crosses the link."""
    store = wk.Hbm("store", 655360, 1280, HbmDirection.WRITE, Engine.TDMA)
    gather = wk.Hbm("gather", 655360, 1280, HbmDirection.GATHER, Engine.TDMA)
    send = wk.Link("peer", 655360, 2, wk.LinkKind.ALL_GATHER, Engine.PDMA)
    body = (
        ProgCmd(0, "store", (), (store,), mutates=(20,)),
        ProgCmd(1, "gather", (), (gather,), uses=(20,), defs=(30,)),
        ProgCmd(2, "mac", (), (dpe(500_000_000),), uses=(30,), defs=(31,)),
        ProgCmd(3, "send", (), (send,), uses=(31,)),
    )
    loop = (ProgFor(0, 8, body, ((20, 10, 20),)),)
    folder = Folder(Machine(chips=2), {})
    folded = folder.price(loop)
    exact = folder.run_flat(loop)
    assert isinstance(folded, Ok) and isinstance(exact, Ok)
    assert folded.value.total == exact.value[0]


def test_parallel_sibling_engine_overlaps_folded_loop() -> None:
    """An independent PDMA command runs concurrently with a folded MAIN-only loop."""
    loop_body = (
        ProgCmd(2, "ve", (), (ve(ComputeUnit.MAIN, 20_000_000),), uses=(1,), mutates=(2,)),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "a", (), (), defs=(1,), dm_bytes=MIB),
        ProgCmd(1, "b", (), (), defs=(2,), dm_bytes=MIB),
        ProgCmd(3, "peer", (), (read(8 * MIB, Engine.PDMA),), defs=(3,), dm_bytes=MIB),
        ProgFor(0, 15, loop_body, ((2, 2, 2),)),
        ProgCmd(4, "join", (), (ve(ComputeUnit.MAIN),), uses=(2, 3), defs=(4,), dm_bytes=MIB),
    )
    got = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(got, Ok), got
    assert_cost_matches(got.value, reference_cost(stmts))


def test_runtime_branch_honors_caller_binding_and_heavier_default() -> None:
    """Runtime branches inside folded loops select the bound arm or the heavier arm by default."""
    heavy = (ProgCmd(2, "h", (), (dpe(2_000_000_000),), uses=(1,), defs=(3,), dm_bytes=2 * MIB),)
    light = (
        ProgCmd(3, "l", (), (ve(ComputeUnit.MAIN, 5_000_000),), uses=(1,), defs=(4,), dm_bytes=MIB),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "in", (), (), defs=(1,), dm_bytes=MIB),
        ProgFor(0, 10, (ProgBranch(None, 7, light, heavy, ((5, 4, 3),)),), ()),
    )
    for runtime in (None, {7: True}, {7: False}):
        got = price_resolved_stmts(stmts, MACHINE, runtime)
        assert isinstance(got, Ok), got
        assert_cost_matches(got.value, reference_cost(stmts, runtime))


def test_cycle_in_folded_graph_returns_err() -> None:
    """A directed cycle in `FoldGraph` is rejected with an explicit `Err`."""
    nodes = (
        FoldSpan(Engine.MAIN, 10.0, 10.0, 10.0),
        FoldSpan(Engine.TDMA, 10.0, 10.0, 10.0),
    )
    cyclic = FoldGraph(nodes, ((0, 1), (1, 0)), (), 0)
    got = simulate_folded(cyclic)
    assert isinstance(got, Err)
    assert "cycle" in got.error.lower()


def test_huge_2d_nested_loop_evaluates_under_100ms() -> None:
    """Given a 1000x500 nested loop (500k iterations), O(1) folding completes in < 0.1 s."""
    inner_body = (
        ProgCmd(1, "load", (), (read(4 * MIB),), uses=(100,), defs=(1,), dm_bytes=4 * MIB),
        ProgCmd(2, "mac", (), (dpe(1_200_000_000),), uses=(1,), defs=(2,), dm_bytes=2 * MIB),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "in", (), (), defs=(100,), dm_bytes=MIB),
        ProgFor(0, 1000, (ProgFor(1, 500, inner_body, ()),), ()),
    )
    t0 = time.perf_counter()
    got = price_resolved_stmts(stmts, MACHINE)
    elapsed = time.perf_counter() - t0
    assert isinstance(got, Ok), got
    assert elapsed < 0.1, f"1000x500 folded pricing took {elapsed:.3f}s (>= 0.1s)"
    # Verify linear scaling against 2x500 and 3x500 ground-truth points.
    s2: tuple[ProgStmt, ...] = (stmts[0], ProgFor(0, 2, (ProgFor(1, 500, inner_body, ()),), ()))
    s3: tuple[ProgStmt, ...] = (stmts[0], ProgFor(0, 3, (ProgFor(1, 500, inner_body, ()),), ()))
    c2, c3 = (
        price_resolved_stmts(s2, MACHINE),
        price_resolved_stmts(s3, MACHINE),
    )
    assert isinstance(c2, Ok) and isinstance(c3, Ok)
    expected = c2.value.total.midpoint.microseconds + 998 * (
        c3.value.total.midpoint.microseconds - c2.value.total.midpoint.microseconds
    )
    assert got.value.total.midpoint.microseconds == pytest.approx(expected, rel=1e-9)


def test_direct_optimizer_prices_large_loop_fast_and_picks_faster_arm() -> None:
    """`optimize_visa_program` uses O(1) loop folding to select the faster arm in < 0.2 s."""
    fast = (ProgCmd(1, "sub", (), (ve(ComputeUnit.SUB, 20_000_000),), defs=(1,)),)
    slow = (ProgCmd(2, "main", (), (ve(ComputeUnit.MAIN, 20_000_000),), defs=(2,)),)
    body = (
        ProgCmd(0, "dpe", (), (dpe(1_000_000_000),), defs=(0,)),
        ProgBranch("ve_sub", None, fast, slow, ((3, 1, 2),)),
    )
    prog = VisaProgram("big", 1, ("ve_sub",), (ProgFor(0, 2000, body, ()),))
    t0 = time.perf_counter()
    got = optimize_visa_program(prog, MACHINE)
    elapsed = time.perf_counter() - t0
    assert isinstance(got, Ok), got
    assert elapsed < 0.2, f"optimize_visa_program took {elapsed:.3f}s"
    assert got.value.picks == (("ve_sub", True),)
    assert got.value.margins[0].margin_us > 0.0
