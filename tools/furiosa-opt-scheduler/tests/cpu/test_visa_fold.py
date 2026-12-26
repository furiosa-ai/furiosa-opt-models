"""TDD tests for O(1) bottom-up steady-state loop folding over resolved VISA statement trees."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.cost.visa_events import build_event_graph
from furiosa_opt_scheduler.cost.visa_fold import (
    FoldedCost,
    price_resolved_stmts,
)
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.visa.program import (
    ProgCmd,
    ProgFor,
    ProgStmt,
    VisaProgram,
)
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Ok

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


def test_pipeline() -> None:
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


def test_compute_overlap() -> None:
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
    fixed = price_resolved_stmts(stmts, MACHINE, replay_limit=100)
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
    selected = price_resolved_stmts(stmts, MACHINE)
    assert isinstance(selected, Ok)
    assert selected.value.total == reference_cost(stmts).total


def test_serialized_writes() -> None:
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


def test_nested_pipeline() -> None:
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


def test_nested_vector() -> None:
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


def test_nested_recurrence() -> None:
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


def test_carried_storage() -> None:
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
def test_short_loop(trips: int) -> None:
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
