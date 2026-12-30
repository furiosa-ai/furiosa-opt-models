from __future__ import annotations

import time

import pytest
from test_visa_fold import MACHINE, MIB, assert_cost_matches, dpe, read, reference_cost, ve

from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.cost.visa_events import Unroller, build_event_graph, takes_then
from furiosa_opt_scheduler.cost.visa_fold import (
    Folder,
    FoldGraph,
    FoldSpan,
    price_resolved_stmts,
    simulate_folded,
)
from furiosa_opt_scheduler.cost.visa_fold_graph import Composer
from furiosa_opt_scheduler.ir import work as wk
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


def test_sibling_overlap() -> None:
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


def test_runtime_branch() -> None:
    """Folded loops require the same reachable branch bindings as full replay."""
    heavy = (ProgCmd(2, "h", (), (dpe(2_000_000_000),), uses=(1,), defs=(3,), dm_bytes=2 * MIB),)
    light = (
        ProgCmd(3, "l", (), (ve(ComputeUnit.MAIN, 5_000_000),), uses=(1,), defs=(4,), dm_bytes=MIB),
    )
    stmts: tuple[ProgStmt, ...] = (
        ProgCmd(0, "in", (), (), defs=(1,), dm_bytes=MIB),
        ProgFor(0, 10, (ProgBranch(None, 7, light, heavy, ((5, 4, 3),)),), ()),
    )
    assert isinstance(price_resolved_stmts(stmts, MACHINE), Err)
    for runtime in ({7: True}, {7: False}):
        got = price_resolved_stmts(stmts, MACHINE, runtime)
        assert isinstance(got, Ok), got
        assert_cost_matches(got.value, reference_cost(stmts, runtime))


def test_folded_cycle() -> None:
    """A directed cycle in `FoldGraph` is rejected with an explicit `Err`."""
    nodes = (
        FoldSpan(Engine.MAIN, 10.0, 10.0, 10.0),
        FoldSpan(Engine.TDMA, 10.0, 10.0, 10.0),
    )
    cyclic = FoldGraph(nodes, ((0, 1), (1, 0)), (), 0)
    got = simulate_folded(cyclic)
    assert isinstance(got, Err)
    assert "cycle" in got.error.lower()


def test_nested_scaling() -> None:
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


def test_large_loop() -> None:
    fast = (ProgCmd(1, "sub", (), (ve(ComputeUnit.SUB, 20_000_000),), defs=(1,)),)
    slow = (ProgCmd(2, "main", (), (ve(ComputeUnit.MAIN, 20_000_000),), defs=(2,)),)
    body = (
        ProgCmd(0, "dpe", (), (dpe(1_000_000_000),), defs=(0,)),
        ProgBranch(None, 4, fast, slow, ((3, 1, 2),)),
    )
    stmts = (ProgFor(0, 2000, body, ()),)
    t0 = time.perf_counter()
    got = price_resolved_stmts(stmts, MACHINE, {4: 1})
    other = price_resolved_stmts(stmts, MACHINE, {4: 0})
    elapsed = time.perf_counter() - t0
    assert isinstance(got, Ok), got
    assert elapsed < 0.2
    assert isinstance(other, Ok) and got.value.total.midpoint < other.value.total.midpoint


def test_branch_join_barrier() -> None:
    """A CFG branch join drains in-flight work before commands after the merge can start."""
    dma = ProgCmd(0, "dma", (), (read(32 * MIB),), defs=(1,))
    arm = (ProgCmd(1, "arm", (), (ve(ComputeUnit.MAIN, 1_000_000),), defs=(2,)),)
    post = ProgCmd(2, "post", (), (ve(ComputeUnit.SUB, 1_000_000),), defs=(3,))
    stmts: tuple[ProgStmt, ...] = (dma, ProgBranch(None, 7, arm, (), ((4, 2, 1),)), post)
    built = build_event_graph(VisaProgram("br", 1, (), stmts), {}, {7: 1})
    assert isinstance(built, Ok), built
    sim = simulate_fluid(built.value, MACHINE)
    assert isinstance(sim, Ok), sim
    spans = sim.value[0]
    assert spans[2].start.lower >= spans[0].end.lower
    assert spans[2].start.upper >= spans[0].end.upper


def test_folded_hbm_rw_ceiling() -> None:
    """Concurrent HBM read and write spans in `simulate_folded` throttle to the HBM RW ceiling."""
    vol = float(64 * MIB)
    solo = vol / (MACHINE.chip.hbm.sequential.nominal * 1e-6)
    read_span = FoldSpan(Engine.TDMA, solo, solo, solo, hbm_read=vol)
    write_span = FoldSpan(Engine.PDMA, solo, solo, solo, hbm_write=vol)
    got = simulate_folded(FoldGraph((read_span, write_span), (), (), 0), MACHINE)
    assert isinstance(got, Ok), got
    tot = got.value[0]
    rw_floor = (2.0 * vol) / (MACHINE.chip.hbm.read_write.nominal * 1e-6)
    assert tot.midpoint.microseconds >= rw_floor * 0.95
    assert tot.midpoint.microseconds > solo * 2.5


def test_loop_carried_single_place_war() -> None:
    """Loop-carried SRAM slots enforce WAR edges; moving reads ahead cuts loop period."""
    init = (ProgCmd(0, "init", (), (read(32 * MIB),), defs=(10,), dm_bytes=32 * MIB),)
    late_body = (
        ProgCmd(1, "read_a", (), (ve(ComputeUnit.MAIN, 10_000_000),), uses=(20,), defs=(21,)),
        ProgCmd(2, "work", (), (dpe(2_000_000_000),), uses=(21,), defs=(22,)),
        ProgCmd(3, "read_b", (), (ve(ComputeUnit.MAIN, 10_000_000),), uses=(20, 22), defs=(23,)),
        ProgCmd(4, "next", (), (read(32 * MIB),), defs=(30,), dm_bytes=32 * MIB),
    )
    early_body = (
        ProgCmd(1, "read_a", (), (ve(ComputeUnit.MAIN, 10_000_000),), uses=(20,), defs=(21,)),
        ProgCmd(3, "read_b", (), (ve(ComputeUnit.MAIN, 10_000_000),), uses=(20, 21), defs=(23,)),
        ProgCmd(4, "next", (), (read(32 * MIB),), defs=(30,), dm_bytes=32 * MIB),
        ProgCmd(2, "work", (), (dpe(2_000_000_000),), uses=(23,), defs=(22,)),
    )
    late_stmts: tuple[ProgStmt, ...] = (*init, ProgFor(0, 8, late_body, ((20, 10, 30),)))
    early_stmts: tuple[ProgStmt, ...] = (*init, ProgFor(0, 8, early_body, ((20, 10, 30),)))

    built = build_event_graph(VisaProgram("war", 1, (), late_stmts), {})
    assert isinstance(built, Ok), built
    assert (3, 4) in built.value.edges

    late_ref, early_ref = reference_cost(late_stmts), reference_cost(early_stmts)
    late_fold, early_fold = (
        price_resolved_stmts(late_stmts, MACHINE),
        price_resolved_stmts(early_stmts, MACHINE),
    )
    assert isinstance(late_fold, Ok) and isinstance(early_fold, Ok)
    assert_cost_matches(late_fold.value, late_ref, rel=1e-3)
    assert_cost_matches(early_fold.value, early_ref, rel=1e-3)
    assert early_ref.total.midpoint.microseconds < late_ref.total.midpoint.microseconds - 100.0
    assert (
        early_fold.value.total.midpoint.microseconds
        < late_fold.value.total.midpoint.microseconds - 100.0
    )
