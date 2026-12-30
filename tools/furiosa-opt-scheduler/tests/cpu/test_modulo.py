import json
import time

import pytest

from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.plan import PlanError
from furiosa_opt_scheduler.optimization.csp.modulo import schedule
from furiosa_opt_scheduler.optimization.csp.separation import separate
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.structures.cycle import Cycle, Job, Pool


def test_cycle_rounding() -> None:
    """Fractional PE cycles occupy a full tick even across the period boundary."""
    cycle = Cycle(
        jobs={"a": Job(locks=1, duration=501), "b": Job(locks=1, duration=499)}, capacity=0
    )
    clock = schedule(cycle, tick=500)
    assert clock.ii == 1500
    assert all(p.offset % 500 == 0 for p in clock.positions.values())
    cycle.verify(clock)


def test_slot_pressure() -> None:
    jobs = {
        "a": Job(locks=1, duration=5, size=7),
        "b": Job(locks=2, duration=4, deps={"a": 0}),
    }
    for capacity, expected in [(14, 5), (7, 9)]:
        cycle = Cycle(jobs=jobs, capacity=capacity)
        clock = schedule(cycle)
        assert clock.ii == expected
        cycle.verify(clock)
        with pytest.raises(PlanError):
            cycle.verify(clock.model_copy(update={"ii": expected - 1}))
    constrained = Cycle(jobs=jobs, capacity=14, registers=(Pool(sizes={"a": 4}, capacity=4),))
    assert schedule(constrained).ii == 9
    with pytest.raises(PlanError):
        constrained.verify(schedule(Cycle(jobs=jobs, capacity=14)))


def test_recurrence_bound() -> None:
    cycle = Cycle(
        jobs={
            "a": Job(locks=1, duration=5, deps={"b": 1}),
            "b": Job(locks=2, duration=4, deps={"a": 0}),
            "c": Job(locks=1, duration=3),
        },
        capacity=0,
    )
    clock = schedule(cycle)
    assert clock.ii == 9
    cycle.verify(clock)


def test_periodic_conflicts() -> None:
    """A feasible rejoin with two single-copy producers must not exhaust the order search."""
    cycle = Cycle(
        jobs={
            "a": Job(duration=15364, locks=130564, size=128),
            "b": Job(duration=4422, locks=1, deps={"a": 0}),
            "c": Job(duration=67670, locks=130, size=1024, deps={"b": 0}),
            "d": Job(duration=33955, locks=97, size=1, deps={"d": 1, "c": 0}, previous=("d",)),
            "e": Job(duration=397, locks=66, size=1, deps={"d": 0}, previous=("d",)),
            "f": Job(duration=36071, locks=99, size=1024, deps={"c": 0, "d": 0}),
            "g": Job(duration=33955, locks=98, size=1, deps={"f": 0}),
            "h": Job(
                duration=413, locks=66, size=1, deps={"h": 1, "g": 0, "e": 0}, previous=("h",)
            ),
            "i": Job(duration=16212, locks=130564, size=136),
            "j": Job(duration=4682, locks=1, deps={"i": 0}),
            "k": Job(duration=72309, locks=193, size=136, deps={"f": 0, "j": 0}),
            "l": Job(
                duration=4800, locks=66, size=136, deps={"l": 1, "k": 0, "e": 0}, previous=("l",)
            ),
        },
        capacity=3382,
        registers=(Pool(sizes={"b": 16, "j": 17}, capacity=64),),
    )
    clock = schedule(cycle)
    cycle.verify(clock)
    assert clock.ii == 249570


def test_cyclic_separation_tight_bounds() -> None:
    """Cyclic separation resolves multi-lock/pool cycles quickly with path-derived gap bounds."""
    jobs = {
        "load_a": Job(duration=12, locks=1, size=8),
        "load_b": Job(duration=12, locks=1, size=8),
        "dot_a": Job(duration=18, locks=2, size=8, deps={"load_a": 0}),
        "dot_b": Job(duration=18, locks=2, size=8, deps={"load_b": 0}),
        "vec_a": Job(duration=10, locks=4, size=4, deps={"dot_a": 0}),
        "vec_b": Job(duration=10, locks=4, size=4, deps={"dot_b": 0}),
        "merge": Job(
            duration=8,
            locks=6,
            size=4,
            deps={"vec_a": 0, "vec_b": 0, "merge": 1},
            previous=("merge",),
        ),
    }
    cycle = Cycle(
        jobs=jobs,
        capacity=80,
        depth=3,
        registers=(Pool(sizes={"load_a": 8, "load_b": 8}, capacity=32),),
    )
    t0 = time.perf_counter()
    ii = 44
    paths = cycle.distances(ii)
    assert paths is not None
    starts = separate(cycle, paths, ii)
    assert time.perf_counter() - t0 < 1.0
    assert starts is not None
    infeasible_paths = cycle.distances(20)
    if infeasible_paths is not None:
        assert separate(cycle, infeasible_paths, 20) is None


def test_multiregion_block_online_softmax_flatmap_fold() -> None:
    """Multi-region block combining Fold, FlatMap remap, and OnlineSoftmax solves and verifies."""
    tensors = [
        {"id": n, "axes": list(ax), "dtype": dt}
        for n, ax, dt in (
            ("x", ("Q", "H"), "bf16"),
            ("wq", ("H", "Heads", "D"), "bf16"),
            ("wk", ("H", "Heads", "D"), "bf16"),
            ("wv", ("H", "Heads", "D"), "bf16"),
            ("q", ("Q", "Heads", "D"), "bf16"),
            ("k", ("Q", "Heads", "D"), "bf16"),
            ("v", ("Q", "Heads", "D"), "bf16"),
            ("pos", ("K",), "i32"),
            ("keys", ("K", "Heads", "D"), "bf16"),
            ("values", ("K", "Heads", "D"), "bf16"),
            ("scores", ("Q", "Heads", "K"), "f32"),
            ("maximum", ("Q", "Heads"), "f32"),
            ("normalizer", ("Q", "Heads"), "f32"),
            ("sums", ("Q", "Heads", "D"), "f32"),
            ("attended", ("Q", "Heads", "D"), "bf16"),
            ("wo", ("Heads", "D", "H"), "bf16"),
            ("out", ("Q", "H"), "bf16"),
        )
    ]
    add = {"op": "+", "identity": 0}
    ops = [
        dict(
            id=i,
            kind="Fold",
            monoid=add,
            product="mul",
            inputs=list(inp),
            outputs=[out],
            reduce_axes=list(red),
            dtype=dt,
        )
        for i, inp, out, red, dt in (
            ("Query", ("x", "wq"), "q", ("H",), "bf16"),
            ("Key", ("x", "wk"), "k", ("H",), "bf16"),
            ("Value", ("x", "wv"), "v", ("H",), "bf16"),
            ("Score", ("q", "keys"), "scores", ("D",), "f32"),
            ("Out", ("attended", "wo"), "out", ("Heads", "D"), "bf16"),
        )
    ] + [
        dict(id="KeyRows", kind="FlatMap", inputs=["k", "pos"], outputs=["keys"], dtype="bf16"),
        dict(id="ValueRows", kind="FlatMap", inputs=["v", "pos"], outputs=["values"], dtype="bf16"),
        dict(
            id="Attention",
            kind="Fold",
            monoid={"op": "OnlineSoftmax", "identity": ["-inf", 0, 0]},
            inputs=["scores", "values"],
            outputs=["maximum", "normalizer", "sums"],
            reduce_axes=["K"],
            weight_dtype="bf16",
            dtype="f32",
        ),
        dict(
            id="Mean",
            kind="ZipWith",
            inputs=["sums", "normalizer"],
            outputs=["attended"],
            dtype="bf16",
            sfu=1,
        ),
    ]
    data = dict(chips=2, axes=dict(Q=1024, K=1024, H=256, Heads=4, D=64), tensors=tensors, ops=ops)
    graph = Graph.model_validate_json(json.dumps(data))
    result = solve(graph)
    assert isinstance(result, Certificate)
    Certificate.model_validate_json(result.model_dump_json()).verify(graph)
    assert len(result.plan.loops) >= 3
