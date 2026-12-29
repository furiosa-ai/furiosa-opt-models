import pytest

from furiosa_opt_scheduler.ir.plan import PlanError
from furiosa_opt_scheduler.optimization.csp.modulo import schedule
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
