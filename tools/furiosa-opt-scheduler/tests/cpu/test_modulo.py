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
