import pytest

from furiosa_opt_scheduler.ir.plan import PlanError
from furiosa_opt_scheduler.optimization.csp.modulo import schedule
from furiosa_opt_scheduler.structures.cycle import Cycle, Job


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
