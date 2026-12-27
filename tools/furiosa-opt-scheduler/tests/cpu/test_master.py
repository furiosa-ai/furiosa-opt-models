import pytest

from furiosa_opt_scheduler.optimization.csp import solve_benders
from furiosa_opt_scheduler.optimization.csp.benders import solve_serial
from furiosa_opt_scheduler.search.space.resources import Resources


def test_joint_optimum() -> None:
    costs = {(0, 0): None, (0, 1): 19, (1, 0): 11, (1, 1): 17}
    assert solve_benders(((1, 4), (1, 6)), lambda k: costs[k[0], k[1]]) == (1, 0)


def test_coupled_layout() -> None:
    bindings = (({"x": 0}, {"x": 1}), ({"x": 1}, {"x": 0}))

    def price(key: tuple[int, ...]) -> int:
        assert key[0] != key[1]
        return 10 + key[0]

    assert solve_benders(((1, 2), (3, 4)), price, bindings) == (0, 1)


def test_serial_bound() -> None:
    bindings = (({"x": 0}, {"x": 1}), ({"x": 1}, {"x": 0}))
    bounds = ((1, 4), (3, 1))
    prices = ((2, 7), (4, 12))
    assert solve_serial(bounds, prices, bindings) == (1, 0)


@pytest.mark.parametrize("field", Resources._fields)
def test_resource_tradeoff(field: str) -> None:
    baseline = Resources._make([3] * len(Resources._fields))
    cheaper = Resources._make([2] * len(Resources._fields))
    assert cheaper.dominates(baseline)
    assert not cheaper._replace(**{field: 4}).dominates(baseline)
