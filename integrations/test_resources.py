import pytest
from integrations.resources import chip_ordinal, ports


@pytest.mark.cpu
def test_workers_get_disjoint_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FURIOSA_TEST_CHIPS", "2")
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    first = chip_ordinal(), ports()
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw1")
    second = chip_ordinal(), ports()
    assert first[0] + 2 == second[0]
    assert set(first[1]).isdisjoint(second[1])
