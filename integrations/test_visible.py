from pathlib import Path

import pytest
from integrations.visible import share


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("worker", "size", "expected"),
    [("gw0", 2, [2, 4]), ("gw1", 2, [5, 6]), ("gw2", 2, [7, 10]), ("gw3", 2, []), ("gw3", 1, [6])],
)
def test_worker_sees_its_share_of_numerically_sorted_chips(
    tmp_path: Path, worker: str, size: int, expected: list[int]
) -> None:
    for chip in (10, 4, 5, 6, 7, 2):
        (tmp_path / f"npu{chip}mgmt").touch()
        (tmp_path / f"npu{chip}pe0").touch()
    assert share(worker, size, tmp_path) == expected
