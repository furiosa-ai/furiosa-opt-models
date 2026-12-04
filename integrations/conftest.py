import os
from pathlib import Path

import pytest
from integrations.visible import share

# An xdist worker sees only its share of the chips, from before any framework loads.
if (worker := os.environ.get("PYTEST_XDIST_WORKER")) and (
    chips := share(worker, int(os.environ.get("FURIOSA_TEST_CHIPS", "1")))
):
    os.environ["FURIOSA_VISIBLE_CHIPS"] = ",".join(map(str, chips))


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    # Marks are applied after import, but framework suites require wheels even to collect.
    if config.option.markexpr == "cpu" and collection_path.name == "tests":
        return True
    return None
