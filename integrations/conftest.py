from pathlib import Path

import pytest


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    # Marks are applied after import, but framework suites require wheels even to collect.
    if config.option.markexpr == "cpu" and collection_path.name == "tests":
        return True
    return None
