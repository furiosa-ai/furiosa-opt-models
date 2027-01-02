"""Register the harness's hooks and fixtures for this framework's tests."""

import pytest
from host import host  # noqa: F401
from serving import chips, plugin, server  # noqa: F401
from tests.integrations.features import FeatureTable

pytest_plugins = ["tests.integrations.conftest"]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    FeatureTable.load("SGLang").mark(items)
