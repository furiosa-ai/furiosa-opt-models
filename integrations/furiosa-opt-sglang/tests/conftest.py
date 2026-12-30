import pytest
from tests.integrations.features import FeatureTable

pytest_plugins = ["tests.integrations.conftest"]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    FeatureTable.load("SGLang").mark(items)
