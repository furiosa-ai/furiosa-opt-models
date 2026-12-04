import pytest
from integrations.features import mark_unsupported


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    mark_unsupported("SGLang", items)
