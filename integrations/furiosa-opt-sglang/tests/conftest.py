import pytest
from integrations.features import features


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    cells = features("SGLang")
    for item in items:
        for mark in item.iter_markers("feature"):
            support = cells[mark.args[0]]
            if not support.supported:
                item.add_marker(pytest.mark.skip(reason=support.reason))
