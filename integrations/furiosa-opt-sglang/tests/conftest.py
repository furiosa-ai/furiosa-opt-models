import pytest
from integrations.conftest import INVENTORY
from integrations.features import FeatureTable


def revision_of(checkpoint: str) -> str:
    """The immutable commit SHA pinned in the inventory for `checkpoint`."""
    return INVENTORY.revision(checkpoint)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    FeatureTable.load("SGLang").mark(items)
