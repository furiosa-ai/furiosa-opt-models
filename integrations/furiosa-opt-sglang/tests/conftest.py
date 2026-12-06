import json
from pathlib import Path
from typing import Final, cast

import pytest
from integrations.features import mark_unsupported

_INVENTORY: Final = cast(
    "dict[str, object]",
    json.loads((Path(__file__).resolve().parents[3] / "docs/models/inventory.json").read_text()),
)
_REVISIONS: Final[dict[str, str]] = {
    cast("str", row["id"]): cast("str", row["revision"])
    for row in (
        *cast("list[dict[str, object]]", _INVENTORY["models"]),
        *cast("list[dict[str, object]]", _INVENTORY.get("fixtures", [])),
    )
}


def revision_of(checkpoint: str) -> str:
    """The immutable commit SHA pinned in the inventory for `checkpoint`."""
    return _REVISIONS[checkpoint]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    mark_unsupported("SGLang", items)
