"""Nightly SGLang collection wires quantized checkpoints and dynamic feature witnesses."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from integrations.conftest import INVENTORY
from integrations.features import Collector, FeatureTable


def test_nightly_collects_quantized_witnesses(tmp_path: Path) -> None:
    """Nightly collection runs every text checkpoint and marks only FP8/NVFP4 ones quantized."""
    npu = Path(__file__).resolve().parents[1] / "npu"
    items = Collector.collect(
        [npu / "test_server_features.py", npu / "test_server.py"],
        tmp_path / "collected.json",
    )
    Collector.assert_quantized(items, "test_tokens_keep_bits")
    Collector.assert_quantized(items, "test_greedy_matches")
    greedy = {item.row_id for item in items if item.name == "test_greedy_matches"}
    assert greedy == {row["id"] for row in INVENTORY.task("text")}, greedy
    assert any(
        item.name == "test_embeddings_match_transformers"
        and not item.skipped
        and "Embeddings" in item.features
        for item in items
    ), "Expected at least one unskipped nightly item for test_embeddings_match_transformers"


@pytest.mark.parametrize("name", list(FeatureTable.load("SGLang")))
def test_follows_feature_table(name: str) -> None:
    """Feature collection skips unsupported rows with the documented reason."""

    class Item:
        def __init__(self) -> None:
            self.marks: list[pytest.Mark] = []

        def iter_markers(self, _name: str) -> list[SimpleNamespace]:
            return [SimpleNamespace(args=(name,), kwargs={})]

        def add_marker(self, mark: pytest.MarkDecorator) -> None:
            self.marks.append(mark.mark)

    item = Item()
    table = FeatureTable.load("SGLang")
    support = table[name]
    table.mark([cast("pytest.Item", cast("object", item))])
    skip = next((mark for mark in item.marks if mark.name == "skip"), None)
    assert (skip is None) == support.supported
    if skip is not None:
        assert skip.kwargs["reason"] == support.reason
