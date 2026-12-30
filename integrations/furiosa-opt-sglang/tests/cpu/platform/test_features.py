"""Nightly SGLang collection wires quantized checkpoints and dynamic feature witnesses."""

from pathlib import Path

from tests.integrations.conftest import INVENTORY
from tests.integrations.features import Collector


def test_nightly_collects_quantized_witnesses(tmp_path: Path) -> None:
    """Nightly collection runs every text checkpoint and marks only FP8/NVFP4 ones quantized."""
    npu = Path(__file__).resolve().parents[2] / "npu/decoder"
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
