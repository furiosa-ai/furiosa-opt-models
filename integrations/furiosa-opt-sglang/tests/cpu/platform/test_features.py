"""Nightly SGLang collection wires quantized checkpoints and dynamic feature witnesses."""

from dataclasses import replace
from pathlib import Path
from typing import Final

from tests.integrations.features import Collector
from tests.integrations.inventory import INVENTORY

# Their loads refuse batch-invariant inference, so no server of theirs keeps bits.
VARYING: Final = {
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
}


def test_nightly_collects_quantized_witnesses(tmp_path: Path) -> None:
    """Nightly collection runs every text checkpoint and marks only FP8/NVFP4 ones quantized."""
    npu = Path(__file__).resolve().parents[2] / "npu/decoder"
    items = Collector.collect(
        [npu / f"test_{name}.py" for name in ("server_features", "server", "pooling")],
        tmp_path / "collected.json",
    )
    invariant = replace(
        INVENTORY,
        models=tuple(row for row in INVENTORY.models if row.get("architecture") not in VARYING),
    )
    Collector.assert_quantized(items, "test_tokens_keep_bits", inventory=invariant)
    Collector.assert_quantized(items, "test_greedy_matches")
    greedy = {item.row_id for item in items if item.name == "test_greedy_matches"}
    assert greedy == {row["id"] for row in INVENTORY.task("text")}, greedy
    assert any(
        item.name == "test_embeddings_match_transformers"
        and not item.skipped
        and "Embeddings" in item.features
        for item in items
    ), "Expected at least one unskipped nightly item for test_embeddings_match_transformers"
