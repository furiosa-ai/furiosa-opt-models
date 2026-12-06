"""Nightly SGLang collection wires quantized checkpoints and dynamic feature witnesses."""

from pathlib import Path

from integrations.features import Collector


def test_nightly_collects_quantized_witnesses(tmp_path: Path) -> None:
    """Nightly collection wires FP8/NVFP4 marks to batch-invariance and greedy-match tests without
    marking BF16."""
    npu = Path(__file__).resolve().parents[1] / "npu"
    items = Collector.collect(
        [npu / "test_server_features.py", npu / "test_server.py"],
        tmp_path / "collected.json",
    )
    Collector.assert_quantized(items, "test_tokens_keep_bits")
    Collector.assert_quantized(items, "test_greedy_matches")
    assert any(
        item.name == "test_embeddings_match_transformers"
        and not item.skipped
        and "Embeddings" in item.features
        for item in items
    ), "Expected at least one unskipped nightly item for test_embeddings_match_transformers"
