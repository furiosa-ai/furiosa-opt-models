"""Nightly SGLang collection wires quantized checkpoints and dynamic feature witnesses."""

from pathlib import Path

from integrations.features import assert_quantized_witnesses, collect_nightly


def test_nightly_collects_quantized_witnesses(tmp_path: Path) -> None:
    """Nightly collection wires FP8/NVFP4 marks to batch-invariance and greedy-match tests without
    marking BF16."""
    directory = Path(__file__).resolve().parent
    items = collect_nightly(
        [directory / "test_server_features.py", directory / "test_server.py"],
        tmp_path / "collected.json",
    )
    assert_quantized_witnesses(items, "test_tokens_keep_bits")
    assert_quantized_witnesses(items, "test_greedy_matches")
    assert any(
        item.name == "test_embeddings_match_transformers"
        and not item.skipped
        and "Embeddings" in item.features
        for item in items
    ), "Expected at least one unskipped nightly item for test_embeddings_match_transformers"
