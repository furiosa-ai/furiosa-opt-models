"""Documented vLLM serve flags and nightly collection contracts."""

from pathlib import Path

import pytest
from conftest import parse_flags, parse_options, prefix_caching_enabled
from integrations.features import assert_quantized_witnesses, collect_nightly
from pydantic import ValidationError


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--language-model-only"], {"language_model_only": True}),
        (["--no-language-model-only"], {"language_model_only": False}),
        (["--no-enable-prefix-caching"], {"enable_prefix_caching": False}),
        (
            ["--no-enable-prefix-caching", "--enable-prefix-caching"],
            {"enable_prefix_caching": True},
        ),
    ],
)
def test_parses_booleans(flags: list[str], expected: dict[str, bool]) -> None:
    """Documented boolean flags preserve their polarity and last occurrence."""
    assert parse_flags(flags) == expected
    parsed = parse_options(
        {"id": "checkpoint", "scope": "pr", "task": "text", "revision": "a" * 40}, flags
    )
    assert parsed == {"model": "checkpoint", "revision": "a" * 40, **expected}


def test_prefix_caching_follows_flag_parser() -> None:
    """Row prefix-cache filtering delegates to the shared flag parser."""
    base = {"id": "checkpoint", "scope": "pr", "task": "text", "revision": "a" * 40}
    assert prefix_caching_enabled(base) is True
    assert (
        prefix_caching_enabled(
            {
                **base,
                "serve": ["--no-enable-prefix-caching"],
            }
        )
        is False
    )


def test_preserves_pinned_revision() -> None:
    """Pinned inventory rows forward their revision into `LLM` options."""
    parsed = parse_options(
        {"id": "checkpoint", "scope": "nightly", "task": "text", "revision": "a" * 40}, []
    )
    assert parsed == {"model": "checkpoint", "revision": "a" * 40}


def test_refuses_unknown() -> None:
    """Unknown documented flags fail at the options boundary."""
    with pytest.raises(ValidationError):
        _ = parse_options(
            {"id": "checkpoint", "scope": "pr", "task": "text", "revision": "a" * 40},
            ["--no-unknown"],
        )


def test_nightly_collects_quantized_witnesses(tmp_path: Path) -> None:
    """Nightly collection wires FP8/NVFP4 marks to `test_greedy_matches` without marking BF16."""
    items = collect_nightly(
        [Path(__file__).resolve().with_name("test_generation.py")],
        tmp_path / "collected.json",
    )
    assert_quantized_witnesses(items, "test_greedy_matches")
    assert any(
        item.name == "test_prefix_cache"
        and not item.skipped
        and "Automatic prefix caching" in item.features
        for item in items
    ), "Expected at least one unskipped nightly item for test_prefix_cache"
