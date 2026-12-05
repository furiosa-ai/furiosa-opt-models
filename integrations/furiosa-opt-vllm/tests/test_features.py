"""Documented vLLM serve flags parse into validated `LLM` options."""

import pytest
from conftest import parse_flags, parse_options, prefix_caching_enabled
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
