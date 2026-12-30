"""The harness serves a row with the documented flags that mean the same in SGLang."""

from __future__ import annotations

import pytest
from serving import shared


@pytest.mark.parametrize(
    ("flags", "kept"),
    [
        (
            ["--kv-cache-dtype", "fp8_e4m3", "--tokenizer-mode", "mistral"],
            ["--kv-cache-dtype", "fp8_e4m3"],
        ),
        (["--config-format", "hf", "--kv-cache-dtype=fp8_e4m3"], ["--kv-cache-dtype", "fp8_e4m3"]),
        (["--language-model-only", "--config-format", "hf"], []),
        (["--no-enable-prefix-caching"], ["--disable-radix-cache"]),
        (["--no-enable-prefix-caching", "--enable-prefix-caching"], []),
    ],
    ids=["split", "joined", "absent", "disabled", "last-choice"],
)
def test_translates_shared_options(flags: list[str], kept: list[str]) -> None:
    assert shared(flags) == kept
