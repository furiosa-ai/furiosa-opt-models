"""Pure-Python contracts of the shared reference helpers without framework dependencies."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Final, NoReturn, final

import pytest
from integrations.reference import QUESTION, assert_greedy_matches, render

pytestmark = pytest.mark.cpu

REPO_ROOT: Final = Path(__file__).resolve().parents[1]


@final
class _FakeTokenizer:
    def __init__(self, chat_template: object, rendered: object = "rendered") -> None:
        self._chat_template = chat_template
        self._rendered = rendered
        self.calls: list[tuple[list[dict[str, str]], bool, bool, bool]] = []

    @property
    def chat_template(self) -> object:
        return self._chat_template

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> object:
        self.calls.append((conversation, tokenize, add_generation_prompt, enable_thinking))
        return self._rendered


def test_imports_without_heavy_dependencies() -> None:
    """Importing `integrations.reference` does not eagerly import Torch or framework packages."""
    script = (
        "import sys, integrations.reference; "
        "loaded = set(sys.modules) & {'torch', 'transformers', 'safetensors', "
        "'huggingface_hub', 'vllm', 'sglang'}; "
        "assert not loaded, loaded"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("template", [None, ""], ids=["none", "empty"])
def test_render_keeps_plain_text_without_chat_template(template: object) -> None:
    """Checkpoints without a chat template receive the raw question untouched."""
    tokenizer = _FakeTokenizer(template)
    assert render(tokenizer, QUESTION) == QUESTION
    assert tokenizer.calls == []


def test_render_applies_chat_template_with_thinking_disabled() -> None:
    """Chat-templated checkpoints format one user message with thinking disabled."""
    tokenizer = _FakeTokenizer("{% for m in messages %}{{ m.content }}{% endfor %}", "<prompt>")
    assert render(tokenizer, QUESTION) == "<prompt>"
    assert tokenizer.calls == [([{"role": "user", "content": QUESTION}], False, True, False)]


def test_render_refuses_non_string_template_output() -> None:
    """Non-string output from `apply_chat_template(tokenize=False)` fails loudly."""
    tokenizer = _FakeTokenizer("template", rendered=[1, 2, 3])
    with pytest.raises(TypeError, match="list"):
        _ = render(tokenizer, QUESTION)


def test_assert_greedy_matches_refuses_empty_generation() -> None:
    """Empty generated token sequences fail before invoking the reference model."""

    @final
    class _UnusedReference:
        def __call__(
            self,
            input_ids: object,
            *,
            past_key_values: object = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> NoReturn:
            raise AssertionError("reference should not be called for empty generation")

    with pytest.raises(AssertionError, match="at least one generated token"):
        assert_greedy_matches(_UnusedReference(), [1, 2], [])
