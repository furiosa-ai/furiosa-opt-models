"""Pure-Python contracts of the shared reference helpers without framework dependencies."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Final, NoReturn, final

import pytest
from integrations import reference as ref_mod
from integrations.reference import (
    QUESTION,
    assert_greedy_matches,
    assert_greedy_matches_cached,
    reference_cache_dir,
    render,
    set_references_dir,
)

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


def test_reference_cache_dir_follows_override_and_xdg_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache directory follows `--references`, then `XDG_CACHE_HOME`, then `~/.cache`."""
    monkeypatch.setattr(ref_mod, "_references_dir", None)
    expected_home = Path.home() / ".cache/furiosa-opt-models/references/greedy-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    assert reference_cache_dir() == Path("/xdg/furiosa-opt-models/references/greedy-cache")
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    assert reference_cache_dir() == expected_home
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert reference_cache_dir() == expected_home
    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    set_references_dir(Path("/refs"))
    assert reference_cache_dir() == Path("/refs/greedy-cache")


def test_cached_greedy_verifies_hits_and_rejects_mismatches_without_loading(
    tmp_path: Path,
) -> None:
    """Warm cache hits and clear mismatches decide without loading the reference model."""
    checkpoint, revision = "Qwen/Qwen3-0.6B", "a" * 40
    prompt = [10, 11]
    key = ref_mod._cache_key(checkpoint, revision, None, prompt)  # pyright: ignore[reportPrivateUsage]
    path = tmp_path / f"{key}.json"
    h0 = ref_mod._prefix_hash(prompt, ())  # pyright: ignore[reportPrivateUsage]
    h1 = ref_mod._prefix_hash(prompt, (1,))  # pyright: ignore[reportPrivateUsage]
    ref_mod._save_cache(  # pyright: ignore[reportPrivateUsage]
        path,
        {
            h0: {"top": 1, "threshold": 0.5, "ratios": {"1": 1.0, "2": 0.96}},
            h1: {"top": 3, "threshold": 0.5, "ratios": {"3": 1.0}},
        },
    )
    assert [p.name for p in tmp_path.iterdir()] == [f"{key}.json"]
    ref_mod._save_cache(  # pyright: ignore[reportPrivateUsage]
        path,
        {ref_mod._prefix_hash(prompt, (2,)): {"top": 4, "threshold": 0.5, "ratios": {"4": 1.0}}},  # pyright: ignore[reportPrivateUsage]
    )
    assert len(ref_mod._read_cache(path)) == 3  # pyright: ignore[reportPrivateUsage]

    def fail_load() -> NoReturn:
        raise AssertionError("load_reference must not run on a warm cache hit")

    assert_greedy_matches_cached(
        checkpoint, prompt, [1, 3], revision=revision, load_reference=fail_load, cache_dir=tmp_path
    )
    assert_greedy_matches_cached(
        checkpoint, prompt, [2, 4], revision=revision, load_reference=fail_load, cache_dir=tmp_path
    )
    with pytest.raises(AssertionError, match="probability ratio"):
        assert_greedy_matches_cached(
            checkpoint,
            prompt,
            [9, 3],
            revision=revision,
            load_reference=fail_load,
            cache_dir=tmp_path,
        )


def test_cache_key_isolates_revision_overrides_and_prompt() -> None:
    """Distinct revisions, config overrides, or prompts never collide in the reference cache."""
    base = ref_mod._cache_key("m", "r1", None, [1, 2])  # pyright: ignore[reportPrivateUsage]
    diff_rev = ref_mod._cache_key("m", "r2", None, [1, 2])  # pyright: ignore[reportPrivateUsage]
    diff_ovr = ref_mod._cache_key("m", "r1", {"factor": 4.0}, [1, 2])  # pyright: ignore[reportPrivateUsage]
    diff_prompt = ref_mod._cache_key("m", "r1", None, [1, 3])  # pyright: ignore[reportPrivateUsage]
    assert len({base, diff_rev, diff_ovr, diff_prompt}) == 4
