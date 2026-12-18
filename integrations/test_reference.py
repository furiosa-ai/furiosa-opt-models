"""Pure-Python contracts of the shared reference helpers without framework dependencies."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import NoReturn, final

import pytest
from integrations.conftest import REPO_ROOT, Session
from integrations.reference import GreedyCache, Reference

pytestmark = pytest.mark.cpu


@final
class FakeTokenizer:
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
    tokenizer = FakeTokenizer(template)
    assert Reference.render(tokenizer, Reference.QUESTION) == Reference.QUESTION
    assert tokenizer.calls == []


def test_render_applies_chat_template_with_thinking_disabled() -> None:
    """Chat-templated checkpoints format one user message with thinking disabled."""
    tokenizer = FakeTokenizer("{% for m in messages %}{{ m.content }}{% endfor %}", "<prompt>")
    assert Reference.render(tokenizer, Reference.QUESTION) == "<prompt>"
    assert tokenizer.calls == [
        ([{"role": "user", "content": Reference.QUESTION}], False, True, False)
    ]


def test_render_refuses_non_string_template_output() -> None:
    """Non-string output from `apply_chat_template(tokenize=False)` fails loudly."""
    tokenizer = FakeTokenizer("template", rendered=[1, 2, 3])
    with pytest.raises(TypeError, match="list"):
        _ = Reference.render(tokenizer, Reference.QUESTION)


def test_verify_greedy_refuses_empty_generation() -> None:
    """Empty generated token sequences fail before invoking the reference model."""

    @final
    class UnusedReference:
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
        Reference.verify_greedy(UnusedReference(), [1, 2], [])


def test_greedy_cache_root_follows_override_and_xdg_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache directory follows `--references`, then `XDG_CACHE_HOME`, then `~/.cache`."""
    expected_home = Path.home() / ".cache/furiosa-opt-models/references/greedy-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    assert GreedyCache.of(Session()).root == Path("/xdg/furiosa-opt-models/references/greedy-cache")
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    assert GreedyCache.of(Session()).root == expected_home
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert GreedyCache.of(Session()).root == expected_home
    assert GreedyCache.of(Session(references=Path("/refs"))).root == Path("/refs/greedy-cache")


def test_cached_greedy_verifies_hits_and_rejects_mismatches_without_loading(
    tmp_path: Path,
) -> None:
    """Warm cache hits and clear mismatches decide without loading the reference model."""
    checkpoint, revision = "Qwen/Qwen3-0.6B", "a" * 40
    prompt = [10, 11]
    cache = GreedyCache(tmp_path)
    path = cache.entry_path(checkpoint, revision, None, prompt)
    h0 = GreedyCache.prefix_hash(prompt, ())
    h1 = GreedyCache.prefix_hash(prompt, (1,))
    cache.save(
        path,
        {
            h0: {"top": 1, "threshold": 0.5, "ratios": {"1": 1.0, "2": 0.96}},
            h1: {"top": 3, "threshold": 0.5, "ratios": {"3": 1.0}},
        },
    )
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    cache.save(
        path,
        {GreedyCache.prefix_hash(prompt, (2,)): {"top": 4, "threshold": 0.5, "ratios": {"4": 1.0}}},
    )
    assert len(cache.read(path)) == 3

    def fail_load() -> NoReturn:
        raise AssertionError("load_reference must not run on a warm cache hit")

    cache.verify(checkpoint, prompt, [1, 3], revision=revision, load_reference=fail_load)
    cache.verify(checkpoint, prompt, [2, 4], revision=revision, load_reference=fail_load)
    with pytest.raises(AssertionError, match="probability ratio"):
        cache.verify(checkpoint, prompt, [9, 3], revision=revision, load_reference=fail_load)


def test_cache_key_isolates_revision_overrides_and_prompt() -> None:
    """Distinct revisions, config overrides, or prompts never collide in the reference cache."""
    cache = GreedyCache(Path("/cache"))
    base = cache.entry_path("m", "r1", None, [1, 2])
    diff_rev = cache.entry_path("m", "r2", None, [1, 2])
    diff_ovr = cache.entry_path("m", "r1", {"factor": 4.0}, [1, 2])
    diff_prompt = cache.entry_path("m", "r1", None, [1, 3])
    assert len({base, diff_rev, diff_ovr, diff_prompt}) == 4


@pytest.mark.parametrize(
    "rope_parameters",
    [
        {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32,
            "rope_theta": 1000000.0,
        },
        {"rope_type": "linear", "factor": 3.2, "rope_theta": 1000000.0},
    ],
    ids=["yarn", "linear"],
)
def test_qwen3_cached_prefill_matches_full_cpu_reference(
    rope_parameters: dict[str, float | int | str],
) -> None:
    """Chunked HF cache preserves the final prompt and first decode scores with RoPE scaling."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rope_parameters=rope_parameters,
    )
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(config).eval()
    prompt = (torch.arange(63).unsqueeze(0) % 128).long()
    next_token = torch.tensor([[71]])
    with torch.inference_mode():
        full = model(prompt, use_cache=True, logits_to_keep=1)
        chunked_logits, chunked_cache = GreedyCache.cached_prefill(model, prompt, 16)
        torch.testing.assert_close(chunked_logits, full.logits[0, -1].float())
        full_next = model(
            next_token, past_key_values=full.past_key_values, use_cache=True, logits_to_keep=1
        )
        chunked_next = model(
            next_token, past_key_values=chunked_cache, use_cache=True, logits_to_keep=1
        )
        torch.testing.assert_close(chunked_next.logits, full_next.logits)


def test_chunked_prefill_has_its_own_greedy_cache_key() -> None:
    """Numerically distinct prefill shapes cannot reuse a full-prefill ratio entry."""
    cache = GreedyCache(Path("/cache"))
    full = cache.entry_path("m", "r", None, [1, 2])
    chunked = cache.entry_path("m", "r", None, [1, 2], prefill_chunk_size=2048)
    assert full != chunked
