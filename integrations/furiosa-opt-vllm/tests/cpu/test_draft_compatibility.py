"""Draft tokenizer compatibility checks without loading engine models or opening devices."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from integrations.conftest import INVENTORY
from vllm import tokenizers
from vllm.engine.arg_utils import EngineArgs

import furiosa_opt_engine as engine
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.additional import Section
from furiosa_opt_vllm.admission import Draft, Refused, speculative
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.drafting import Drafter

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def model(tokenizer: str) -> SimpleNamespace:
    """Resolved tokenizer settings consumed by vLLM's tokenizer factory."""
    return SimpleNamespace(
        tokenizer=tokenizer,
        tokenizer_revision=None,
        tokenizer_mode="auto",
        trust_remote_code=False,
        get_vocab_size=lambda: 2,
    )


def test_refuses_different_token_to_id_mappings_before_opening_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocabularies = {
        "target": {"a": 0, "b": 1},
        "draft": {"b": 0, "a": 1},
    }

    def get_tokenizer(path: str, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(get_vocab=lambda: vocabularies[path])

    monkeypatch.setattr(tokenizers, "get_tokenizer", get_tokenizer)

    def fail_if_loaded(*_args: object, **_kwargs: object) -> None:
        pytest.fail("tokenizer mismatch must be refused before opening or loading the draft")

    monkeypatch.setattr(engine, "Device", fail_if_loaded)
    monkeypatch.setattr(engine, "LoadOptions", fail_if_loaded)
    monkeypatch.setattr(checkpoint, "located", fail_if_loaded)
    placement = engine.Placement([0], range(8))
    device = SimpleNamespace(placement=placement)
    target = cast(
        Decoder,
        cast(
            object,
            SimpleNamespace(
                model=object(),
                vocabulary=2,
                device=device,
            ),
        ),
    )
    draft_model = model("draft")
    draft = cast(
        Draft,
        cast(
            object,
            SimpleNamespace(
                model=draft_model,
                placement=SimpleNamespace(chips=(1,), pes=(0, 8)),
                parallel=SimpleNamespace(tensor_parallel_size=1),
            ),
        ),
    )

    with pytest.raises(Refused, match="matching target and draft token-to-ID mappings"):
        _ = Drafter.load(draft, target, cast("ModelConfig", cast(object, model("target"))))


def test_refuses_tokenless_target_before_opening_device() -> None:
    config = EngineArgs(
        model="Qwen/Qwen3-0.6B",
        revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"],
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={
            "method": "draft_model",
            "model": "Qwen/Qwen3-0.6B",
            "revision": INVENTORY.revisions["Qwen/Qwen3-0.6B"],
            "num_speculative_tokens": 3,
        },
    ).create_engine_config()
    draft = speculative(config, Section.parse(config))
    assert isinstance(draft, Draft)

    with pytest.raises(Refused) as error:
        _ = Drafter.load(draft, None, config.model_config)

    assert error.value.option == "speculative_config.model"
    assert "target whose attention cache takes token IDs" in error.value.requirement


def test_refuses_different_vocabulary_before_mapping_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = EngineArgs(
        model="Qwen/Qwen3-0.6B",
        revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"],
        dtype="bfloat16",
        max_model_len=2048,
        speculative_config={
            "method": "draft_model",
            "model": "Qwen/Qwen3-Embedding-0.6B",
            "revision": INVENTORY.revisions["Qwen/Qwen3-Embedding-0.6B"],
            "num_speculative_tokens": 3,
        },
    ).create_engine_config()
    draft = speculative(config, Section.parse(config))
    assert isinstance(draft, Draft)
    target = cast(
        Decoder,
        cast(object, SimpleNamespace(model=object(), vocabulary=151936)),
    )

    def fail_if_loaded(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a mismatched vocabulary must be refused before opening or loading the draft")

    monkeypatch.setattr(engine, "Device", fail_if_loaded)
    monkeypatch.setattr(engine, "LoadOptions", fail_if_loaded)
    monkeypatch.setattr(checkpoint, "located", fail_if_loaded)

    with pytest.raises(Refused, match="does not match target vocabulary size"):
        _ = Drafter.load(draft, target, config.model_config)
