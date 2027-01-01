"""Draft models that cannot share the target's chips, block tables or token IDs, refused before a
device opens."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
from support import refused
from tests.integrations.inventory import INVENTORY
from vllm.engine.arg_utils import EngineArgs

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.config import Placement
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.speculative import Draft, drafter, speculative
from furiosa_opt_vllm.decoder.speculative.draft import (
    paged_blocks,
    place,
    refuse_mismatch,
)
from furiosa_opt_vllm.decoder.speculative.drafter import Drafter

MODEL = "Qwen/Qwen3-0.6B"


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("method", [None, "ngram"])
def test_refuses_draft_placement_without_draft_model(served: Path, method: str | None) -> None:
    """A draft-only placement cannot silently do nothing for another method."""
    settings = None if method is None else {"method": method, "num_speculative_tokens": 2}
    refusal = refused(
        EngineArgs(
            model=str(served),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            speculative_config=settings,
            additional_config={"furiosa": {"draft_placement": {"chips": [3], "pes": [0, 8]}}},
        )
    )
    assert (refusal.option, refusal.requirement) == (
        "additional_config.furiosa.draft_placement",
        "requires speculative_config.method=draft_model",
    )


def test_places_the_draft_on_the_target_or_apart() -> None:
    """A draft model runs on the target's own placement or on chips the target does not use."""
    target, apart = engine.Placement([1, 2], range(8)), engine.Placement([3, 4], range(8))
    assert place(target, None, 2) == target
    assert place(target, engine.Placement([1, 2], range(8)), 2) == target
    assert place(target, apart, 2) == apart


@pytest.mark.parametrize(
    ("requested", "reason"),
    [
        (engine.Placement([2, 3], range(8)), "overlaps"),
        (engine.Placement([1, 2], range(4)), "overlaps"),
        (engine.Placement([3], range(8)), "must provide 2 chips; got 1"),
    ],
    ids=["partial-chips", "different-pes", "too-few-chips"],
)
def test_refuses_a_placement(requested: engine.Placement, reason: str) -> None:
    """A placement that shares only part of the target's, or lacks a chip a rank, is refused."""
    with pytest.raises(ValueError, match=reason):
        _ = place(engine.Placement([1, 2], range(8)), requested, 2)


def test_refuses_unlike_caches_and_windows() -> None:
    """A draft model needs paged caches of the target's blocks and a window of the target's
    context."""
    spec = engine.CausalLM(Source(MODEL, INVENTORY.revisions[MODEL], {}).config()).spec
    refuse_mismatch(spec, spec, spec.window)
    with pytest.raises(ValueError, match="shorter than required context"):
        refuse_mismatch(spec, spec, spec.window + 1)
    with pytest.raises(ValueError, match="draft decoder requires paged attention caches"):
        _ = paged_blocks([*spec.cache, engine.decoder.cache.Spec.Recurrent([1], 64)], "draft")


@pytest.mark.usefixtures("platform_env")
def test_sizes_a_draft_apart_by_its_own_memory() -> None:
    """A draft on chips of its own bounds the target's blocks by what its chips have left."""
    cache = engine.decoder.cache.Spec.Paged([0], 16, 64)
    memory = 10 * cache.total_entry_bytes
    apart = SimpleNamespace(
        placement=engine.Placement([1], range(8)), capacity=memory, available=memory
    )
    decoder = SimpleNamespace(
        model=SimpleNamespace(spec=SimpleNamespace(cache=[cache])), device=apart
    )
    target = SimpleNamespace(placement=engine.Placement([0], range(8)))
    sized = Drafter(decoder, target, SimpleNamespace(memory_utilization=1.0))
    assert [sized.capacity(blocks, 64) for blocks in (4, 64)] == [4, 10]


def test_refuses_tokenless_target() -> None:
    """A target that keeps no attention cache of token IDs takes no draft model."""
    source = {"model": MODEL, "revision": INVENTORY.revisions[MODEL]}
    config = EngineArgs(
        **source,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={"method": "draft_model", "num_speculative_tokens": 3, **source},
    ).create_engine_config()
    draft = speculative(config)
    assert isinstance(draft, Draft)

    with pytest.raises(Refused) as error:
        _ = Drafter.load(draft, None, config.model_config)

    assert error.value.option == "speculative_config.model"
    assert "target whose attention cache takes token IDs" in error.value.requirement


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("refused_by", "option", "reason"),
    [
        ("vocabulary", "speculative_config.model", "does not match target vocabulary size"),
        ("tokenizer", "speculative_config.model", "matching target and draft token-to-ID"),
        ("window", "speculative_config.model", "shorter than required context"),
        ("placement", "additional_config.furiosa.draft_placement", "must provide 1 chips; got 2"),
    ],
)
def test_refuses_a_draft_before_its_weights(
    refused_by: str, option: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup and the load decide on a draft model by its config: a refused one downloads no
    weight."""
    downloaded: list[str] = []
    download = huggingface_hub.snapshot_download

    def recorded(repo: str, **options: object) -> str:
        downloaded.append(repo)
        return download(repo, **options)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", recorded)
    source = {"model": MODEL, "revision": INVENTORY.revisions[MODEL]}
    config = EngineArgs(
        **source,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={"method": "draft_model", "num_speculative_tokens": 3, **source},
    ).create_engine_config()
    draft = speculative(config)
    assert isinstance(draft, Draft)
    checkpoint = Source(MODEL, source["revision"], {})
    target = Decoder(
        model=engine.CausalLM(checkpoint.config()),
        stages=False,
        options={"chips": 1},
        source=checkpoint,
        device=SimpleNamespace(placement=engine.Placement([0], range(8))),
        vocabulary=draft.model.get_vocab_size(),
    )
    match refused_by:
        case "vocabulary":
            target = replace(target, vocabulary=target.vocabulary + 1)
        case "tokenizer":
            vocabularies = iter([{"a": 0}, {"a": 1}])
            monkeypatch.setattr(drafter, "tokenizer_vocabulary", lambda _: next(vocabularies))
        case "window":
            draft = replace(draft, max_model_len=target.model.spec.window + 1)
        case _:
            draft = replace(draft, placement=Placement(chips=(2, 3), pes=(0, 8)))
    with pytest.raises(Refused, match=reason) as error:
        _ = Drafter.load(draft, target, config.model_config)
    assert error.value.option == option
    assert downloaded == []
