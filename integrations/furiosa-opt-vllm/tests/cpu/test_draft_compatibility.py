"""Draft models that cannot share the target's chips, block tables or token IDs, refused before a
device opens."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download
from integrations.conftest import INVENTORY
from test_vllm_platform import refused
from vllm.engine.arg_utils import EngineArgs

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder.speculative import Draft, speculative
from furiosa_opt_vllm.decoder.speculative.draft import _pages_through, paged_blocks
from furiosa_opt_vllm.decoder.speculative.drafter import (
    Drafter,
    draft_placement,
    validate_draft_decoder,
)

MODEL = "Qwen/Qwen3-0.6B"


def test_limits_draft_page_tables_to_each_call_end() -> None:
    tables = ((10, 11, 12), (20, 21, 22, 23, 24))
    assert _pages_through(tables, (4, 2), 5) == [(10, 11), (20, 21, 22)]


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
    assert draft_placement(target, None, 2) == target
    assert draft_placement(target, engine.Placement([1, 2], range(8)), 2) == target
    assert draft_placement(target, apart, 2) == apart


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
        _ = draft_placement(engine.Placement([1, 2], range(8)), requested, 2)


def test_refuses_unlike_caches_and_windows() -> None:
    """A draft model needs paged caches of the target's blocks and a window of the target's
    context."""
    path = hf_hub_download(MODEL, "config.json", revision=INVENTORY.revisions[MODEL])
    config = json.loads(Path(path).read_bytes())
    spec = engine.CausalLM(engine.Checkpoint({"config.json": config}, {})).spec
    validate_draft_decoder(spec, spec, spec.window)
    with pytest.raises(ValueError, match="shorter than required context"):
        validate_draft_decoder(spec, spec, spec.window + 1)
    with pytest.raises(ValueError, match="draft decoder requires paged attention caches"):
        _ = paged_blocks([*spec.cache, engine.decoder.cache.Spec.Recurrent([1], 64)], "draft")


@pytest.mark.usefixtures("platform_env")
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
