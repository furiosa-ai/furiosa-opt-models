"""A draft model that cannot follow its target's tokens, cache or chips is refused by the reason."""

from __future__ import annotations

import pytest
from integrations.conftest import INVENTORY
from sglang.srt.server_args import prepare_server_args
from transformers import AutoConfig

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.speculative import pinned
from furiosa_opt_sglang.decoder.speculative.draft import (
    _pages_through,
    draft_placement,
    paged_blocks,
    validate_draft_decoder,
    validate_draft_vocabulary,
)
from furiosa_opt_sglang.decoder.speculative.drafter import resolve_mask_token

TARGET = "Qwen/Qwen3-1.7B"
DRAFT = "Qwen/Qwen3-0.6B"


def spec(model: str) -> engine.decoder.Spec:
    """The limits the engine states for `model` from its config alone."""
    config = AutoConfig.from_pretrained(model, revision=INVENTORY.revisions[model]).to_dict()
    return engine.CausalLM(engine.Checkpoint({"config.json": config}, {})).spec


def test_requires_the_context_window() -> None:
    target, draft = spec(TARGET), spec(DRAFT)
    validate_draft_decoder(target, draft, draft.window)
    with pytest.raises(ValueError, match="shorter than required context"):
        validate_draft_decoder(target, draft, draft.window + 1)


def test_requires_paged_caches() -> None:
    """Recurrent state has no blocks for the target's block tables to name."""
    recurrent = engine.decoder.cache.Spec.Recurrent([0], 64)
    with pytest.raises(ValueError, match="draft decoder requires paged attention caches"):
        _ = paged_blocks([recurrent], "draft")


def test_requires_the_target_vocabulary() -> None:
    validate_draft_vocabulary(2, 2)
    with pytest.raises(ValueError, match="draft vocabulary size 3 does not match"):
        validate_draft_vocabulary(2, 3)


TWO = engine.Placement([0, 1], range(8))


def test_limits_draft_page_tables_to_each_call_end() -> None:
    tables = ((10, 11, 12), (20, 21, 22, 23, 24))
    assert _pages_through(tables, (4, 2), 5) == [(10, 11), (20, 21, 22)]


@pytest.mark.parametrize("chips", [None, [0, 1], [2, 3]], ids=["default", "target", "disjoint"])
def test_places_a_draft_on_the_target_or_disjoint_chips(chips: list[int] | None) -> None:
    requested = None if chips is None else engine.Placement(chips, range(8))
    assert draft_placement(TWO, requested, 2) == (requested or TWO)


@pytest.mark.parametrize(
    ("requested", "reason"),
    [
        (engine.Placement([2], range(8)), "must provide 2 chips; got 1"),
        (engine.Placement([1, 2], range(8)), "overlaps target placement"),
        (engine.Placement([0, 1], range(4)), "overlaps target placement"),
    ],
    ids=["count", "chips", "pes"],
)
def test_refuses_a_partly_shared_placement(requested: engine.Placement, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _ = draft_placement(TWO, requested, 2)


@pytest.mark.parametrize(
    ("config", "token"),
    [
        ({"dflash_config": {"mask_token_id": 1}, "mask_token_id": 2, "pard_token": 3}, 1),
        ({"dflash_config": {"mask_token_id": None}, "mask_token_id": 2}, None),
        ({"dflash_config": {"block_size": 16}, "mask_token_id": 2}, 2),
        ({"mask_token_id": 0, "dspark_noise_token_id": 4}, 0),
        ({"mask_token_id": None, "pard_token": 3}, 3),
        ({"dspark_noise_token_id": 4, "pard_token": 3, "ptd_token_id": 5}, 4),
        ({"pard_token": 3, "ptd_token_id": 5}, 3),
        ({"pard_token": None, "ptd_token_id": 3}, None),
        ({"ptd_token_id": 7}, 7),
        ({}, None),
    ],
)
def test_reads_the_first_mask_key(config: dict[str, object], token: int | None) -> None:
    """The first mask key present decides, even when it names no token."""
    assert resolve_mask_token(config, 8) == token


@pytest.mark.parametrize(
    "config",
    [
        {"pard_token": 8},
        {"pard_token": -1},
        {"pard_token": True},
        {"pard_token": "2"},
        {"mask_token_id": 8, "pard_token": 3},
    ],
    ids=["past", "negative", "bool", "string", "before-a-valid-one"],
)
def test_refuses_a_mask_token_outside_the_vocabulary(config: dict[str, object]) -> None:
    """The key that decides is refused, not passed over for a later valid one."""
    with pytest.raises(ValueError, match="mask token ID"):
        _ = resolve_mask_token(config, 8)


def test_reads_the_draft_config_at_its_revision() -> None:
    """SGLang resolves the speculative algorithm from the draft's config at the draft's revision, so
    a revision the draft lacks names no model, while its default branch does."""
    from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding

    flags = ["--model-path", TARGET, "--revision", INVENTORY.revisions[TARGET]]
    flags += ["--speculative-algorithm", "STANDALONE", "--speculative-draft-model-path", DRAFT]
    pinned(handle_speculative_decoding, prepare_server_args(flags))
    absent = [*flags, "--speculative-draft-model-revision", "0" * 40]
    with pytest.raises(ValueError, match=f"Unrecognized model in {DRAFT}"):
        pinned(handle_speculative_decoding, prepare_server_args(absent))
