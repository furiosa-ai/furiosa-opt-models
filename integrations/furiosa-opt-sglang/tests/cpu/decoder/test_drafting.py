"""A draft model is refused from its config alone, and drafts a step's requests in one engine call
for each position."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import pytest
from host import BLOCK, Model
from tests.integrations.inventory import INVENTORY
from transformers import AutoConfig

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused
from furiosa_opt_sglang.decoder.config.drafting import DRAFT_PLACEMENT_ENV
from furiosa_opt_sglang.decoder.speculative import drafter
from furiosa_opt_sglang.decoder.speculative.draft import DraftRequest, DraftSession
from furiosa_opt_sglang.decoder.speculative.drafter import Drafter

TARGET = "Qwen/Qwen3-1.7B"
DRAFT = "Qwen/Qwen3-0.6B"


@pytest.mark.parametrize(
    ("changed", "context", "placement", "option", "reason"),
    [
        ({"vocab_size": 7}, 1024, None, "speculative_draft_model_path", "size 7 does not match"),
        ({"vocab_size": True}, 1024, None, "speculative_draft_model_path", "names its vocab_size"),
        ({"pard_token": -1}, 1024, None, "speculative_draft_model_path", "mask token ID -1"),
        ({}, 1 << 30, None, "speculative_draft_model_path", "shorter than required context"),
        (
            {"model_type": "mamba", "architectures": ["MambaForCausalLM"]},
            1024,
            None,
            "speculative_draft_model_path",
            "MambaForCausalLM: unsupported",
        ),
        ({}, 1024, {"chips": [0], "pes": [0, 4]}, DRAFT_PLACEMENT_ENV, "overlaps"),
    ],
    ids=["vocabulary", "boolean-vocabulary", "mask", "window", "architecture", "placement"],
)
def test_refuses_a_draft_before_its_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: dict[str, object],
    context: int,
    placement: dict[str, object] | None,
    option: str,
    reason: str,
) -> None:
    """Every refusal the draft's config or placement decides comes before a weight downloads."""
    target, config = (
        AutoConfig.from_pretrained(model, revision=INVENTORY.revisions[model]).to_dict()
        for model in (TARGET, DRAFT)
    )
    (tmp_path / "config.json").write_text(json.dumps(config | changed))
    downloads: list[object] = []

    def snapshot(repo: str, **_: object) -> str:
        downloads.append(repo)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda _repo, name, **_: str(tmp_path / name)
    )
    if placement is not None:
        monkeypatch.setenv(DRAFT_PLACEMENT_ENV, json.dumps(placement))
    serving = SimpleNamespace(tokenizer_mode="auto", tokenizer_path=TARGET, tokenizer_backend="hf")
    model = SimpleNamespace(
        trust_remote_code=False, revision=None, kv_cache_dtype="auto", download_dir=None
    )
    execution = SimpleNamespace(deterministic=SimpleNamespace(enable_deterministic_inference=False))
    tokenizer = SimpleNamespace(get_vocab=dict)
    monkeypatch.setattr(drafter, "get_serving", lambda: serving)
    monkeypatch.setattr(drafter, "get_model", lambda: model)
    monkeypatch.setattr(drafter, "get_exec", lambda: execution)
    monkeypatch.setattr(drafter, "get_tokenizer", lambda *_, **__: tokenizer)
    options: Any = SimpleNamespace(
        speculative_draft_model_path="org/draft",
        speculative_draft_model_revision="main",
        speculative_draft_kv_cache_dtype=None,
    )
    served: Any = SimpleNamespace(
        model=engine.CausalLM(engine.Checkpoint({"config.json": target}, {})),
        vocabulary=target["vocab_size"],
        device=SimpleNamespace(placement=engine.Placement([0], range(8))),
    )
    with pytest.raises(Refused, match=reason) as refused:
        _ = Drafter.load(options, served, context)
    assert refused.value.option == option
    assert downloads == []


VOCABULARY = 97
MASK = 96


def session(host: Any, mask: int | None) -> DraftSession:
    config = AutoConfig.from_pretrained(DRAFT, revision=INVENTORY.revisions[DRAFT]).to_dict()
    specs = engine.CausalLM(engine.Checkpoint({"config.json": config}, {})).spec.cache
    return DraftSession(specs, host, 32, VOCABULARY, mask)


def expected(tokens: Sequence[int], count: int, mask: int | None) -> list[int]:
    """The drafts after `tokens` alone, each from those before it or from masks in their place."""
    drafts: list[int] = []
    for position in range(count):
        context = [*tokens, *(drafts if mask is None else [mask] * position)]
        drafts.append(Model.select(context))
    return drafts


@pytest.mark.parametrize("mask", [None, MASK], ids=["chained", "parallel"])
def test_drafts_a_position_of_every_request_in_one_call(host: Any, mask: int | None) -> None:
    """The first call appends every request's uncached tokens however many rows a launch holds, and
    each further one the draft it selected for each request that asks for more."""
    model: Any = Model()
    drafting = session(host, mask)
    requests = [
        DraftRequest("long", tuple(range(1, 21)), ((0, 1),), 3),
        DraftRequest("none", (5, 6), ((2,),), 0),
        # Its block holds the known tokens and leaves room for three of its five drafts.
        DraftRequest("bounded", tuple(range(7, 7 + BLOCK - 2)), ((3,),), 5),
    ]
    counts = [3, 0, 3]
    drafts = drafting.propose(model, requests)
    assert drafts == [
        expected(request.tokens, count, mask)
        for request, count in zip(requests, counts, strict=True)
    ]
    assert [len(ids) for ids in model.calls] == ([34, 2, 2] if mask is None else [34 + 4])

    # The long request commits its first two drafts and another token: past the kept prefix, only
    # what its cache does not hold runs again.
    model.calls.clear()
    tokens = (*requests[0].tokens, *drafts[0][:2], 42)
    [again] = drafting.propose(model, [DraftRequest("long", tokens, requests[0].blocks, 2)])
    assert again == expected(tokens, 2, mask)
    assert [len(ids) for ids in model.calls] == ([1, 1] if mask is None else [3 + 1])

    # A retired request rebuilds its prefix, as its blocks may be another's by then.
    model.calls.clear()
    drafting.retire("long")
    moved = DraftRequest("long", tokens, ((4, 5),), 1)
    assert drafting.propose(model, [moved]) == [expected(tokens, 1, mask)]
    assert model.calls == [list(tokens)]
