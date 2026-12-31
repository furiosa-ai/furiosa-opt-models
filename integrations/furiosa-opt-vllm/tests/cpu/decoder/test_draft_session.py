"""Drafting runs on the target's block tables, in one engine call for each position it cannot draft
together with the one before."""

from __future__ import annotations

import pytest
from support.host import Device, Successor
from tests.integrations.inventory import INVENTORY
from transformers import AutoConfig

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.speculative.draft import DraftRequest, DraftSession

MODEL = "Qwen/Qwen3-0.6B"
MASK = 40


@pytest.fixture
def model() -> Successor:
    config = AutoConfig.from_pretrained(MODEL, revision=INVENTORY.revisions[MODEL]).to_dict()
    return Successor(engine.CausalLM(engine.Checkpoint({"config.json": config}, {})).spec)


def requests(model: Successor, drafts: int) -> list[DraftRequest]:
    """A prompt of more rows than one launch of `model` takes, and one that shares its first
    block."""
    long = [index % 7 for index in range(model.spec.rows + 3)]
    table = tuple(range(len(long)))
    return [
        DraftRequest("long", long, (table,), drafts),
        DraftRequest("short", long[:2], ((0, 90),), drafts),
    ]


@pytest.mark.usefixtures("host_engine")
def test_drafts_each_position_in_one_call(model: Successor) -> None:
    """The engine splits a call past its launch, so the known tokens append in one call and each
    later draft of every request in one more."""
    session = DraftSession(model.spec.cache, Device(), 128, 64)
    long, short = requests(model, 3)
    last = long.tokens[-1]
    assert session.propose(model, [long, short]) == [[last + 1, last + 2, last + 3], [2, 3, 4]]
    shape = [[(part.len, part.past) for part in sequences] for sequences, _ in model.calls]
    known = len(long.tokens)
    assert shape == [
        [(known, 0), (2, 0)],
        [(1, known), (1, 2)],
        [(1, known + 1), (1, 3)],
    ]


@pytest.mark.usefixtures("host_engine")
def test_drafts_masked_positions_with_the_known_tokens(model: Successor) -> None:
    """A mask token drafts every position in the one call that appends the known tokens, and only
    those stay cached for the next proposal."""
    session = DraftSession(model.spec.cache, Device(), 128, 64, MASK)
    long, short = requests(model, 3)
    drafts = [[long.tokens[-1] + 1, MASK + 1, MASK + 1], [2, MASK + 1, MASK + 1]]
    assert session.propose(model, [long, short]) == drafts
    ((_, operand),) = model.calls
    assert operand == [*long.tokens, MASK, MASK, *short.tokens, MASK, MASK]
    model.calls.clear()
    assert session.propose(model, [long, short]) == drafts
    ((sequences, _),) = model.calls
    # The last known row runs again: it selects the first draft.
    assert [(part.len, part.past) for part in sequences] == [(3, len(long.tokens) - 1), (3, 1)]


@pytest.mark.usefixtures("host_engine")
def test_drafts_within_the_blocks_of_a_request(model: Successor) -> None:
    """The last known row needs no slot past its own, so a full table still takes one draft."""
    session = DraftSession(model.spec.cache, Device(), 128, 64)
    (cache,) = model.spec.cache
    assert isinstance(cache, engine.decoder.cache.Spec.Paged)
    full = [1] * cache.block_size
    asked = [
        DraftRequest("full", full, ((0,),), 4),
        DraftRequest("over", [*full, 1], ((1,),), 4),
    ]
    assert session.propose(model, asked) == [[2], []]
