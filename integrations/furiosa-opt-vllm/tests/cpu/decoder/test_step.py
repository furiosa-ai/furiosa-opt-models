"""A scheduled step runs as one engine call over the tokens the host knows, drafted or left on the
device."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from support.batches import admitted, scheduled
from support.host import Array, Device, Successor
from tests.integrations.inventory import INVENTORY
from transformers import AutoConfig
from vllm import SamplingParams

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.inputs import PLACEHOLDER, State, Step, Token

MODEL = "Qwen/Qwen3-0.6B"


def step(state: State, rows: dict[str, int], drafts: dict[str, list[int]] | None = None) -> Step:
    """A step that schedules `rows` tokens of each request, and the `drafts` among them."""
    config = AutoConfig.from_pretrained(MODEL, revision=INVENTORY.revisions[MODEL]).to_dict()
    model = Successor(engine.CausalLM(engine.Checkpoint({"config.json": config}, {})).spec)
    return Step(
        decoder=SimpleNamespace(model=model, active=model, device=Device(), vocabulary=64),
        caches=list(model.spec.cache),
        adapters={},
        state=state,
        scheduler=SimpleNamespace(
            num_scheduled_tokens=rows, scheduled_spec_decode_tokens=drafts or {}
        ),
    )


def ran(step: Step) -> tuple[list[tuple[int, int, int]], list[int]]:
    """The length, past and first kept row of each sequence of the one call, and its operand."""
    ((sequences, operand),) = step.decoder.active.calls
    return [(part.len, part.past, part.keep.start) for part in sequences], operand


@pytest.fixture
def state() -> State:
    """A decoding request, whose last token is not cached, beside a new one."""
    params = SamplingParams(temperature=0)
    decoding = admitted("decoding", [1, 2], params, generated=[3])
    decoding.num_computed_tokens = 2
    return scheduled([decoding, admitted("new", [4, 5, 6], params)])


@pytest.mark.usefixtures("host_engine")
def test_selects_past_the_known_tokens(state: State) -> None:
    """A chunk short of a prompt's end selects nothing; its last row selects one token."""
    first = step(state, {"decoding": 1, "new": 2})
    output, kept = first.run()
    assert ran(first) == ([(1, 2, 0), (2, 0, 2)], [3, 4, 5])
    assert (output.values.tolist(), kept) == ([4], ["decoding"])
    last = step(state, {"new": 1})
    output, kept = last.run()
    assert ran(last) == ([(1, 2, 0)], [6])
    assert (output.values.tolist(), kept) == ([7], ["new"])


@pytest.mark.usefixtures("host_engine")
def test_selects_after_each_draft(state: State) -> None:
    """Each draft adds a row that selects a token; a position without a draft reads token 0."""
    drafted = step(state, {"decoding": 3}, {"decoding": [9, PLACEHOLDER]})
    output, kept = drafted.run()
    assert ran(drafted) == ([(3, 2, 0)], [3, 9, 0])
    assert (output.values.tolist(), kept) == ([4, 10, 1], ["decoding"] * 3)


@pytest.mark.usefixtures("host_engine")
def test_returns_every_row(state: State) -> None:
    """Pooling reads the hidden rows of a prompt it has not completed."""
    pooled = step(state, {"new": 2})
    assert pooled.run(every=True)[1] == ["new", "new"]


@pytest.mark.usefixtures("host_engine")
@pytest.mark.parametrize("alone", [True, False], ids=["alone", "beside-a-prompt"])
def test_takes_an_uncollected_token_on_the_device(state: State, alone: bool) -> None:
    """A row past the tokens the host knows takes the one an uncollected call selected."""
    state.requests["decoding"].num_computed_tokens = 3
    state.selecting["decoding"] = Token(Array(np.array([8, 21], dtype=np.int32)), 1)
    fed = step(state, {"decoding": 1} if alone else {"new": 3, "decoding": 1})
    output, kept = fed.run()
    assert ran(fed)[1] == ([21] if alone else [4, 5, 6, 21])
    assert output.values.tolist()[-1] == 22 and kept[-1] == "decoding"


@pytest.mark.usefixtures("host_engine")
def test_refuses_a_token_outside_the_vocabulary(state: State) -> None:
    """The engine embeds an ID unread, so one past the vocabulary would read other memory."""
    with pytest.raises(ValueError, match="vocabulary of 64 tokens"):
        _ = step(state, {"decoding": 2}, {"decoding": [64]}).run()
