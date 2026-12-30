"""SGLang's hierarchical cache keeps evicted prompt pages in host memory."""

from __future__ import annotations

from collections.abc import Callable
from http.client import HTTPResponse
from typing import Final, NotRequired

import pytest
from pydantic import ConfigDict, TypeAdapter, with_config
from serving import DEFAULT, Chips, install
from tests.integrations.inventory import INVENTORY

# Pydantic parses only this module's TypedDict before Python 3.12.
from typing_extensions import TypedDict

# A device pool that one request and its answer mostly fill.
SMALL: Final = ("--max-total-tokens", "128")

# A host tier twice the device pool, by SGLang's own hierarchical cache options.
HIERARCHICAL: Final = ("--enable-hierarchical-cache", "--hicache-ratio", "2")
PAGE: Final = 16

# Whose home and hobby each prompt asks about; the first prompt ends inside a page, so a hit on
# either tier leaves the same tokens to compute.
NOTES: Final = (
    (("Dmitri", "Kyiv", "painting"), ("Esra", "Izmir", "cycling"), ("Femi", "Lagos", "drumming")),
    (("Alice", "Paris", "the violin"), ("Bruno", "Lima", "chess"), ("Chen", "Oslo", "rowing")),
    (("Gita", "Pune", "hiking"), ("Hugo", "Lyon", "baking"), ("Ines", "Porto", "surfing")),
)


@with_config(ConfigDict(extra="forbid"))
class Tiers(TypedDict):
    """The cached prompt tokens SGLang found on each tier of its hierarchical cache."""

    device: int
    host: int


class Meta(TypedDict):
    cached_tokens: int
    # None for a prompt none of whose tokens SGLang found cached.
    cached_tokens_details: NotRequired[Tiers | None]


class Generated(TypedDict):
    output_ids: list[int]
    meta_info: Meta


@with_config(ConfigDict(extra="forbid"))
class Allocation(TypedDict):
    """A host-pool allocation, as the watcher logs it: its pages that held a copy, and those whose
    copy still ran."""

    reused: int
    running: int


GENERATED: Final = TypeAdapter(Generated)
ALLOCATION: Final = TypeAdapter(Allocation)


def ask(checkpoint: str, people: tuple[tuple[str, str, str], ...]) -> list[int]:
    """A chat question whose answer only the notes at its start hold."""
    from transformers import AutoTokenizer, PreTrainedTokenizerBase

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, revision=INVENTORY.revisions.get(checkpoint)
    )
    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    facts = " ".join(
        f"{name} lives in {city} and spends every weekend on {hobby}."
        for name, city, hobby in people
    )
    question = (
        f"Read these notes. {facts} "
        f"Where does {people[1][0]} live, and what does {people[2][0]} do on weekends?"
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert isinstance(text, str)
    return tokenizer.encode(text, add_special_tokens=False)


def generate(
    send: Callable[[str, dict[str, object]], HTTPResponse], prompt: list[int], tokens: int = 32
) -> Generated:
    """The server's greedy answer to `prompt`, `tokens` long."""
    params = {"temperature": 0, "max_new_tokens": tokens, "ignore_eos": True}
    with send("/generate", {"input_ids": prompt, "sampling_params": params}) as response:
        return GENERATED.validate_json(response.read())


@pytest.mark.feature(name="KV cache offloading")
def test_reloads_evicted_prefix(
    chips: Chips,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A prompt whose pages other prompts evicted from the device reloads them from host memory:
    the hierarchical cache answers it as a server without one answers from its device cache."""
    first, *others = (ask(DEFAULT["id"], people) for people in NOTES)
    cached = len(first) // PAGE * PAGE
    flags = list(SMALL)
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": flags}) as server:
        _ = generate(server, first)
        resident = generate(server, first)
    assert resident["meta_info"]["cached_tokens"] == cached
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": [*flags, *HIERARCHICAL]}) as server:
        _ = generate(server, first)
        for prompt in others:
            _ = generate(server, prompt)
        reloaded = generate(server, first)
    assert reloaded["meta_info"].get("cached_tokens_details") == {"device": 0, "host": cached}
    assert reloaded["output_ids"] == resident["output_ids"]


# A host tier smaller than the device pool, which SGLang fills only with the prompts it evicts.
WRITE_BACK: Final = (
    "--enable-hierarchical-cache",
    "--hicache-ratio",
    "0.5",
    "--hicache-write-policy",
    "write_back",
)


@pytest.mark.feature(name="KV cache offloading")
def test_reloads_reallocated_host_pages(
    chips: Chips, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Reallocated host pages reload the new prompt, whether prior copies finished or not."""
    model: str = DEFAULT["id"]
    reloaded_prompt = ask(model, NOTES[0])
    assert 4 * PAGE < len(reloaded_prompt) < 5 * PAGE
    prefix = reloaded_prompt[: 4 * PAGE]
    # Each prompt prefills in one call, and an answer of one token leaves only the prompt's pages.
    flags = [*SMALL, "--chunked-prefill-size", str(8 * PAGE)]
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": flags}) as server:
        _ = generate(server, prefix, tokens=1)
        resident = generate(server, reloaded_prompt)
    assert resident["meta_info"]["cached_tokens"] == 4 * PAGE
    plugin = tmp_path_factory.mktemp("watcher")
    path = install(plugin, "watcher")
    hierarchical = DEFAULT | {"flags": [*flags, *WRITE_BACK], "env": {"PYTHONPATH": path}}
    with chips.serve(tmp_path_factory, hierarchical) as server:
        # The last prompt evicts both others: SGLang frees a page beyond a prefill's own pages.
        for prompt in (ask(model, NOTES[1])[: 2 * PAGE], prefix, ask(model, NOTES[2])[: 4 * PAGE]):
            _ = generate(server, prompt, tokens=1)
        reloaded = generate(server, reloaded_prompt)
    log = (plugin / "allocations.jsonl").read_text().splitlines()
    allocations = [ALLOCATION.validate_json(line) for line in log]
    assert any(allocation["reused"] for allocation in allocations), allocations
    assert reloaded["meta_info"].get("cached_tokens_details") == {"device": 0, "host": 4 * PAGE}
    assert reloaded["output_ids"] == resident["output_ids"]
