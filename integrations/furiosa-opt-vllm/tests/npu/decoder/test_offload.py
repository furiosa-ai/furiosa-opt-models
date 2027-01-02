"""vLLM's KV cache offloading keeps evicted prompt blocks in host memory on RNGD."""

from __future__ import annotations

import urllib.request
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Final

import pytest
import torch
from support.launch import leased_llm, post, serve
from support.metrics import PREEMPTED, counter
from tests.integrations.inventory import INVENTORY
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker
from vllm.inputs import TokensPrompt

if TYPE_CHECKING:
    from http.client import HTTPResponse

    from transformers import PreTrainedTokenizerBase
    from vllm import RequestOutput
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.entrypoints.openai.completion.protocol import CompletionResponse

CHECKPOINT: Final = "Qwen/Qwen3-0.6B"
ANSWER: Final = 32
BLOCK: Final = 16
NOTES: Final = (
    (("Dmitri", "Kyiv", "painting"), ("Esra", "Izmir", "cycling"), ("Femi", "Lagos", "drumming")),
    (("Alice", "Paris", "the violin"), ("Bruno", "Lima", "chess"), ("Chen", "Oslo", "rowing")),
    (("Gita", "Pune", "hiking"), ("Hugo", "Lyon", "baking"), ("Ines", "Porto", "surfing")),
)
LONGER: Final = (NOTES[0] + NOTES[1], NOTES[2] + NOTES[0], NOTES[1] + NOTES[2])
NINE: Final = (NOTES[0] + NOTES[1] + NOTES[2], NOTES[1] + NOTES[2] + NOTES[0])
TEN: Final = tuple(people + (("Jun", "Seoul", "climbing"),) for people in NINE)
LOADED: Final = "vllm:kv_offload_load_bytes"
SERVED: Final = [
    CHECKPOINT,
    "--revision",
    INVENTORY.revisions[CHECKPOINT],
    "--dtype",
    "bfloat16",
    "--generation-config",
    "vllm",
    "--max-model-len",
    "128",
    "--num-gpu-blocks-override",
    "9",
    "--enable-prompt-tokens-details",
]


def ask(tokenizer: PreTrainedTokenizerBase, people: tuple[tuple[str, str, str], ...]) -> list[int]:
    """A chat question whose answer only the notes at its start hold."""
    facts = " ".join(
        f"{name} lives in {city} and spends every weekend on {hobby}."
        for name, city, hobby in people
    )
    question = (
        f"Read these notes. {facts} "
        f"Where does {people[1][0]} live, and what does {people[-1][0]} do on weekends?"
    )
    match tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        case str() as text:
            return tokenizer.encode(text, add_special_tokens=False)
        case _:
            raise TypeError("untokenized chat rendering must return text")


def complete(url: str, prompt: list[int]) -> CompletionResponse:
    """The server's greedy answer to `prompt`, with its token IDs."""
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest, CompletionResponse

    request = CompletionRequest.model_validate(
        {
            "model": CHECKPOINT,
            "prompt": prompt,
            "max_tokens": ANSWER,
            "temperature": 0,
            "ignore_eos": True,
            "return_token_ids": True,
        }
    )
    return post(f"{url}/v1/completions", request, CompletionResponse)


def cached(response: CompletionResponse) -> int | None:
    """The prompt tokens the server reports cached for `response`."""
    details = response.usage.prompt_tokens_details if response.usage else None
    return None if details is None else details.cached_tokens


def loaded(url: str) -> float:
    """The bytes the server reports loaded from host memory."""
    from prometheus_client.parser import text_string_to_metric_families

    response: HTTPResponse = urllib.request.urlopen(f"{url}/metrics", timeout=30)
    with response:
        text = response.read().decode()
    return sum(
        sample.value
        for family in text_string_to_metric_families(text)
        if family.name == LOADED
        for sample in family.samples
        if sample.name == f"{LOADED}_total"
    )


@pytest.mark.feature(name="KV cache offloading")
def test_serves_evicted_prefix_from_host_memory(tokenizer: PreTrainedTokenizerBase) -> None:
    """An evicted prompt reloads from host memory and matches a resident device cache answer."""
    first, *others = (ask(tokenizer, people) for people in NOTES)
    hit = len(first) // BLOCK * BLOCK
    with serve(SERVED) as url:
        _ = complete(url, first)
        resident = complete(url, first)
    assert cached(resident) == hit
    with serve([*SERVED, "--kv-offloading-size", "1"]) as url:
        _ = complete(url, first)
        for prompt in others:
            _ = complete(url, prompt)
        assert loaded(url) == 0
        reloaded = complete(url, first)
        assert loaded(url) > 0
    assert cached(reloaded) == hit
    assert reloaded.choices[0].token_ids == resident.choices[0].token_ids


def generate(llm: LLM, prompt: list[int]) -> RequestOutput:
    """The greedy answer of `llm` to `prompt` alone."""
    params = SamplingParams(temperature=0, max_tokens=ANSWER, ignore_eos=True)
    (output,) = llm.generate(TokensPrompt(prompt_token_ids=prompt), params)
    return output


@pytest.mark.feature(name="KV cache offloading")
def test_reloads_part_of_a_chunk(
    tokenizer: PreTrainedTokenizerBase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host chunks reload whole or partially while preserving batch-invariant outputs."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with leased_llm(
        CHECKPOINT,
        revision=INVENTORY.revisions[CHECKPOINT],
        dtype="bfloat16",
        generation_config="vllm",
        max_model_len=160,
        num_gpu_blocks_override=160 // BLOCK + 1,
        disable_log_stats=False,
        kv_offloading_size=1,
        kv_transfer_config=KVTransferConfig(kv_connector_extra_config={"blocks_per_chunk": 2}),
    ) as llm:
        first, *others = (ask(tokenizer, people) for people in LONGER)
        assert len(first) // BLOCK == 6
        computed = generate(llm, first)
        for prompt in others:
            _ = generate(llm, prompt)
        shared = first[: 3 * BLOCK] + others[0][3 * BLOCK :]
        assert generate(llm, shared).num_cached_tokens == 2 * BLOCK
        before = counter(llm, LOADED)
        reloaded = generate(llm, first)
        assert counter(llm, LOADED) > before
        assert reloaded.num_cached_tokens == 6 * BLOCK
        assert reloaded.outputs[0].token_ids == computed.outputs[0].token_ids


def sequential(offloading: float | None = None) -> AbstractContextManager[LLM]:
    """One-request-at-a-time engine on 12 cache blocks with optional host offloading."""
    return leased_llm(
        CHECKPOINT,
        revision=INVENTORY.revisions[CHECKPOINT],
        dtype="bfloat16",
        generation_config="vllm",
        max_model_len=12 * BLOCK,
        max_num_seqs=1,
        max_num_batched_tokens=64,
        num_gpu_blocks_override=13,
        async_scheduling=False,
        disable_log_stats=False,
        kv_offloading_size=offloading,
    )


@pytest.mark.feature(name="KV cache offloading")
def test_reuses_blocks_once_their_store_ends(
    tokenizer: PreTrainedTokenizerBase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reusing blocks with a pending host store fences on the store before overwriting."""
    first, second = (ask(tokenizer, people) for people in TEN)
    with sequential() as oracle:
        _ = generate(oracle, first)
        resident = generate(oracle, first)
        alone = generate(oracle, second)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    # vLLM's in-process shutdown empties torch's accelerator caches, which RNGD has none of.
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_host_cache", lambda: None)
    pending: list[int] = []
    flush = OffloadingConnectorWorker.handle_preemptions

    def spy(self: OffloadingConnectorWorker, metadata: OffloadingConnectorMetadata) -> None:
        deferred = self._unsubmitted_store_jobs  # pyright: ignore[reportPrivateUsage]
        unsubmitted = {job_id for job_id, *_ in deferred}.union(metadata.store_jobs)
        pending.append(len((metadata.jobs_to_flush or set()) & unsubmitted))
        flush(self, metadata)

    monkeypatch.setattr(OffloadingConnectorWorker, "handle_preemptions", spy)
    with sequential(1) as llm:
        params = [
            SamplingParams(temperature=0, max_tokens=1),
            SamplingParams(temperature=0, max_tokens=ANSWER, ignore_eos=True),
        ]
        prompts = [TokensPrompt(prompt_token_ids=prompt) for prompt in (first, second)]
        _, taken = llm.generate(prompts, params)
        reloaded = generate(llm, first)
        assert counter(llm, LOADED) > 0
        assert reloaded.num_cached_tokens == resident.num_cached_tokens == 9 * BLOCK
        assert reloaded.outputs[0].token_ids == resident.outputs[0].token_ids
        assert taken.outputs[0].token_ids == alone.outputs[0].token_ids
        assert any(pending), pending


@pytest.mark.feature(name="KV cache offloading")
def test_keeps_preempted_requests(
    tokenizer: PreTrainedTokenizerBase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preempted requests resume from offloaded host blocks with matching greedy outputs."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    orders = (*NINE, NOTES[2] + NOTES[0] + NOTES[1], NOTES[0] + NOTES[2] + NOTES[1])
    requests = [TokensPrompt(prompt_token_ids=ask(tokenizer, people)) for people in orders]

    def start(
        blocks: int | None = None, offloading: float | None = None
    ) -> AbstractContextManager[LLM]:
        return leased_llm(
            CHECKPOINT,
            revision=INVENTORY.revisions[CHECKPOINT],
            dtype="bfloat16",
            generation_config="vllm",
            max_model_len=512,
            max_num_seqs=len(requests),
            max_num_batched_tokens=64,
            num_gpu_blocks_override=blocks,
            disable_log_stats=False,
            kv_offloading_size=offloading,
        )

    def answers(llm: LLM) -> list[list[int]]:
        # Each prompt and its answer span most of a context.
        params = SamplingParams(temperature=0, max_tokens=160, ignore_eos=True)
        return [list(output.outputs[0].token_ids) for output in llm.generate(requests, params)]

    with start() as oracle:
        expected = answers(oracle)
    with start(blocks=40, offloading=1) as llm:
        assert answers(llm) == expected
        assert counter(llm, PREEMPTED) > 0
        assert counter(llm, LOADED) > 0
