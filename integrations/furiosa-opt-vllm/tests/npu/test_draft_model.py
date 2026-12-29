"""A model drafter loaded beside its target preserves target decoding."""

from __future__ import annotations

import gc
from collections.abc import Callable, Generator
from dataclasses import replace

import pytest
import torch
from integrations.conftest import INVENTORY, Device, Session
from integrations.reference import CausalReference, GreedyCache, Reference
from integrations.vllm_test_support import leased_llm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from vllm import LLM, SamplingParams
from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.metrics.reader import Counter
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder.contracts import Section
from furiosa_opt_vllm.decoder.drafter import Drafter
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.runner import Causal
from furiosa_opt_vllm.decoder.speculative import Draft, speculative

TARGET = "Qwen/Qwen3-1.7B"
TEXT = "The quick brown fox jumps over the lazy dog. " * 8
PROMPT = f"Copy the following text exactly, without any explanation:\n{TEXT}"
DRAFTED = "vllm:spec_decode_num_draft_tokens"
ACCEPTED = "vllm:spec_decode_num_accepted_tokens"
SERVED = {
    "model": TARGET,
    "revision": INVENTORY.revisions[TARGET],
    "dtype": "bfloat16",
    "max_model_len": 2048,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 32,
    "generation_config": "vllm",
}


def refusal(load: Callable[[], Drafter]) -> str:
    """The option `load` refuses; the `except` clause drops the refusal, and with it any model
    loaded before it, before another load takes the chips."""
    try:
        _ = load()
    except Refused as error:
        return error.option
    raise AssertionError("the draft model loaded")


@pytest.fixture(scope="module")
def config() -> VllmConfig:
    """A Qwen3-0.6B target that Qwen3-0.6B drafts for on the target's chip."""
    return EngineArgs(
        model="Qwen/Qwen3-0.6B",
        revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"],
        dtype="bfloat16",
        max_model_len=2048,
        speculative_config={
            "method": "draft_model",
            "model": "Qwen/Qwen3-0.6B",
            "revision": INVENTORY.revisions["Qwen/Qwen3-0.6B"],
            "num_speculative_tokens": 3,
        },
    ).create_engine_config()


@pytest.fixture(scope="module")
def draft(config: VllmConfig) -> Draft:
    draft = speculative(config, Section.parse(config))
    assert isinstance(draft, Draft)
    return draft


@pytest.fixture(scope="module")
def reference() -> CausalReference:
    """Transformers' FP32 draft model, which tells ties the engine's BF16 rounds apart."""
    return AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"], dtype=torch.float32
    ).eval()


@pytest.fixture
def target(config: VllmConfig) -> Generator[Decoder]:
    """The target loaded as the runner loads it, released after each test before another load
    takes the chip."""
    # A failed earlier test's models sit in its traceback's reference cycle until a collection,
    # and they hold the chip this load opens.
    _ = gc.collect()
    with Device.open(1) as device, device.bind():
        decoder = Decoder.load(config)
        try:
            yield decoder
        finally:
            del decoder
            _ = gc.collect()


def test_proposes_greedy_drafts(
    config: VllmConfig, draft: Draft, target: Decoder, reference: CausalReference
) -> None:
    """Drafts proposed together are each request's greedy drafts of its known tokens after rejected
    and accepted suffixes, retirement and reset with reassigned blocks, also when its known tokens
    take more than one call's rows."""
    spec = target.model.spec
    assert spec.architecture == "Qwen3ForCausalLM"
    (cache,) = spec.cache
    assert isinstance(cache, engine.decoder.cache.Spec.Paged)
    block = cache.block_size
    # The runner's requests and batch, which a proposal reads and its sampled tokens extend.
    runner = Causal(config)
    runner.input_batch = InputBatch(
        max_num_reqs=2,
        max_model_len=2048,
        max_num_batched_tokens=32,
        device=torch.device("cpu"),
        vocab_size=151936,
        block_sizes=[block],
        kernel_block_sizes=[block],
        max_num_blocks_per_req=[128],
    )
    drafter = Drafter.load(draft, target, config.model_config)
    assert drafter.decoder.loaded is not None
    drafter.allocate(256, runner.requests)
    match AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    ):
        case PreTrainedTokenizerBase() as tokenizer:
            text = tokenizer.encode(
                "Repeat this exactly: The quick brown fox jumps over the lazy dog.\n"
            )
        case _:
            raise TypeError("tokenizer loading must return a pretrained tokenizer")
    rows = drafter.decoder.model.spec.rows
    prompts = {"short": text, "long": (text * (rows // len(text) + 2))[: rows + 3]}
    tables = {"short": list(range(128)), "long": list(range(128, 256))}
    for req_id, prompt in prompts.items():
        runner.requests[req_id] = CachedRequestState(
            req_id=req_id,
            prompt_token_ids=prompt,
            mm_features=[],
            sampling_params=SamplingParams(temperature=0),
            generator=None,
            block_ids=(tables[req_id],),
            num_computed_tokens=0,
            output_token_ids=[],
        )
        _ = runner.input_batch.add_request(runner.requests[req_id])

    proposed: dict[str, list[int]] = {req_id: [] for req_id in prompts}
    # A step's tokens reject a request's first draft, or accept all of its drafts and add one.
    for step, rejected in enumerate([(), ("short",), ("long",)]):
        sampled = {
            req_id: [(proposed[req_id][0] + 1) % 151936]
            if req_id in rejected
            else [*proposed[req_id], 13]
            for req_id in prompts
        }
        for req_id, tokens in sampled.items():
            runner.extend(runner.requests[req_id], tokens)
        if step == 1:
            # Reuse request IDs with the other requests' old cache blocks; retirement must force
            # the draft cache to rebuild each known prefix there.
            for req_id in prompts:
                drafter.retire(req_id)
            runner.requests["short"].block_ids = (tables["long"],)
            runner.requests["long"].block_ids = (tables["short"],)
        elif step == 2:
            # Clearing the session must also invalidate prefixes before block tables move again.
            assert drafter.session is not None
            drafter.session.reset()
            runner.requests["short"].block_ids = (tables["short"],)
            runner.requests["long"].block_ids = (tables["long"],)
        drafts = drafter.propose(runner.input_batch, list(sampled.values()), 3)
        proposed = dict(zip(prompts, drafts, strict=True))
        for req_id, prompt in prompts.items():
            known = [*prompt, *runner.requests[req_id].output_token_ids]
            assert len(proposed[req_id]) == 3, (req_id, proposed[req_id])
            Reference.verify_greedy(reference, known, proposed[req_id])


def test_stops_at_request_block_table_end(
    config: VllmConfig, draft: Draft, target: Decoder, reference: CausalReference
) -> None:
    """Drafts stop when the request has no cache slots beyond its block table."""
    spec = target.model.spec
    assert spec.architecture == "Qwen3ForCausalLM"
    (cache,) = spec.cache
    assert isinstance(cache, engine.decoder.cache.Spec.Paged)
    block = cache.block_size
    capacity = 2 * block
    runner = Causal(config)
    runner.input_batch = InputBatch(
        max_num_reqs=1,
        max_model_len=capacity,
        max_num_batched_tokens=32,
        device=torch.device("cpu"),
        vocab_size=151936,
        block_sizes=[block],
        kernel_block_sizes=[block],
        max_num_blocks_per_req=[2],
    )
    req_id = "near-block-boundary"
    request = CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[13] * (capacity - 2),
        mm_features=[],
        sampling_params=SamplingParams(temperature=0),
        generator=None,
        block_ids=(list(range(2)),),
        num_computed_tokens=0,
        output_token_ids=[],
    )
    runner.requests[req_id] = request
    _ = runner.input_batch.add_request(request)
    drafter = Drafter.load(draft, target, config.model_config)
    drafter.allocate(2, runner.requests)

    runner.extend(request, [13])
    proposed = drafter.propose(runner.input_batch, [[13]], 3)[0]
    assert len(proposed) == 2, proposed
    known = [*request.prompt_token_ids, *request.output_token_ids]
    Reference.verify_greedy(reference, known, proposed)

    runner.extend(request, [13])
    proposed = drafter.propose(runner.input_batch, [[13]], 3)[0]
    assert len(proposed) == 1, proposed
    known = [*request.prompt_token_ids, *request.output_token_ids]
    Reference.verify_greedy(reference, known, proposed)


def test_refuses_shorter_window(config: VllmConfig, draft: Draft, target: Decoder) -> None:
    """A draft model must hold as long a context as the target serves."""
    shorter = replace(draft, max_model_len=target.model.spec.window + 1)
    refused = refusal(lambda: Drafter.load(shorter, target, config.model_config))
    assert refused == "speculative_config.model"


def test_refuses_its_cache_dtype(config: VllmConfig, draft: Draft, target: Decoder) -> None:
    """A draft model loads with its admitted cache dtype: the engine compiles Qwen3-0.6B without an
    FP8 cache and refuses one before it reads any weights."""
    fp8 = replace(draft, cache_dtype="float8_e4m3fn")
    refused = refusal(lambda: Drafter.load(fp8, target, config.model_config))
    assert refused == "speculative_config.model"


def test_refuses_another_vocabulary(draft: Draft) -> None:
    """A draft model must take the target's token IDs: Qwen3-Embedding-0.6B's 151669-token
    vocabulary is not Qwen3-0.6B's."""
    config = EngineArgs(
        model="Qwen/Qwen3-Embedding-0.6B",
        revision=INVENTORY.revisions["Qwen/Qwen3-Embedding-0.6B"],
        runner="pooling",
        convert="embed",
        dtype="bfloat16",
    ).create_engine_config()
    _ = gc.collect()
    with Device.open(1) as device, device.bind():
        target: Decoder | None = Decoder.load(config)
        try:
            refused = refusal(lambda: Drafter.load(draft, target, config.model_config))
            assert refused == "speculative_config.model"
        finally:
            target = None
            _ = gc.collect()


@pytest.fixture(scope="module", name="_baseline")
def baseline() -> list[list[int]]:
    """The target's batch-invariant greedy tokens of `PROMPT` alone, without drafts, from an
    engine that releases its chip first."""
    _ = gc.collect()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_BATCH_INVARIANT", "1")
        with leased_llm(**SERVED) as llm:
            result = llm.generate(PROMPT, SamplingParams(temperature=0, max_tokens=64))[0]
            assert result.prompt_token_ids is not None
            return [list(result.prompt_token_ids), list(result.outputs[0].token_ids)]


@pytest.fixture(scope="module")
def llm(_baseline: list[list[int]]) -> Generator[LLM]:
    """The same engine as the baseline's, drafting with Qwen3-0.6B."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_BATCH_INVARIANT", "1")
        with leased_llm(
            **SERVED,
            disable_log_stats=False,
            speculative_config={
                "method": "draft_model",
                "model": "Qwen/Qwen3-0.6B",
                "revision": INVENTORY.revisions["Qwen/Qwen3-0.6B"],
                "num_speculative_tokens": 3,
            },
        ) as llm:
            yield llm


def counter(llm: LLM, name: str) -> float:
    """vLLM's counter `name`, summed over its labels."""
    return sum(
        metric.value
        for metric in llm.get_metrics()
        if isinstance(metric, Counter) and metric.name == name
    )


@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
def test_keeps_greedy(llm: LLM, _baseline: list[list[int]], pytestconfig: pytest.Config) -> None:
    """Drafts keep the target's greedy tokens: the bits of the same engine's tokens without drafts,
    alone and batched with another request, and Transformers' greedy tokens."""
    prompt, expected = _baseline
    drafted, accepted = counter(llm, DRAFTED), counter(llm, ACCEPTED)
    params = SamplingParams(temperature=0, max_tokens=64)
    alone = list(llm.generate(PROMPT, params)[0].outputs[0].token_ids)
    batched = llm.generate([PROMPT, "Describe the water cycle."], params)
    assert alone == expected
    assert list(batched[0].outputs[0].token_ids) == expected
    revision = INVENTORY.revisions[TARGET]
    reference_config = AutoConfig.from_pretrained(TARGET, revision=revision)
    GreedyCache.of(Session.of(pytestconfig)).verify(
        TARGET,
        prompt,
        expected,
        revision=revision,
        load_reference=lambda: Reference.load(TARGET, reference_config, revision=revision),
    )
    drafted, accepted = counter(llm, DRAFTED) - drafted, counter(llm, ACCEPTED) - accepted
    assert drafted > 0
    # Exercise acceptance without making a workload-specific acceptance rate a correctness test.
    assert accepted > 0


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_sampling_finishes(llm: LLM) -> None:
    """Rejection sampling finishes seeded requests drafted together."""
    _ = llm.generate(PROMPT, SamplingParams(temperature=0, max_tokens=1))
    results = llm.generate(
        [PROMPT, "Describe the water cycle."],
        SamplingParams(temperature=0.7, seed=17, max_tokens=16),
    )
    assert all(result.finished and result.outputs[0].token_ids for result in results)
