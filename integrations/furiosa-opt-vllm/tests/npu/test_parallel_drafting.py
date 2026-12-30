"""A parallel draft model drafts a step's positions as one forward of its known tokens and a mask
token at each later position computes them, and keeps the target's greedy tokens."""

from __future__ import annotations

import gc
from collections.abc import Generator
from typing import TYPE_CHECKING, Final

import pytest
import torch
from integrations.conftest import INVENTORY, Device, Session
from integrations.reference import CausalReference, GreedyCache, Reference
from integrations.vllm_test_support import leased_llm
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from vllm import LLM, SamplingParams
from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.metrics.reader import Counter
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.inputs import State
from furiosa_opt_vllm.decoder.runner import Active, Causal, Decoder
from furiosa_opt_vllm.decoder.speculative import Draft, speculative
from furiosa_opt_vllm.decoder.speculative.drafter import Drafter

if TYPE_CHECKING:
    from vllm import RequestOutput

    from furiosa_opt_vllm.worker import FuriosaWorker

TARGET: Final = "Qwen/Qwen3-1.7B"
DRAFT: Final = "amd/PARD-Qwen3-0.6B"
VOCABULARY: Final = 151936
TEXT = "The quick brown fox jumps over the lazy dog. " * 8
PROMPTS: Final = [
    f"Copy the following text exactly, without any explanation:\n{TEXT}",
    "Describe the water cycle.",
]
DRAFTED = "vllm:spec_decode_num_draft_tokens"
ACCEPTED = "vllm:spec_decode_num_accepted_tokens"
# The tokens each prompt generates at most.
LENGTH: Final = 64


@pytest.fixture
def config() -> VllmConfig:
    """The target drafted by the parallel draft model on the target's chip."""
    return EngineArgs(
        model=TARGET,
        revision=INVENTORY.revisions[TARGET],
        dtype="bfloat16",
        max_model_len=2048,
        speculative_config={
            "method": "draft_model",
            "model": DRAFT,
            "revision": INVENTORY.revisions[DRAFT],
            "num_speculative_tokens": 4,
            "parallel_drafting": True,
        },
    ).create_engine_config()


@pytest.fixture(scope="module")
def reference() -> CausalReference:
    """Transformers' FP32 draft model, which tells ties the engine's BF16 rounds apart."""
    return AutoModelForCausalLM.from_pretrained(
        DRAFT, revision=INVENTORY.revisions[DRAFT], dtype=torch.float32
    ).eval()


# The long prompt's known tokens are three rows past a Qwen3-0.6B call, so the first step takes two
# calls whatever the count, and its masks follow the known tokens in the second.
@pytest.mark.parametrize(
    ("count", "disjoint"),
    [(4, False), (18, False), (4, True)],
    ids=["one-call", "two-calls", "separate-draft-chip"],
)
def test_proposes_parallel_drafts(
    config: VllmConfig, reference: CausalReference, count: int, disjoint: bool
) -> None:
    """Each request's drafts are the draft model's greedy tokens at its last known position and
    at `count - 1` mask tokens after it, as one Transformers forward of them all computes them:
    proposed together, after accepted and rejected drafts whose positions the next step writes
    again, and for known tokens that take more than one call's rows. The disjoint case runs the
    target on rank 0's chip and the draft on rank 1's chip."""
    if disjoint and len(Device.installed()) < 2:
        pytest.skip("separate draft placement needs two installed NPU chips")
    with Device.open(2 if disjoint else 1) as devices, devices.bind():
        _propose_parallel_drafts(config, reference, count, disjoint, devices.chips)


def _check_paged_preparation(target: Decoder) -> None:
    """The batch bridge keeps the target's same rows as its existing metadata interface."""
    model, device = target.active, target.device
    (spec,) = model.spec.cache
    keep = engine.decoder.Keep.Range(1, 3)
    sequences = [(3, 0, [[0]], keep, None)]
    tokens = engine.decoder.Input.ids(
        engine.decoder_calls.upload_token_ids([1, 2, 3], VOCABULARY, device)
    )
    results = []
    for composed in [False, True]:
        cache = engine.decoder.Cache(spec, device, 1)
        metadata = (
            engine.decoder_calls.prepare_paged(model, device, sequences, [cache])
            if composed
            else model.metadata(
                [engine.decoder.Sequence(3, 0, [engine.decoder.cache.Table.Paged([0])], keep=keep)],
                [cache],
            ).to_device(device)
        )
        results.append(model.forward(device, tokens, metadata, [cache]).to_host(device).numpy())
    assert results[0].shape == results[1].shape == (2,)
    assert results[0].tolist() == results[1].tolist()
    with pytest.raises(TypeError, match=r"not in device\.Dram"):
        _ = engine.decoder_calls.prepare_paged(target.model, device, sequences, [cache])


def _propose_parallel_drafts(
    config: VllmConfig,
    reference: CausalReference,
    count: int,
    disjoint: bool,
    chips: tuple[int, ...],
) -> None:
    if disjoint:
        config.additional_config = {
            "furiosa": {"draft_placement": {"chips": [chips[1]], "pes": [0, 8]}}
        }
    draft = speculative(config)
    assert isinstance(draft, Draft)
    assert draft.mask is not None
    # A failed earlier case's models sit in its traceback's reference cycle until a collection,
    # and they hold the chip this load opens.
    _ = gc.collect()
    target = Decoder.load(config)
    assert target.model.spec.architecture == "Qwen3ForCausalLM"
    if count == 4 and not disjoint:
        _check_paged_preparation(target)
    (cache,) = target.model.spec.cache
    assert isinstance(cache, engine.decoder.cache.Spec.Paged)
    block = cache.block_size
    # The requests and batch of a runner, which a proposal reads and its sampled tokens extend.
    state = State(
        InputBatch(
            max_num_reqs=2,
            max_model_len=2048,
            max_num_batched_tokens=32,
            device=torch.device("cpu"),
            vocab_size=VOCABULARY,
            block_sizes=[block],
            kernel_block_sizes=[block],
            max_num_blocks_per_req=[128],
        )
    )
    drafter = Drafter.load(draft, target, config.model_config)
    assert isinstance(drafter.decoder.weights, Active)
    drafter.allocate(256, state.requests)
    match AutoTokenizer.from_pretrained(DRAFT, revision=INVENTORY.revisions[DRAFT]):
        case PreTrainedTokenizerBase() as tokenizer:
            text = tokenizer.encode(
                "Repeat this exactly: The quick brown fox jumps over the lazy dog.\n"
            )
        case _:
            raise TypeError("tokenizer loading must return a pretrained tokenizer")
    rows = drafter.decoder.model.spec.rows
    prompts = {
        "short": text,
        "long": (text * (rows // len(text) + 2))[: rows + 3],
    }
    tables = {"short": list(range(128)), "long": list(range(128, 256))}
    for req_id, prompt in prompts.items():
        state.requests[req_id] = CachedRequestState(
            req_id=req_id,
            prompt_token_ids=prompt,
            mm_features=[],
            sampling_params=SamplingParams(temperature=0),
            generator=None,
            block_ids=(tables[req_id],),
            num_computed_tokens=0,
            output_token_ids=[],
        )
        _ = state.batch.add_request(state.requests[req_id])

    proposed: dict[str, list[int]] = {req_id: [] for req_id in prompts}
    # Later drafts a drafter that ignored the mask would propose and this oracle refuses.
    sequential: list[tuple[str, int, int]] = []
    # A step's tokens reject a request's first draft, or accept all of its drafts and add one.
    for rejected in [(), ("short",), ("long",)]:
        sampled = {
            req_id: [(proposed[req_id][0] + 1) % VOCABULARY]
            if req_id in rejected
            else [*proposed[req_id], 13]
            for req_id in prompts
        }
        for req_id, tokens in sampled.items():
            state.extend(state.requests[req_id], tokens)
        drafts = drafter.propose(state.batch, list(sampled.values()), count)
        proposed = dict(zip(prompts, drafts, strict=True))
        for req_id, prompt in prompts.items():
            known = [*prompt, *state.requests[req_id].output_token_ids]
            assert len(proposed[req_id]) == count, (req_id, proposed[req_id])
            Reference.verify_drafts(reference, known, proposed[req_id], mask=draft.mask)
            continued = list(known)
            with torch.inference_mode():
                for _ in range(count):
                    logits = reference(torch.tensor([continued])).logits[0, -1]
                    continued.append(int(logits.argmax()))
            far = Reference.far_drafts(reference, known, continued[len(known) :], mask=draft.mask)
            sequential.extend((req_id, at, token) for at, token, _ in far if at > 0)
    print(f"SEQUENTIAL refused at {len(sequential)} of {3 * 2 * (count - 1)} later drafts")
    # The check passes only for drafts read after mask tokens, not for drafts read after drafts.
    assert sequential


@pytest.mark.feature("Speculative decoding (EAGLE, MTP, Medusa, MLP, parallel drafting)")
@pytest.mark.feature("Sleep mode")
def test_draft_weights_and_cache_follow_sleep_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sleep and restore a speculative draft with vLLM's separate weights and KV-cache tags."""
    # Existing sleep tests use this opt-in for worker callbacks passed to collective_rpc.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    target = "Qwen/Qwen3-0.6B"

    def residency(worker: FuriosaWorker) -> tuple[bool, ...]:
        runner = worker.runner
        assert isinstance(runner, Causal)
        drafter = runner.loaded.drafter
        assert drafter is not None
        return (
            not isinstance(runner.loaded.decoder.weights, Active),
            not runner.ready.caches,
            not isinstance(drafter.decoder.weights, Active),
            drafter.session is None,
        )

    with Device.open(1) as device, device.bind():
        llm: LLM | None = LLM(
            model=target,
            revision=INVENTORY.revisions[target],
            dtype="bfloat16",
            max_model_len=512,
            enable_sleep_mode=True,
            generation_config="vllm",
            speculative_config={
                "method": "draft_model",
                "model": DRAFT,
                "revision": INVENTORY.revisions[DRAFT],
                "num_speculative_tokens": 4,
                "parallel_drafting": True,
            },
        )
        try:
            prompt = "The quick brown fox jumps over the lazy dog."
            params = SamplingParams(temperature=0, max_tokens=16)
            expected = [
                list(output.outputs[0].token_ids) for output in llm.generate([prompt], params)
            ]

            llm.sleep(level=1)
            assert llm.collective_rpc(residency) == [(True, True, True, True)]
            llm.wake_up()
            assert llm.collective_rpc(residency) == [(False, False, False, False)]
            after_level_one = [
                list(output.outputs[0].token_ids) for output in llm.generate([prompt], params)
            ]
            assert after_level_one == expected

            llm.sleep(level=2)
            assert llm.collective_rpc(residency) == [(True, True, True, True)]
            llm.wake_up(tags=["weights"])
            assert llm.collective_rpc(residency) == [(False, True, False, True)]
            _ = llm.collective_rpc("reload_weights")
            llm.wake_up(tags=["kv_cache"])
            assert llm.collective_rpc(residency) == [(False, False, False, False)]
            after_level_two = [
                list(output.outputs[0].token_ids) for output in llm.generate([prompt], params)
            ]
            assert after_level_two == expected
        finally:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()
            llm = None
            _ = gc.collect()


SERVED: Final = {
    "model": TARGET,
    "revision": INVENTORY.revisions[TARGET],
    "dtype": "bfloat16",
    "max_model_len": 2048,
    "generation_config": "vllm",
}


@pytest.fixture(scope="module", name="_baseline")
def baseline() -> list[list[int]]:
    """The target's batch-invariant greedy tokens of each prompt alone, without drafts, from an
    engine that releases its chip first."""
    _ = gc.collect()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_BATCH_INVARIANT", "1")
        with leased_llm(**SERVED) as llm:
            params = SamplingParams(temperature=0, max_tokens=LENGTH)
            return [
                list(llm.generate(prompt, params)[0].outputs[0].token_ids) for prompt in PROMPTS
            ]


# A batch-invariant Qwen3-0.6B call takes 16 rows: four drafts' masks fit one, eighteen take two.
@pytest.fixture(scope="module", params=[4, 18], ids=["one-call", "two-calls"])
def llm(request: pytest.FixtureRequest, _baseline: list[list[int]]) -> Generator[LLM]:
    """The same engine as the baseline's, drafting in parallel."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_BATCH_INVARIANT", "1")
        with leased_llm(
            **SERVED,
            disable_log_stats=False,
            speculative_config={
                "method": "draft_model",
                "model": DRAFT,
                "revision": INVENTORY.revisions[DRAFT],
                "num_speculative_tokens": request.param,
                "parallel_drafting": True,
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


@pytest.mark.feature("Speculative decoding (EAGLE, MTP, Medusa, MLP, parallel drafting)")
def test_keeps_greedy(
    llm: LLM, _baseline: list[list[int]], config: VllmConfig, pytestconfig: pytest.Config
) -> None:
    """Requests drafted alone and together keep the bits of the same engine's tokens without drafts
    and Transformers' greedy tokens, and on copied text the target accepts drafts."""
    revision = INVENTORY.revisions[TARGET]

    def check(results: list[RequestOutput]) -> None:
        for result, expected in zip(results, _baseline, strict=False):
            assert result.prompt_token_ids is not None
            tokens = list(result.outputs[0].token_ids)
            assert tokens == expected
            GreedyCache.of(Session.of(pytestconfig)).verify(
                TARGET,
                result.prompt_token_ids,
                tokens,
                revision=revision,
                load_reference=lambda revision=revision: Reference.load(
                    TARGET, config.model_config.hf_config, revision=revision
                ),
            )

    drafted, accepted = counter(llm, DRAFTED), counter(llm, ACCEPTED)
    check(llm.generate(PROMPTS[:1], SamplingParams(temperature=0, max_tokens=LENGTH)))
    copied = counter(llm, ACCEPTED) - accepted, counter(llm, DRAFTED) - drafted
    print(f"ACCEPTANCE copy: {copied[0]:.0f}/{copied[1]:.0f} drafts")
    assert copied[1] > 0 and copied[0] > 0
    check(llm.generate(PROMPTS, SamplingParams(temperature=0, max_tokens=LENGTH)))
