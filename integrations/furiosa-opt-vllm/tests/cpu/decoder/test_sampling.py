import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, assert_never, cast

import numpy as np
import pytest
import torch
from support.batches import admitted, batch, scheduled
from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.config.model import LogprobsMode
from vllm.config.watermarking import WatermarkConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.outputs import LogprobsLists, SamplingMaskLists
from vllm.v1.watermarking import create_watermarker
from vllm.v1.worker.cpu.gumbel import gumbel_sample
from vllm.v1.worker.cpu.sampler import CPURandomSampler

from furiosa_opt_vllm.decoder.config.request import greedy
from furiosa_opt_vllm.decoder.inputs import CachedRequestState
from furiosa_opt_vllm.decoder.sampling import Sampling
from furiosa_opt_vllm.decoder.speculative import Speculation, accepted
from furiosa_opt_vllm.decoder.speculative.drafter import NgramProposer, SuffixDecodingProposer


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        (SamplingParams(temperature=0), True),
        (SamplingParams(temperature=1), False),
        (SamplingParams(temperature=0, logprobs=1), False),
        (SamplingParams(temperature=0, prompt_logprobs=1), False),
        (SamplingParams(temperature=0, repetition_penalty=1.1), False),
        (SamplingParams(temperature=0, allowed_token_ids=[1, 2]), False),
        (SamplingParams(temperature=0, logit_bias={1: 1}), False),
        (SamplingParams(temperature=0, trace_decode_token_ids=[1]), False),
        (
            SamplingParams(temperature=0, prompt_logprob_token_ids=np.array([[1]], dtype=np.int32)),
            False,
        ),
    ],
)
def test_requires_unmodified(params: SamplingParams, expected: bool) -> None:
    """Only unmodified greedy requests may bypass the host sampler."""
    assert greedy(params) is expected


def certain(tokens: Sequence[int]) -> torch.Tensor:
    """Logits rows of an 8-token vocabulary, each giving all its probability to its token."""
    logits = torch.full((len(tokens), 8), float("-inf"))
    logits[torch.arange(len(tokens)), torch.tensor(tokens)] = 0
    return logits


@pytest.fixture
def speculation(served: Path) -> Speculation:
    """The host's rejection, beside an ngram proposer that these tests leave idle."""
    config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=16,
        speculative_config={"method": "ngram", "num_speculative_tokens": 2},
    ).create_engine_config()
    return Speculation(NgramProposer(config))


@pytest.mark.usefixtures("platform_env")
def test_keeps_drafts(speculation: Speculation) -> None:
    """Rejection keeps matching drafts and replaces the first mismatch with its sampled token."""
    params = SamplingParams(temperature=0.7)
    drafted = batch([admitted("a", [1, 2], params), admitted("b", [3], params)], {"a": [1, 7]})
    # Request a's rows for its two drafts and the token after them, then request b's row.
    drawn, _ = speculation.sample(certain([1, 2, 3, 4]), [3, 1], drafted)
    assert drawn == [[1, 2], [4]]


@pytest.mark.usefixtures("platform_env")
def test_scores_tokens(speculation: Speculation) -> None:
    """Each kept token's logprob is its own, from the row that sampled it."""
    params = SamplingParams(temperature=0.7, logprobs=0)
    drafted = batch([admitted("a", [1, 2], params), admitted("b", [3], params)], {"a": [1, 7]})
    _, logprobs = speculation.sample(certain([1, 2, 3, 4]), [3, 1], drafted)
    assert logprobs is not None
    assert np.array_equal(logprobs.logprob_token_ids, [[1], [2], [4]])
    assert np.array_equal(logprobs.logprobs, [[0.0], [0.0], [0.0]])
    assert logprobs.cu_num_generated_tokens == [0, 2, 3]


def test_reports_order() -> None:
    """Step output preserves request order and extends only live requests."""
    live = admitted("live", [1, 2], SamplingParams(temperature=0), generated=[3])
    output = scheduled([live]).report({"live": [7], "gone": [9], "idle": []})
    assert output.sampled_token_ids == [[7], [9], []]
    assert live.output_token_ids == [3, 7]


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("variant", ["plain", "rejection", "dual-key"])
def test_matches_fp64(variant: Literal["plain", "rejection", "dual-key"], served: Path) -> None:
    """Seeded draws match vLLM's float64 exponential-race reference."""
    config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        use_fp64_gumbel=True,
        speculative_config={"method": "ngram", "num_speculative_tokens": 2}
        if variant == "rejection"
        else None,
    ).create_engine_config()
    if variant == "dual-key":
        # Startup refuses a watermark until a decoder call returns the scores it draws from.
        config.watermark_config = WatermarkConfig(
            key=7, algorithm="dual_key_gumbel", alpha=0.4419158997424826
        )
    seed = 0 if variant == "plain" else 1
    params = SamplingParams(temperature=1, seed=seed)
    requests = [admitted("a", [1], params, generated=[0])]
    drafted = batch(requests, {}, config=config)
    selection = Speculation(NgramProposer(config)) if variant == "rejection" else Sampling()
    logits = (
        torch.empty(8, dtype=torch.float64)
        .exponential_(generator=torch.Generator().manual_seed(0))
        .log()
        .float()[None]
    )
    if variant == "dual-key":
        logits = torch.arange(8, dtype=torch.float32)[None] / 8
    idx = torch.tensor([0], dtype=torch.int64)
    temp = torch.ones(1, dtype=torch.float32)
    seeds = torch.tensor([seed], dtype=torch.int64)
    pos = torch.tensor([1], dtype=torch.int64)
    reference = gumbel_sample(logits, idx, temp, seeds, pos, False, False, use_fp64=True)
    if config.watermark_config is not None:
        reference = (
            create_watermarker(config.watermark_config)
            .sample(
                logits,
                torch.tensor([[-1, -1, -1, 0]]),
                CPURandomSampler(idx, temp, seeds, pos, use_fp64=True),
            )
            .token_ids
        )
    match selection:
        case Speculation():
            # A zero-probability draft must recover a token, never emit the bonus token.
            logits = torch.tensor(
                [
                    -0.37614334,
                    -0.33671010,
                    -0.91682160,
                    0.23631993,
                    -0.72290897,
                    -2.36353111,
                    -2.07986927,
                    -math.inf,
                ]
            ).repeat(2, 1)
            drafted = batch(requests, {"a": [7]}, config=config)
            reference = gumbel_sample(
                logits[:1], idx, temp, seeds, pos, False, False, use_fp64=True
            )
            assert int(reference[0]) != 7
            tokens, _ = selection.sample(logits.clone(), [2], drafted)
        case Sampling():
            tokens, _, _ = selection.sample(logits.clone(), drafted)
        case _:
            assert_never(selection)
    assert tokens == cast("list[list[int]]", reference[:, None].tolist()), (
        tokens,
        reference.tolist(),
    )


def test_tokens_match_logits() -> None:
    """Greedy rejection keeps each draft's token while it matches, then the first that differs."""
    # No draft, all drafts accepted, a mismatch, and a placeholder that rejection refuses.
    targets = [[5], [1, 2, 3, 4], [1, 2, 3, 4], [6, 7, 8]]
    drafts = [[], [1, 2, 3], [1, 9, 3], [-1, 7]]
    assert [accepted(t, d) for t, d in zip(targets, drafts, strict=True)] == [
        [5],
        [1, 2, 3, 4],
        [1, 2],
        [6],
    ]


def configured(
    checkpoint: Path,
    *,
    mode: LogprobsMode = "raw_logprobs",
    masks: bool = False,
    trace: bool = False,
) -> VllmConfig:
    """vLLM's configuration of the checkpoint in `checkpoint` under the sampling options."""
    return EngineArgs(
        model=str(checkpoint),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        logprobs_mode=mode,
        return_sampling_mask=masks,
        enable_trace_replay=trace,
    ).create_engine_config()


def drawn_by(
    config: VllmConfig, requests: Sequence[CachedRequestState], *, scored: int | None = None
) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
    """What a step draws whose first `scored` requests, or all, have scores rising by token ID."""
    values = {request.req_id: torch.arange(8.0) for request in requests[:scored]}
    return Sampling().draw(values, batch(requests, config=config))


@pytest.mark.usefixtures("platform_env")
def test_scores_trace(served: Path) -> None:
    """Trace replay reports the forced token's logprob and rank at its generated position."""
    params = SamplingParams(temperature=0, logprobs=1, trace_decode_token_ids=[5, 6])
    traced = admitted("traced", [1], params, generated=[5])

    drawn, logprobs, _ = drawn_by(configured(served, trace=True), [traced])

    assert logprobs is not None
    distribution = torch.arange(8, dtype=torch.float32).log_softmax(0)
    assert drawn == {"traced": [6]}
    assert logprobs.logprob_token_ids[0].tolist() == [6, 7]
    assert logprobs.logprobs[0][0] == pytest.approx(float(distribution[6]))
    assert logprobs.sampled_token_ranks[0] == int((distribution >= distribution[6]).sum())


@pytest.mark.usefixtures("platform_env")
def test_reports_support(served: Path) -> None:
    """Sampling masks report top-k support for sampled requests and nothing for idle requests."""
    params = SamplingParams(temperature=1, top_k=3, seed=1)
    drawing, waiting = admitted("drawing", [1], params), admitted("waiting", [1], params)
    config = configured(served, mode="processed_logprobs", masks=True)

    drawn, _, masks = drawn_by(config, [drawing, waiting], scored=1)

    assert drawn.keys() == {"drawing"}
    assert masks is not None and masks.to_nested_list() == [[5, 6, 7], []]


@pytest.mark.usefixtures("platform_env")
def test_greedy_ignores_top_k(served: Path) -> None:
    """A greedy request keeps its full support and scores, alone or beside a sampled one."""
    config = configured(served, mode="processed_logprobs", masks=True)
    greedy = admitted("greedy", [1], SamplingParams(temperature=0, top_k=2, logprobs=0))
    sampled = admitted("sampled", [1], SamplingParams(temperature=1, top_k=2, seed=1))
    every = list(range(8))
    for requests, supports in (([greedy], [every]), ([greedy, sampled], [every, [6, 7]])):
        _, logprobs, masks = drawn_by(config, requests)
        assert masks is not None and masks.to_nested_list() == supports
        assert logprobs is not None
        best = torch.arange(8.0).log_softmax(0)[7]
        assert logprobs.logprobs[0][0] == pytest.approx(float(best))


def looked_up(checkpoint: Path, settings: Mapping[str, object]) -> VllmConfig:
    """vLLM's configuration that drafts 3 tokens with the speculative `settings`."""
    return EngineArgs(
        model=str(checkpoint),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={"num_speculative_tokens": 3, **settings},
    ).create_engine_config()


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("history", "drafts"),
    [
        ([1, 2, 3, 4, 5, 1, 2, 3], [4, 5, 1]),
        ([7] * 8, [7, 7, 7]),
        ([1, 2, 3, 3, 3, 1, 2, 4, 4, 4, 1, 2], [4, 4, 4]),
        ([7] * 3, [7]),
    ],
    ids=["longest", "repeated", "latest", "short"],
)
def test_proposes_ngram(history: list[int], drafts: list[int], served: Path) -> None:
    """The longest matched suffix drafts what followed its latest occurrence that fills the count,
    or else the longest continuation."""
    settings = {"method": "ngram", "prompt_lookup_min": 2, "prompt_lookup_max": 4}
    params = SamplingParams(temperature=0)
    request = admitted("a", history[:-1], params, generated=history[-1:])
    proposer = NgramProposer(looked_up(served, settings))
    assert proposer.propose(3, batch([request]), [history[-1:]]) == [drafts]


@pytest.mark.usefixtures("platform_env")
def test_proposes_suffix_until_retired(served: Path) -> None:
    """The suffix tree keeps a request it skips a step, and what a retired one generated."""
    params = SamplingParams(temperature=0)
    proposer = SuffixDecodingProposer(looked_up(served, {"method": "suffix"}))
    first = admitted("first", [10, 20, 30, 40, 50, 10, 20], params, generated=[30])
    assert proposer.propose(2, batch([first]), [[30]]) == [[40, 50]]
    first.output_token_ids.extend([40, 50, 60, 70])
    _ = proposer.propose(3, batch([first]), [[40, 50, 60, 70]])
    second = admitted("second", [99, 30], params, generated=[40])
    _ = proposer.propose(3, batch([second]), [[40]])
    assert "first" in proposer.cache.active_requests
    proposer.retire("first")
    assert "first" not in proposer.cache.active_requests
    assert proposer.propose(3, batch([second]), [[40]]) == [[50, 60]]


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "params", [SamplingParams(temperature=0), SamplingParams(temperature=0.7, seed=42)]
)
def test_rejection_keeps_global_stream(speculation: Speculation, params: SamplingParams) -> None:
    """Greedy and seeded rejection leave PyTorch's own random stream where it was."""
    before = torch.get_rng_state()
    drafted = batch([admitted("a", [1, 2], params)], {"a": [1, 7]})
    _ = speculation.sample(certain([1, 2, 3]), [3], drafted)
    assert torch.equal(torch.get_rng_state(), before)
