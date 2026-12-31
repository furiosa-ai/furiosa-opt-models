import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, assert_never

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.config.model import LogprobsMode
from vllm.config.watermarking import WatermarkConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import LogprobsLists, SamplingMaskLists
from vllm.v1.sample.ops.topk_topp_sampler import random_sample
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.watermarking import create_watermarker
from vllm.v1.watermarking.watermarker import RandomSampler
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

from furiosa_opt_vllm.decoder.config import greedy
from furiosa_opt_vllm.decoder.inputs import State
from furiosa_opt_vllm.decoder.runner import draw
from furiosa_opt_vllm.decoder.sampling import Sampling
from furiosa_opt_vllm.decoder.speculative import Speculation, accepted


@dataclass(frozen=True)
class SamplingModelConfig:
    """The vLLM model settings consumed by the plugin's host sampler."""

    logprobs_mode: LogprobsMode = "raw_logprobs"
    use_fp64_gumbel: bool = False
    return_sampling_mask: bool = False


def sampling_config(
    *,
    watermark: Mapping[str, object] | None = None,
    logprobs_mode: LogprobsMode = "raw_logprobs",
    use_fp64_gumbel: bool = False,
    return_sampling_mask: bool = False,
) -> SimpleNamespace:
    """The small, framework-owned config view `Sampling.parse` actually reads."""
    return SimpleNamespace(
        model_config=SamplingModelConfig(logprobs_mode, use_fp64_gumbel, return_sampling_mask),
        watermark_config=(None if watermark is None else WatermarkConfig(**watermark)),
    )


@pytest.fixture
def pytorch_rejection_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the CPU equivalents where vLLM's Triton launch shim has no CPU kernel."""
    from vllm.v1.sample import rejection_sampler

    def expand(
        output: torch.Tensor,
        values: torch.Tensor,
        cumulative_tokens: torch.Tensor,
        replace_from: int,
        replace_to: int,
    ) -> None:
        counts = torch.diff(
            cumulative_tokens,
            prepend=torch.zeros(1, dtype=cumulative_tokens.dtype, device=cumulative_tokens.device),
        )
        expanded = torch.repeat_interleave(values, counts)
        if replace_from != replace_to:
            expanded = torch.where(expanded == replace_from, replace_to, expanded)
        output.copy_(expanded)

    monkeypatch.setattr(rejection_sampler, "_expand", expand)

    def rejection_greedy_sample(
        output_token_ids: torch.Tensor,
        cu_num_draft_tokens: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_argmax: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        is_greedy: torch.Tensor | None,
        max_spec_len: int,
        uniform_probs: torch.Tensor | None,
        synthetic_conditional_rates: torch.Tensor | None,
    ) -> None:
        starts = torch.cat((cu_num_draft_tokens.new_zeros(1), cu_num_draft_tokens[:-1]))
        for request, (start, end) in enumerate(
            zip(starts.tolist(), cu_num_draft_tokens.tolist(), strict=True)
        ):
            if is_greedy is not None and not bool(is_greedy[request]):
                continue
            rejected = False
            for position in range(end - start):
                index = start + position
                draft = int(draft_token_ids[index])
                accepted = draft == int(target_argmax[index])
                if synthetic_conditional_rates is not None:
                    assert uniform_probs is not None
                    accepted = (
                        draft >= 0 and uniform_probs[index] < synthetic_conditional_rates[position]
                    )
                output_token_ids[request, position] = draft if accepted else target_argmax[index]
                if not accepted:
                    rejected = True
                    break
            if not rejected:
                output_token_ids[request, end - start] = bonus_token_ids[request]

    def sample_recovered_tokens(
        output_token_ids: torch.Tensor,
        cu_num_draft_tokens: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_probs: torch.Tensor | None,
        target_probs: torch.Tensor,
        inv_q: torch.Tensor,
        *,
        max_spec_len: int,
    ) -> None:
        starts = torch.cat((cu_num_draft_tokens.new_zeros(1), cu_num_draft_tokens[:-1]))
        for request, (start, end) in enumerate(
            zip(starts.tolist(), cu_num_draft_tokens.tolist(), strict=True)
        ):
            for index in range(start, end):
                if draft_probs is None:
                    residual = target_probs[index].clone()
                    residual[draft_token_ids[index]] = 0
                else:
                    residual = (target_probs[index] - draft_probs[index]).clamp_min_(0)
                output_token_ids[index] = (residual * inv_q[request]).argmax()

    def rejection_random_sample(
        output_token_ids: torch.Tensor,
        cu_num_draft_tokens: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_probs: torch.Tensor | None,
        target_probs: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        recovered_token_ids: torch.Tensor,
        uniform_probs: torch.Tensor,
        is_greedy: torch.Tensor,
        max_spec_len: int,
        synthetic_conditional_rates: torch.Tensor | None,
    ) -> None:
        starts = torch.cat((cu_num_draft_tokens.new_zeros(1), cu_num_draft_tokens[:-1]))
        for request, (start, end) in enumerate(
            zip(starts.tolist(), cu_num_draft_tokens.tolist(), strict=True)
        ):
            if bool(is_greedy[request]):
                continue
            rejected = False
            for position, index in enumerate(range(start, end)):
                draft = int(draft_token_ids[index])
                if draft < 0:
                    accepted = False
                elif synthetic_conditional_rates is not None:
                    accepted = uniform_probs[index] < synthetic_conditional_rates[position]
                else:
                    draft_prob = 1 if draft_probs is None else draft_probs[index, draft]
                    target_prob = target_probs[index, draft]
                    accepted = draft_prob > 0 and target_prob / draft_prob >= uniform_probs[index]
                if accepted:
                    output_token_ids[request, position] = draft
                else:
                    output_token_ids[request, position] = recovered_token_ids[index]
                    rejected = True
                    break
            if not rejected:
                output_token_ids[request, end - start] = bonus_token_ids[request]

    def register_warmup(**_: object) -> None:
        """Satisfy vLLM's kernel wrapper; this CPU stub has no warmup work."""

    rejection_greedy_sample.register_warmup = register_warmup  # type: ignore[attr-defined]
    rejection_random_sample.register_warmup = register_warmup  # type: ignore[attr-defined]
    expand.register_warmup = register_warmup  # type: ignore[attr-defined]
    sample_recovered_tokens.register_warmup = register_warmup  # type: ignore[attr-defined]

    monkeypatch.setattr(rejection_sampler, "_rejection_greedy_sample", rejection_greedy_sample)
    monkeypatch.setattr(rejection_sampler, "_sample_recovered_tokens", sample_recovered_tokens)
    monkeypatch.setattr(rejection_sampler, "_rejection_random_sample", rejection_random_sample)


def test_pytorch_rejection_kernels_matches_vllm_contract(
    pytorch_rejection_kernels: None,
) -> None:
    """The CPU fallback expands cumulative request-token counts and applies replacements."""
    from vllm.v1.sample.rejection_sampler import expand_batch_to_tokens

    values = torch.tensor([3, 0, 4])
    cumulative_tokens = torch.tensor([2, 5, 6])
    assert expand_batch_to_tokens(values, cumulative_tokens, 6).tolist() == [3, 3, 0, 0, 0, 4]
    assert expand_batch_to_tokens(
        values, cumulative_tokens, 6, replace_from=0, replace_to=1
    ).tolist() == [3, 3, 1, 1, 1, 4]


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
        (SamplingParams(temperature=0, prompt_logprob_token_ids=[1]), False),
    ],
)
def test_requires_unmodified(params: SamplingParams, expected: bool) -> None:
    """Only unmodified greedy requests may bypass the host sampler."""
    assert greedy(params) is expected


def admitted(
    req_id: str, prompt: list[int], params: SamplingParams, *, generated: Sequence[int] = ()
) -> CachedRequestState:
    """The runner's state of a request vLLM just scheduled."""
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=params,
        generator=None if params.seed is None else torch.Generator().manual_seed(params.seed),
        block_ids=([0],),
        num_computed_tokens=len(prompt) + len(generated) if generated else 0,
        output_token_ids=list(generated),
    )


def batch(
    requests: Sequence[CachedRequestState],
    drafts: Mapping[str, list[int]] | None = None,
    *,
    vocabulary: int = 8,
) -> InputBatch:
    """vLLM's batch of `requests` in order, each with the `drafts` vLLM schedules for it."""
    batch = InputBatch(
        max_num_reqs=max(len(requests), 2),
        max_model_len=16,
        max_num_batched_tokens=8,
        device=torch.device("cpu"),
        vocab_size=vocabulary,
        block_sizes=[4],
        kernel_block_sizes=[4],
        max_num_blocks_per_req=[4],
        num_spec_tokens=2,
        logitsprocs_need_output_token_ids=True,
    )
    for request in requests:
        _ = batch.add_request(request)
        batch.update_req_spec_token_ids(request, dict(drafts or {}))
    batch.refresh_metadata()
    return batch


def scheduled(
    requests: Sequence[CachedRequestState],
    drafts: Mapping[str, list[int]] | None = None,
    *,
    vocabulary: int = 8,
) -> State:
    """The host state of a step that schedules `requests` in order."""
    live = {request.req_id: request for request in requests}
    return State(batch(requests, drafts, vocabulary=vocabulary), live)


def certain(tokens: Sequence[int]) -> torch.Tensor:
    """Logits rows of an 8-token vocabulary, each giving all its probability to its token."""
    logits = torch.full((len(tokens), 8), float("-inf"))
    logits[torch.arange(len(tokens)), torch.tensor(tokens)] = 0
    return logits


@pytest.fixture
def speculation(served: Path) -> Speculation:
    """vLLM's rejection sampler, beside an ngram proposer that these tests leave idle."""
    config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=16,
        speculative_config={"method": "ngram", "num_speculative_tokens": 2},
    ).create_engine_config()
    return Speculation(RejectionSampler(Sampler()), NgramProposer(config))


@pytest.mark.usefixtures("platform_env")
def test_keeps_drafts(speculation: Speculation, pytorch_rejection_kernels: None) -> None:
    """Rejection keeps matching drafts and replaces the first mismatch with its sampled token."""
    params = SamplingParams(temperature=0.7)
    drafted = batch([admitted("a", [1, 2], params), admitted("b", [3], params)], {"a": [1, 7]})
    # Request a's rows for its two drafts and the token after them, then request b's row.
    drawn, _ = speculation.sample(certain([1, 2, 3, 4]), [3, 1], drafted)
    assert drawn == [[1, 2], [4]]


@pytest.mark.usefixtures("platform_env")
def test_scores_tokens(speculation: Speculation, pytorch_rejection_kernels: None) -> None:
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
def test_matches_fp64(
    variant: Literal["plain", "rejection", "dual-key"],
    served: Path,
    pytorch_rejection_kernels: None,
) -> None:
    """Seeded draws match vLLM's float64 exponential-race reference."""
    config = sampling_config(
        use_fp64_gumbel=True,
        watermark=(
            {"key": 7, "algorithm": "dual_key_gumbel", "alpha": 0.4419158997424826}
            if variant == "dual-key"
            else None
        ),
    )
    params = SamplingParams(temperature=1, seed=0 if variant == "plain" else 1)
    requests = [admitted("a", [1], params, generated=[0])]
    if variant == "rejection":
        framework_config = EngineArgs(
            model=str(served),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            use_fp64_gumbel=True,
            speculative_config={"method": "ngram", "num_speculative_tokens": 2},
        ).create_engine_config()
        selection = Speculation.over(NgramProposer(framework_config), framework_config)
    else:
        selection = Sampling.parse(config)
    logits = (
        torch.empty(8, dtype=torch.float64)
        .exponential_(generator=torch.Generator().manual_seed(0))
        .log()
        .float()[None]
    )
    if variant == "dual-key":
        logits = torch.arange(8, dtype=torch.float32)[None] / 8
    generator = torch.Generator().manual_seed(params.seed)
    reference = random_sample(logits.softmax(-1), {0: generator}, True)
    if config.watermark_config is not None:

        class Reference(RandomSampler):
            def __call__(self, logits: torch.Tensor) -> torch.Tensor:
                return random_sample(logits.softmax(-1), {0: generator}, True)

        reference = (
            create_watermarker(config.watermark_config)
            .sample(
                logits,
                torch.tensor([[-1, -1, -1, 0]]),
                Reference(torch.tensor([0]), torch.ones(1), torch.zeros(1), torch.zeros(1), True),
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
            drafted = batch(requests, {"a": [7]})
            reference = (
                RejectionSampler(Sampler(use_fp64_gumbel=True))
                .forward(
                    SpecDecodeMetadata.make_dummy([[7]], torch.device("cpu")),
                    None,
                    logits.clone(),
                    batch([admitted("a", [1], params)], {"a": [7]}).sampling_metadata,
                )
                .sampled_token_ids
            )
            assert reference[0, 0] != 7 and reference[0, 1] == -1
            reference = reference[:, 0]
            tokens, _ = selection.sample(logits.clone(), [2], drafted)
        case Sampling():
            tokens, _, _ = selection.sample(logits.clone(), scheduled(requests), {0})
        case unreachable:
            assert_never(unreachable)
    assert tokens == reference[:, None].tolist(), (tokens, reference.tolist())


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


def drawn_by(
    requests: Sequence[CachedRequestState],
    mode: LogprobsMode,
    masks: bool,
    *,
    config: SimpleNamespace | None = None,
) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
    """What the plugin sampler draws, with optional V2 sampling-mask output."""
    if config is None:
        config = sampling_config(logprobs_mode=mode, return_sampling_mask=masks)
    values = {requests[0].req_id: [torch.arange(8, dtype=torch.float32)]}
    return draw(
        Sampling.parse(config), scheduled(requests), values, SchedulerOutput.make_empty(), None
    )


@pytest.mark.usefixtures("platform_env")
def test_scores_trace() -> None:
    """Trace replay reports the forced token's logprob and rank at its generated position."""
    params = SamplingParams(temperature=0, logprobs=1, trace_decode_token_ids=[5, 6])
    traced = admitted("traced", [1], params, generated=[5])

    drawn, logprobs, _ = drawn_by([traced], "raw_logprobs", masks=False)

    assert logprobs is not None
    distribution = torch.arange(8, dtype=torch.float32).log_softmax(0)
    assert drawn == {"traced": [6]}
    assert logprobs.logprob_token_ids[0].tolist() == [6, 7]
    assert logprobs.logprobs[0][0] == pytest.approx(float(distribution[6]))
    assert logprobs.sampled_token_ranks[0] == int((distribution >= distribution[6]).sum())


@pytest.mark.usefixtures("platform_env")
def test_reports_support() -> None:
    """Sampling masks report top-k support for sampled requests and nothing for idle requests."""
    params = SamplingParams(temperature=1, top_k=3, seed=1)
    drawing, waiting = admitted("drawing", [1], params), admitted("waiting", [1], params)

    _, _, masks = drawn_by(
        [drawing, waiting],
        "processed_logprobs",
        masks=True,
        config=sampling_config(logprobs_mode="processed_logprobs", return_sampling_mask=True),
    )

    assert masks is not None and masks.to_nested_list() == [[5, 6, 7], []]
