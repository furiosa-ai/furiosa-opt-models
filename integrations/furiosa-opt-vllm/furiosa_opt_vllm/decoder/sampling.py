"""Draw each request's next token on the host as vLLM draws it, under a server's watermark and a
request's trace replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, final

import numpy as np
import torch
from typing_extensions import override
from vllm.v1.outputs import SamplingMaskLists
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
from vllm.v1.watermarking import create_watermarker

from furiosa_opt_vllm.decoder.drafter import Drafter
from furiosa_opt_vllm.decoder.rejection import Speculation
from furiosa_opt_vllm.decoder.speculative import Draft, Method
from furiosa_opt_vllm.decoder.watermark import Watermark

if TYPE_CHECKING:
    from collections.abc import Mapping, Set

    from vllm.config import VllmConfig
    from vllm.config.model import LogprobsMode
    from vllm.v1.outputs import LogprobsLists
    from vllm.v1.sample.metadata import SamplingMetadata

    from furiosa_opt_vllm.decoder.model import Decoder
    from furiosa_opt_vllm.decoder.rejection import Proposer
    from furiosa_opt_vllm.decoder.speculative import Speculative
    from furiosa_opt_vllm.decoder.state import State


def choose(
    config: VllmConfig, speculative: Speculative | None, target: Decoder | None
) -> Sampling | Speculation:
    """Choose sampling or rejection; a draft model loads beside the `target` decoder."""
    model = config.model_config
    sampler = Sampler(model.logprobs_mode, model.use_fp64_gumbel)
    match speculative:
        case None:
            settings = config.watermark_config
            if settings is None:
                return Sampling(sampler)
            mark = Watermark(create_watermarker(settings), settings, model.use_fp64_gumbel)
            return Sampling(sampler, mark)
        case Method.NGRAM:
            proposer: Proposer = NgramProposer(config)
        case Method.SUFFIX:
            proposer = SuffixDecodingProposer(config)
        case Draft():
            proposer = Drafter.load(speculative, target, model)
        case _:
            assert_never(speculative)
    return Speculation(RejectionSampler(sampler), proposer)


def replayed(state: State, sampled: Set[int]) -> dict[int, int]:
    """The token a request's trace forces in each of the `sampled` batch rows that replays one."""
    requests = {row: state.requests[state.batch.req_ids[row]] for row in sampled}
    return {
        row: trace[len(request.output_token_ids)]
        for row, request in requests.items()
        if request.sampling_params is not None
        and (trace := request.sampling_params.trace_decode_token_ids) is not None
        and len(request.output_token_ids) < len(trace)
    }


def supports(distribution: torch.Tensor, sampled: Set[int]) -> SamplingMaskLists:
    """In vLLM's layout over every row, the tokens a `sampled` row could have drawn, where its
    `distribution` is finite; other rows have none."""
    rows = [
        torch.isfinite(scores).nonzero().flatten().numpy().astype(np.int32)
        if row in sampled
        else np.empty(0, dtype=np.int32)
        for row, scores in enumerate(distribution)
    ]
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    _ = np.cumsum([len(tokens) for tokens in rows], out=offsets[1:])
    return SamplingMaskLists(np.concatenate(rows), offsets)


@dataclass(frozen=True, slots=True)
class Sampling:
    """vLLM's sampler, which draws each request's next token from its one sampled row, or vLLM's
    watermark token for a request that keeps a server's watermark."""

    sampler: Sampler
    watermark: Watermark | None = None

    def sample(
        self, logits: torch.Tensor, state: State, sampled: Set[int], *, masks: bool = False
    ) -> tuple[list[list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """Each request's token from its one row of `logits`, in batch order, and its logprobs, with
        the supports of the `sampled` rows if vLLM asks for `masks`; other rows only fill it."""
        forced = replayed(state, sampled)
        support = None
        if self.watermark is None and not forced and not masks:
            result = self.sampler.forward(logits, state.batch.sampling_metadata)
        else:
            steered = _Steered(self, state, forced)
            result = steered.forward(logits, state.batch.sampling_metadata)
            if masks and steered.processed is not None:
                support = supports(steered.processed, sampled)
        logprobs = result.logprobs_tensors
        return (
            result.sampled_token_ids.tolist(),
            None if logprobs is None else logprobs.tolists(),
            support,
        )


@final
class _Steered(Sampler):
    """vLLM's sampler for one step, whose tokens the watermark draws and then a trace forces."""

    def __init__(self, sampling: Sampling, state: State, forced: Mapping[int, int]) -> None:
        base = sampling.sampler
        super().__init__(base.logprobs_mode, base.use_fp64_gumbel)
        # vLLM then returns the scores it samples from, which the watermark and masks read.
        self.topk_topp_sampler = TopKTopPSampler("processed_logits", base.use_fp64_gumbel)
        self.watermark = sampling.watermark
        self.state = state
        self.forced = forced
        self.processed: torch.Tensor | None = None

    @override
    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        logprobs_mode_override: LogprobsMode | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        tokens, distribution = super().sample(logits, sampling_metadata)
        if sampling_metadata.all_greedy:
            processed = logits
        else:
            assert distribution is not None
            processed = distribution
            if self.watermark is not None:
                tokens = self.watermark.apply(processed, tokens, self.state)
        for row, token in self.forced.items():
            tokens[row] = token
        self.processed = processed
        if sampling_metadata.max_num_logprobs is None and not sampling_metadata.logprob_token_ids:
            return tokens, None
        match mode := logprobs_mode_override or self.logprobs_mode:
            case "raw_logits" | "raw_logprobs":
                return tokens, None
            case "processed_logits":
                return tokens, processed
            case "processed_logprobs":
                return tokens, Sampler.compute_logprobs(processed)
            case _:
                assert_never(mode)
