"""Draw each request's next token on the host as vLLM draws it, under a server's watermark and a
request's trace replay.

It draws from the scores of the vocabulary. A decoder call returns none yet, so startup and
`validate_request` refuse what needs it, and no step draws here until one does."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, final

import numpy as np
import torch
from typing_extensions import override
from vllm.v1.outputs import SamplingMaskLists
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler, random_sample
from vllm.v1.sample.sampler import Sampler
from vllm.v1.watermarking import DualKeyGumbelWatermarker, create_watermarker
from vllm.v1.worker.gpu.sample.watermark import repeated_context_mask

if TYPE_CHECKING:
    from collections.abc import Mapping, Set

    from vllm.config import VllmConfig
    from vllm.config.model import LogprobsMode
    from vllm.config.watermarking import WatermarkConfig
    from vllm.v1.outputs import LogprobsLists
    from vllm.v1.sample.metadata import SamplingMetadata
    from vllm.v1.watermarking import Watermarker
    from vllm.v1.worker.gpu_input_batch import InputBatch

    from furiosa_opt_vllm.decoder.inputs import State


@dataclass(frozen=True, slots=True)
class Sampling:
    """vLLM's sampler, which draws each request's next token from its one sampled row, or vLLM's
    watermark token for a request that keeps a server's watermark."""

    sampler: Sampler
    watermark: Watermark | None = None
    # Whether vLLM asks for the tokens each sampled row could have drawn.
    masks: bool = False

    @classmethod
    def parse(cls, config: VllmConfig) -> Sampling:
        """vLLM's sampler as `config` samples, under its watermark if it sets one."""
        model, settings = config.model_config, config.watermark_config
        return cls(
            Sampler(model.logprobs_mode, model.use_fp64_gumbel),
            None
            if settings is None
            else Watermark(create_watermarker(settings), settings, model.use_fp64_gumbel),
            model.return_sampling_mask,
        )

    def draw(
        self, scores: Mapping[str, torch.Tensor], state: State
    ) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """The token of each request that `scores` gives a row of the vocabulary, the logprobs of
        every batch row, and its supports if vLLM asks for them. A seeded request's `state` keeps
        its random stream before the draw, and no other request's stream advances."""
        batch, ids = state.batch, state.batch.req_ids
        # The sampler draws for every batch row: a request without scores takes a zero row, made
        # only for it.
        logits = torch.stack([scores.get(req_id, torch.zeros(batch.vocab_size)) for req_id in ids])
        sampled = {row for row, req_id in enumerate(ids) if req_id in scores}
        streams = {row: generator.get_state() for row, generator in batch.generators.items()}
        for row in streams.keys() & sampled:
            position = len(state.requests[ids[row]].output_token_ids)
            state.draws.setdefault(ids[row], {})[position] = streams[row]
        drawn, logprobs, masks = self.sample(logits, state, sampled)
        for row in streams.keys() - sampled:
            _ = batch.generators[row].set_state(streams[row])
        return {ids[row]: drawn[row] for row in sampled}, logprobs, masks

    def sample(
        self, logits: torch.Tensor, state: State, sampled: Set[int]
    ) -> tuple[list[list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """Each request's token from its one row of `logits`, in batch order, and its logprobs, with
        the supports of the `sampled` rows if vLLM asks for them; other rows only fill it."""
        forced = replayed(state, sampled)
        support = None
        if self.watermark is None and not forced and not self.masks:
            result = self.sampler.forward(logits, state.batch.sampling_metadata)
        else:
            steered = _Steered(self, state, forced)
            result = steered.forward(logits, state.batch.sampling_metadata)
            if self.masks and steered.processed is not None:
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


@dataclass(frozen=True, slots=True)
class Watermark:
    """A server's watermark, whose race between two keys takes float64 noise if `fp64`, as vLLM's
    does under --use-fp64-gumbel."""

    watermarker: Watermarker
    config: WatermarkConfig
    fp64: bool

    def apply(self, logits: torch.Tensor, sampled: torch.Tensor, state: State) -> torch.Tensor:
        """The `sampled` tokens of the batch, with the watermark's drawn from the processed `logits`
        for each request that keeps it and samples at a temperature, unless its context repeats in
        the searched history."""
        batch = state.batch
        rows = torch.tensor(
            [
                row
                for row, req_id in enumerate(batch.req_ids)
                if (params := state.requests[req_id].sampling_params) is not None
                and params.watermarking
                and params.temperature != 0
            ],
            dtype=torch.int64,
        )
        contexts = self._contexts(batch, rows)
        if self.config.deduplicate_contexts != "none":
            prompted = self.config.deduplicate_contexts == "all"
            kept = ~repeated_context_mask(
                batch.token_ids_cpu_tensor,
                rows,
                batch.num_prompt_tokens_cpu_tensor,
                batch.num_tokens_no_spec_cpu_tensor,
                contexts,
                self.config.deduplicate_contexts_max_history,
                include_prompt=prompted,
                skip_partial_context=prompted,
            )
            rows, contexts = rows[kept], contexts[kept]
        generators = {
            index: batch.generators[row]
            for index, row in enumerate(rows.tolist())
            if row in batch.generators
        }
        return sampled.index_copy(0, rows, self._draw(logits[rows], contexts, generators))

    def _contexts(self, batch: InputBatch, rows: torch.Tensor) -> torch.Tensor:
        """The last generated tokens of each of `rows`, -1 before the first."""
        known = batch.num_tokens_no_spec_cpu_tensor[rows].long().unsqueeze(-1)
        positions = known + torch.arange(-self.config.context_width, 0)
        prompt = batch.num_prompt_tokens_cpu_tensor[rows].long().unsqueeze(-1)
        tokens = batch.token_ids_cpu_tensor[rows.unsqueeze(-1), positions.clamp(min=0)].long()
        return torch.where(positions >= prompt, tokens, -1)

    def _draw(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        generators: Mapping[int, torch.Generator],
    ) -> torch.Tensor:
        match self.watermarker:
            # vLLM routes between two keys on its device sampler's random stream, which needs
            # Triton; with an alpha of 0 or 1 it draws the one key itself.
            case DualKeyGumbelWatermarker(alpha=alpha) as keys if 0 < alpha < 1:
                odds = torch.tensor([1 - alpha, alpha]).repeat(len(logits), 1)
                return torch.where(
                    random_sample(odds, dict(generators), self.fp64) == 1,
                    keys.target_watermarker.sample(logits, contexts).token_ids,
                    keys.draft_watermarker.sample(logits, contexts).token_ids,
                )
            case watermarker:
                return watermarker.sample(logits, contexts).token_ids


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
