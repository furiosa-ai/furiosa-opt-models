"""Draw each request's tokens on the host as vLLM draws them, and propose the drafts vLLM schedules
next.

- `Sampling` is vLLM's sampler, under a server's watermark and a request's trace replay.
- `Speculation` is vLLM's rejection, and the proposer of the next step's drafts.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, TypeAlias, assert_never

import numpy as np
import torch
from typing_extensions import override
from vllm.v1.outputs import DraftTokenIds, SamplingMaskLists
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler, random_sample
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
from vllm.v1.watermarking import DualKeyGumbelWatermarker, create_watermarker
from vllm.v1.worker.gpu.sample.watermark import repeated_context_mask

from furiosa_opt_vllm.decoder.drafter import Drafter
from furiosa_opt_vllm.decoder.speculative import Draft, Method
from furiosa_opt_vllm.decoder.step import read

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence, Set

    from vllm.config import VllmConfig
    from vllm.config.model import LogprobsMode
    from vllm.config.watermarking import WatermarkConfig
    from vllm.v1.outputs import LogprobsLists
    from vllm.v1.sample.metadata import SamplingMetadata
    from vllm.v1.watermarking import Watermarker
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    import furiosa_opt_models as engine
    from furiosa_opt_vllm.decoder.model import Decoder
    from furiosa_opt_vllm.decoder.speculative import Speculative
    from furiosa_opt_vllm.decoder.step import Token


Proposer: TypeAlias = NgramProposer | SuffixDecodingProposer | Drafter


def choose(
    config: VllmConfig,
    speculative: Speculative | None,
    target: Decoder | None,
    requests: Mapping[str, CachedRequestState],
) -> Sampling | Speculation:
    """Choose sampling or rejection; a draft model loads beside the `target` decoder."""
    model = config.model_config

    def sampler() -> Sampler:
        return Sampler(model.logprobs_mode, model.use_fp64_gumbel)

    match speculative:
        case None if config.watermark_config is not None:
            settings = config.watermark_config
            watermarker = create_watermarker(settings)
            fp64 = model.use_fp64_gumbel
            return Sampling(sampler(), Watermark(watermarker, settings, fp64, requests))
        case None:
            return Sampling(sampler())
        case Method.NGRAM:
            proposer: Proposer = NgramProposer(config)
        case Method.SUFFIX:
            proposer = SuffixDecodingProposer(config)
        case Draft():
            proposer = Drafter.load(speculative, target, config.model_config)
        case _:
            assert_never(speculative)
    return Speculation(RejectionSampler(sampler()), proposer)


@dataclass(frozen=True, slots=True)
class Replay:
    """What a step replays: the token each `forced` batch row takes, and the rows whose supports
    it reports, `None` when vLLM asks for no sampling masks."""

    forced: Mapping[int, int]
    supported: Set[int] | None

    @classmethod
    def of(cls, requests: Sequence[CachedRequestState], sampled: Set[int], masks: bool) -> Replay:
        """What a step replays whose batch holds `requests`, of which the `sampled` rows draw a
        token; `masks` when vLLM asks for sampling masks."""
        forced = {
            row: trace[len(request.output_token_ids)]
            for row, request in enumerate(requests)
            if row in sampled
            and request.sampling_params is not None
            and (trace := request.sampling_params.trace_decode_token_ids) is not None
            and len(request.output_token_ids) < len(trace)
        }
        return cls(forced, sampled if masks else None)

    def supports(self, distribution: torch.Tensor) -> SamplingMaskLists | None:
        """In vLLM's layout over every row, the tokens a supported row could have drawn, where its
        `distribution` is finite; other rows have none."""
        if self.supported is None:
            return None
        rows = [
            torch.isfinite(scores).nonzero().flatten().numpy().astype(np.int32)
            if row in self.supported
            else np.empty(0, dtype=np.int32)
            for row, scores in enumerate(distribution)
        ]
        offsets = np.zeros(len(rows) + 1, dtype=np.int64)
        _ = np.cumsum([len(tokens) for tokens in rows], out=offsets[1:])
        return SamplingMaskLists(np.concatenate(rows), offsets)


@dataclass(frozen=True, slots=True)
class Watermark:
    """A server's watermark over the runner's `requests`, whose race between two keys takes float64
    noise if `fp64`, as vLLM's does under --use-fp64-gumbel."""

    watermarker: Watermarker
    config: WatermarkConfig
    fp64: bool
    requests: Mapping[str, CachedRequestState]

    def apply(self, logits: torch.Tensor, sampled: torch.Tensor, batch: InputBatch) -> torch.Tensor:
        """The `sampled` tokens of `batch`, with the watermark's drawn from the processed `logits`
        for each request that keeps it and samples at a temperature, unless its context repeats in
        the searched history."""
        rows = torch.tensor(
            [
                row
                for row, req_id in enumerate(batch.req_ids)
                if (params := self.requests[req_id].sampling_params) is not None
                and params.watermarking
                and params.temperature != 0
            ],
            dtype=torch.int64,
        )
        # A row's context is its last generated tokens, -1 before the first.
        known = batch.num_tokens_no_spec_cpu_tensor[rows].long().unsqueeze(-1)
        positions = known + torch.arange(-self.config.context_width, 0)
        prompt = batch.num_prompt_tokens_cpu_tensor[rows].long().unsqueeze(-1)
        tokens = batch.token_ids_cpu_tensor[rows.unsqueeze(-1), positions.clamp(min=0)].long()
        contexts = torch.where(positions >= prompt, tokens, -1)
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
        marked = logits[rows]
        match self.watermarker:
            # vLLM routes between two keys on its device sampler's random stream, which needs
            # Triton; with an alpha of 0 or 1 it draws the one key itself.
            case DualKeyGumbelWatermarker(alpha=alpha) as keys if 0 < alpha < 1:
                streams = {
                    index: batch.generators[row]
                    for index, row in enumerate(rows.tolist())
                    if row in batch.generators
                }
                odds = torch.tensor([1 - alpha, alpha]).repeat(len(rows), 1)
                drawn = torch.where(
                    random_sample(odds, streams, self.fp64) == 1,
                    keys.target_watermarker.sample(marked, contexts).token_ids,
                    keys.draft_watermarker.sample(marked, contexts).token_ids,
                )
            case watermarker:
                drawn = watermarker.sample(marked, contexts).token_ids
        return sampled.index_copy(0, rows, drawn)


@dataclass(frozen=True, slots=True)
class Sampling:
    """vLLM's sampler, which draws each request's next token from its one sampled row, or vLLM's
    watermark token for a request that keeps a server's watermark."""

    sampler: Sampler
    watermark: Watermark | None = None

    def sample(
        self, logits: torch.Tensor, batch: InputBatch, replay: Replay
    ) -> tuple[list[list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """Each request's token from its one row of `logits`, in batch order, as `replay` forces
        or draws it, its logprobs, and the supports `replay` reports."""
        masks = None
        if self.watermark is None and not replay.forced and replay.supported is None:
            result = self.sampler.forward(logits, batch.sampling_metadata)
        else:
            watermark = self.watermark

            class Scoped(Sampler):
                @override
                def sample(
                    scoped,
                    logits: torch.Tensor,
                    sampling_metadata: SamplingMetadata,
                    logprobs_mode_override: LogprobsMode | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    nonlocal masks
                    tokens, distribution = super().sample(logits, sampling_metadata)
                    processed = logits
                    if not sampling_metadata.all_greedy:
                        assert distribution is not None
                        processed = distribution
                        if watermark is not None:
                            tokens = watermark.apply(processed, tokens, batch)
                    for row, token in replay.forced.items():
                        tokens[row] = token
                    masks = replay.supports(processed)
                    if (
                        sampling_metadata.max_num_logprobs is None
                        and not sampling_metadata.logprob_token_ids
                    ):
                        return tokens, None
                    match logprobs_mode_override or scoped.logprobs_mode:
                        case "raw_logits" | "raw_logprobs":
                            return tokens, None
                        case "processed_logits":
                            return tokens, processed
                        case "processed_logprobs":
                            return tokens, Sampler.compute_logprobs(processed)
                        case _:
                            assert_never(scoped.logprobs_mode)

            scoped = Scoped(self.sampler.logprobs_mode, self.sampler.use_fp64_gumbel)
            scoped.topk_topp_sampler = TopKTopPSampler(
                "processed_logits", self.sampler.use_fp64_gumbel
            )
            result = scoped.forward(logits, batch.sampling_metadata)
        logprobs = result.logprobs_tensors
        return (
            result.sampled_token_ids.tolist(),
            logprobs.tolists() if logprobs is not None else None,
            masks,
        )

    @property
    def drafter(self) -> None:
        """None, since sampling loads no draft model."""

    def capacity(self, blocks: int, _target_bytes_per_block: int) -> int:
        """`blocks`, since sampling holds no cache."""
        return blocks

    def allocate(self, _blocks: int, _requests: Mapping[str, CachedRequestState]) -> None:
        """Nothing, since sampling holds no cache."""

    def retire(self, _req_id: str) -> None:
        """Nothing, since sampling holds no request's state."""

    def propose(self, _batch: InputBatch, _sampled: list[list[int]], _count: int) -> None:
        """Nothing, since sampling drafts no tokens."""


@dataclass(slots=True)
class Speculation:
    """Accept a draft prefix with vLLM rejection and propose the next step's drafts."""

    rejection: RejectionSampler
    # A draft model proposes once `allocate` gives it a cache.
    proposer: Proposer
    # The drafts proposed after the last sampled step, until vLLM takes them.
    drafts: DraftTokenIds | None = None

    def accept(
        self,
        tokens: Mapping[str, Sequence[Token]],
        batch: InputBatch,
        device: engine.Device,
    ) -> dict[str, list[int]]:
        """The tokens greedy rejection keeps of each request's argmax `tokens` on `device`, one per
        draft vLLM's `batch` holds for it and one more: each the output of the call that writes it
        and its row there."""
        host = read(tokens, device)
        return {
            req_id: accepted(host[req_id], batch.spec_token_ids[index])
            for index, req_id in enumerate(batch.req_ids)
            if req_id in host
        }

    def sample(
        self, logits: torch.Tensor, rows: Sequence[int], batch: InputBatch
    ) -> tuple[list[list[int]], LogprobsLists | None]:
        """Each request's tokens and their logprobs from its `rows` consecutive rows of
        `logits`, in batch order: one row per draft vLLM's batch holds for it, then one more."""
        # vLLM keeps more draft lists than the batch has requests.
        drafts = batch.spec_token_ids[: len(rows)]
        if any(count != len(tokens) + 1 for count, tokens in zip(rows, drafts, strict=True)):
            raise RuntimeError("a request's sampled rows must number one more than its drafts")
        ends = list(accumulate(rows))
        metadata = SpecDecodeMetadata(
            draft_token_ids=torch.tensor(
                [token for tokens in drafts for token in tokens], dtype=torch.int32
            ),
            num_draft_tokens=[count - 1 for count in rows],
            cu_num_draft_tokens=torch.tensor(
                list(accumulate(count - 1 for count in rows)), dtype=torch.int32
            ),
            cu_num_sampled_tokens=torch.tensor(ends, dtype=torch.int32),
            target_logits_indices=torch.tensor(
                [
                    index
                    for end, count in zip(ends, rows, strict=True)
                    for index in range(end - count, end - 1)
                ],
                dtype=torch.int32,
            ),
            bonus_logits_indices=torch.tensor([end - 1 for end in ends], dtype=torch.int32),
            logits_indices=torch.arange(ends[-1], dtype=torch.int32),
        )
        result = self.rejection.forward(metadata, None, logits, batch.sampling_metadata)
        return RejectionSampler.parse_output(
            result.sampled_token_ids, batch.vocab_size, logprobs_tensors=result.logprobs_tensors
        )

    @property
    def drafter(self) -> Drafter | None:
        """The draft model, whose weights and cache follow the target's."""
        return self.proposer if isinstance(self.proposer, Drafter) else None

    def capacity(self, blocks: int, target_bytes_per_block: int) -> int:
        """The target's `blocks` at `target_bytes_per_block`, or fewer when its draft cache must
        hold as many blocks."""
        drafter = self.drafter
        return blocks if drafter is None else drafter.capacity(blocks, target_bytes_per_block)

    def allocate(self, blocks: int, requests: Mapping[str, CachedRequestState]) -> None:
        """Give a draft model a cache of `blocks` blocks, which `requests`' block tables address."""
        if (drafter := self.drafter) is not None:
            drafter.allocate(blocks, requests)

    def retire(self, req_id: str) -> None:
        """Forget what a draft model's cache holds of `req_id`; suffix decoding ends a request once
        the batch no longer holds it."""
        if (drafter := self.drafter) is not None:
            drafter.retire(req_id)

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> None:
        """Draft up to `count` tokens after each request's `sampled` tokens, in batch order, from
        vLLM's batch rows, which hold the sampled tokens."""
        match self.proposer:
            case NgramProposer():
                drafts = self.proposer.propose(
                    count, sampled, batch.num_tokens_no_spec, batch.token_ids_cpu
                )
            # Suffix decoding keys its cache by request ID: a request missing from the batch ends,
            # and its response stays to draft for later requests.
            case SuffixDecodingProposer():
                drafts = self.proposer.propose(count, batch, sampled)
            case Drafter():
                drafts = self.proposer.propose(batch, sampled, count)
            case _:
                assert_never(self.proposer)
        self.drafts = DraftTokenIds(list(batch.req_ids), drafts)


def accepted(targets: Sequence[int], drafts: Sequence[int]) -> list[int]:
    """The tokens greedy rejection keeps from the greedy `targets` of a request's sampled rows,
    one per draft and one more: each draft's target while it equals the draft, then the first
    that differs or, after the last draft, the last row's."""
    kept = next(
        (
            index
            for index, (target, draft) in enumerate(zip(targets[:-1], drafts, strict=True))
            if target != draft
        ),
        len(drafts),
    )
    return list(targets[: kept + 1])
