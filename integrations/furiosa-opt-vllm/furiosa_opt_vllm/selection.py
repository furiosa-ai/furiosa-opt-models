"""Draw each request's tokens and propose the drafts vLLM schedules next."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, cast

from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.cpu.gumbel import gumbel_sample

from furiosa_opt_vllm.admission import Draft, Method
from furiosa_opt_vllm.device import read
from furiosa_opt_vllm.drafting import Drafter, Drafting
from furiosa_opt_vllm.rejection import build_logprobs, reject
from furiosa_opt_vllm.states import WatermarkSampler

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch
    from arctic_inference.suffix_decoding import SuffixDecodingCache  # type: ignore[import-untyped]
    from vllm.config import VllmConfig
    from vllm.v1.outputs import LogprobsLists, SamplingMaskLists

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.admission import Speculative
    from furiosa_opt_vllm.decoder import Decoder
    from furiosa_opt_vllm.replay import Replay
    from furiosa_opt_vllm.states import CachedRequestState, InputBatch

__all__ = [
    "NgramProposer",
    "Sampling",
    "Speculation",
    "SuffixDecodingProposer",
    "accepted",
    "choose",
]


class NgramProposer:
    """Host n-gram match proposer over each request's token history."""

    def __init__(self, config: VllmConfig) -> None:
        spec = config.speculative_config
        assert spec is not None
        self.min_n: int = spec.prompt_lookup_min or 1
        self.max_n: int = spec.prompt_lookup_max or 3

    def propose(self, count: int, batch: InputBatch, sampled: list[list[int]]) -> list[list[int]]:
        if count <= 0:
            return [[] for _ in sampled]

        def draft(seq: list[int]) -> list[int]:
            total = len(seq)
            return next(
                (
                    seq[pos + n : pos + n + count]
                    for n in range(min(self.max_n, total - 1), self.min_n - 1, -1)
                    for pos in range(total - n - 1, -1, -1)
                    if seq[pos : pos + n] == seq[total - n :]
                ),
                [],
            )

        return [
            draft(
                cast(
                    "list[int]",
                    batch.token_ids_cpu[slot, : int(batch.num_tokens_no_spec[slot])].tolist(),
                )
            )
            if tokens
            else []
            for req_id, tokens in zip(batch.req_ids, sampled, strict=True)
            for slot in (batch.req_id_to_index[req_id],)
        ]


class SuffixDecodingProposer:
    """Suffix-tree draft proposer backed by Arctic Inference's `SuffixDecodingCache`."""

    def __init__(self, config: VllmConfig) -> None:
        try:
            from arctic_inference.suffix_decoding import SuffixDecodingCache
        except ImportError as error:
            raise ImportError(
                "suffix decoding requires arctic-inference (install furiosa-opt-vllm[suffix])"
            ) from error
        spec = config.speculative_config
        assert spec is not None
        self.max_depth: int = spec.suffix_decoding_max_tree_depth
        self.max_spec_factor: float = spec.suffix_decoding_max_spec_factor
        self.min_token_prob: float = spec.suffix_decoding_min_token_prob
        self.cache: SuffixDecodingCache = SuffixDecodingCache(
            max_tree_depth=self.max_depth,
            max_cached_requests=spec.suffix_decoding_max_cached_requests,
        )

    def propose(self, count: int, batch: InputBatch, sampled: list[list[int]]) -> list[list[int]]:
        live = set(batch.req_ids)
        for ended in tuple(self.cache.active_requests):
            if ended not in live:
                self.cache.stop_request(ended)
        if count <= 0:
            return [[] for _ in sampled]
        drafts: list[list[int]] = []
        for req_id, tokens in zip(batch.req_ids, sampled, strict=True):
            slot = batch.req_id_to_index[req_id]
            total = int(batch.num_tokens_no_spec[slot])
            prompt_len = int(batch.num_prompt_tokens[slot])
            if req_id not in self.cache.active_requests:
                self.cache.start_request(req_id, batch.token_ids_cpu[slot, :prompt_len])
                if total > prompt_len:
                    self.cache.add_active_response(
                        req_id, batch.token_ids_cpu[slot, prompt_len:total]
                    )
            elif tokens:
                self.cache.add_active_response(req_id, tokens)
            if not tokens:
                drafts.append([])
                continue
            start = max(0, total - self.max_depth)
            result = self.cache.speculate(
                req_id,
                batch.token_ids_cpu[slot, start:total],
                max_spec_tokens=count,
                max_spec_factor=self.max_spec_factor,
                min_token_prob=self.min_token_prob,
            )
            drafts.append(result.token_ids[:count])
        return drafts


def choose(
    config: VllmConfig,
    speculative: Speculative | None,
    target: Decoder | None,
    _requests: Mapping[str, CachedRequestState],
) -> Sampling | Speculation:
    """Choose sampling or rejection; a draft model loads beside the target cache."""
    match speculative:
        case None:
            return Sampling()
        case Method.NGRAM:
            proposer: NgramProposer | SuffixDecodingProposer | Drafter = NgramProposer(config)
        case Method.SUFFIX:
            proposer = SuffixDecodingProposer(config)
        case Draft():
            proposer = Drafter.load(speculative, target)
        case _:
            assert_never(speculative)
    return Speculation(proposer)


@dataclass(frozen=True, slots=True)
class Sampling:
    """Host sampler drawing each request's next token through vLLM's `CPUSampler`."""

    def sample(
        self, logits: torch.Tensor, batch: InputBatch, replay: Replay
    ) -> tuple[list[list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """Each request's token from its one row of `logits`, in batch order, as `replay` forces
        or draws it, its logprobs, and the supports `replay` reports."""
        ctx = batch.step_context()
        processed = batch.process(logits, ctx)
        if isinstance(batch.sampler, WatermarkSampler):
            tokens, processed = batch.sampler.draw(processed, ctx)
        else:
            states = batch.sampler.sampling_states
            tokens = gumbel_sample(
                processed,
                ctx.expanded_idx,
                states.temperature,
                states.seeds,
                ctx.pos,
                apply_temperature=False,
                is_drafting=False,
                use_fp64=batch.sampler.use_fp64_gumbel,
            )
        for row, token in replay.forced.items():
            tokens[row] = token
        masks = replay.supports(processed)
        logprobs = build_logprobs(batch, logits, processed, tokens, ctx)
        return [[int(t)] for t in cast("list[int]", tokens.tolist())], logprobs, masks

    def capacity(self, blocks: int) -> int:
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
    """Accept a draft prefix with host rejection and propose the next step's drafts."""

    # A draft model proposes once `allocate` gives it a cache.
    proposer: NgramProposer | SuffixDecodingProposer | Drafter | Drafting
    # The drafts proposed after the last sampled step, until vLLM takes them.
    drafts: DraftTokenIds | None = None

    def accept(
        self, tokens: Mapping[str, Sequence[tuple[engine.HbmTensor, int]]], batch: InputBatch
    ) -> dict[str, list[int]]:
        """The tokens greedy rejection keeps of each request's device argmax `tokens`, one per draft
        vLLM's `batch` holds for it and one more: each the output of the call that writes it and
        its row there."""
        host = read(tokens)
        return {
            req_id: accepted(host[req_id], batch.spec_token_ids[batch.req_id_to_index[req_id]])
            for req_id in batch.req_ids
            if req_id in host
        }

    def sample(
        self, logits: torch.Tensor, rows: Sequence[int], batch: InputBatch
    ) -> tuple[list[list[int]], LogprobsLists | None]:
        """Each request's tokens and their logprobs from its `rows` consecutive rows of
        `logits`, in batch order: one row per draft vLLM's batch holds for it, then one more."""
        return reject(logits, rows, batch)

    def capacity(self, blocks: int) -> int:
        """The target's cache `blocks`, or fewer when a draft model's cache must hold as many."""
        match self.proposer:
            case NgramProposer() | SuffixDecodingProposer():
                return blocks
            case (Drafter() as drafter) | Drafting(drafter=drafter):
                return min(blocks, drafter.capacity())
            case _:
                assert_never(self.proposer)

    def allocate(self, blocks: int, requests: Mapping[str, CachedRequestState]) -> None:
        """Give a draft model a cache of `blocks` blocks, which `requests`' block tables address."""
        match self.proposer:
            case NgramProposer() | SuffixDecodingProposer():
                pass
            case (Drafter() as drafter) | Drafting(drafter=drafter):
                self.proposer = Drafting(drafter, blocks, requests)
            case _:
                assert_never(self.proposer)

    def retire(self, req_id: str) -> None:
        """Forget what a draft model's cache holds of `req_id`."""
        match self.proposer:
            # Suffix decoding ends a request once the batch no longer holds it.
            case NgramProposer() | SuffixDecodingProposer() | Drafter():
                pass
            case Drafting():
                self.proposer.retire(req_id)
            case _:
                assert_never(self.proposer)

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> None:
        """Draft up to `count` tokens after each request's `sampled` tokens, in batch order, from
        vLLM's batch rows, which hold the sampled tokens."""
        match self.proposer:
            case NgramProposer() | SuffixDecodingProposer():
                drafts = self.proposer.propose(count, batch, sampled)
            case Drafting():
                drafts = self.proposer.propose(batch, sampled, count)
            case Drafter():
                raise RuntimeError("initialize_kv_cache must precede drafting")
            case _:
                assert_never(self.proposer)
        self.drafts = DraftTokenIds(batch.req_ids, drafts)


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
