"""Draw each request's tokens and propose the drafts vLLM schedules next."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never

import torch
from vllm.v1.outputs import DraftTokenIds

from furiosa_opt_vllm.admission import Draft, Method
from furiosa_opt_vllm.device import read
from furiosa_opt_vllm.drafting import Drafter, Drafting
from furiosa_opt_vllm.rejection import RejectionSampler
from furiosa_opt_vllm.sampling import HostSampler, compute_logprobs, gather_logprobs
from furiosa_opt_vllm.watermark import Watermark, random_sample

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray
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
    "compute_logprobs",
    "gather_logprobs",
]


class NgramProposer:
    """Host n-gram match proposer over each request's token history."""

    def __init__(self, config: VllmConfig) -> None:
        spec = config.speculative_config
        assert spec is not None
        self.min_n: int = spec.prompt_lookup_min or 1
        self.max_n: int = spec.prompt_lookup_max or 3

    def propose(
        self,
        count: int,
        sampled: list[list[int]],
        num_tokens_no_spec: NDArray[np.int32],
        token_ids_cpu: NDArray[np.int32],
    ) -> list[list[int]]:
        if count <= 0:
            return [[] for _ in sampled]
        drafts: list[list[int]] = []
        for row, tokens in enumerate(sampled):
            if not tokens:
                drafts.append([])
                continue
            total = int(num_tokens_no_spec[row])
            seq = token_ids_cpu[row, :total].tolist()
            found: list[int] = []
            for n in range(min(self.max_n, total - 1), self.min_n - 1, -1):
                needle = seq[total - n : total]
                for pos in range(total - n - 1, -1, -1):
                    if seq[pos : pos + n] == needle:
                        found = seq[pos + n : min(total, pos + n + count)]
                        break
                if found:
                    break
            drafts.append(found)
        return drafts


class SuffixDecodingProposer:
    """Host suffix-matching proposer across each live request and finished responses."""

    def __init__(self, config: VllmConfig) -> None:
        spec = config.speculative_config
        assert spec is not None
        self.max_depth: int = getattr(spec, "suffix_decoding_max_tree_depth", None) or 64
        self._active: dict[str, list[int]] = {}
        self._corpus: list[list[int]] = []

    def propose(self, count: int, batch: InputBatch, sampled: list[list[int]]) -> list[list[int]]:
        live = set(batch.req_ids)
        for ended in list(self._active):
            if ended not in live:
                self._corpus.append(self._active.pop(ended))
        if count <= 0:
            return [[] for _ in sampled]
        drafts: list[list[int]] = []
        for row, (req_id, tokens) in enumerate(zip(batch.req_ids, sampled, strict=True)):
            total = int(batch.num_tokens_no_spec[row])
            seq = batch.token_ids_cpu[row, :total].tolist()
            self._active[req_id] = seq
            if not tokens or total < 2:
                drafts.append([])
                continue
            best_len = 0
            best_draft: list[int] = []
            max_k = min(self.max_depth, total - 1)
            for source in (seq, *reversed(self._corpus[-64:])):
                limit = len(source) - (1 if source is seq else 0)
                for end in range(limit - 1, 0, -1):
                    k = 0
                    while (
                        k < max_k and end - 1 - k >= 0 and source[end - 1 - k] == seq[total - 1 - k]
                    ):
                        k += 1
                    if k > best_len and end < len(source):
                        best_len = k
                        best_draft = source[end : min(len(source), end + count)]
                        if best_len == max_k:
                            break
            drafts.append(best_draft)
        return drafts


def choose(
    config: VllmConfig,
    speculative: Speculative | None,
    target: Decoder | None,
    requests: Mapping[str, CachedRequestState],
) -> Sampling | Speculation:
    """Choose sampling or rejection; a draft model loads beside the target cache."""
    model = config.model_config
    sampler = HostSampler(model.logprobs_mode, model.use_fp64_gumbel)

    match speculative:
        case None if config.watermark_config is not None:
            watermark = Watermark.parse(config.watermark_config, model.use_fp64_gumbel)
            return Sampling(sampler, requests, watermark)
        case None:
            return Sampling(sampler, requests)
        case Method.NGRAM:
            proposer: NgramProposer | SuffixDecodingProposer | Drafter = NgramProposer(config)
        case Method.SUFFIX:
            proposer = SuffixDecodingProposer(config)
        case Draft():
            proposer = Drafter.load(speculative, target)
        case _:
            assert_never(speculative)
    return Speculation(RejectionSampler(sampler), proposer, requests)


@dataclass(frozen=True, slots=True)
class Sampling:
    """Host sampler drawing each request's next token, with optional watermarking and replay."""

    sampler: HostSampler
    requests: Mapping[str, CachedRequestState] = field(default_factory=dict)
    watermark: Watermark | None = None

    def sample(
        self, logits: torch.Tensor, batch: InputBatch, replay: Replay
    ) -> tuple[list[list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """Each request's token from its one row of `logits`, in batch order, as `replay` forces
        or draws it, its logprobs, and the supports `replay` reports."""
        num_rows = logits.shape[0]
        row_map = [(i, 0) for i in range(num_rows)]
        processed, greedy_flags = self.sampler.process_logits(logits, batch, self.requests, row_map)
        tokens = processed.argmax(dim=-1)
        stoch_rows = [i for i, is_greedy in enumerate(greedy_flags) if not is_greedy]
        if stoch_rows:
            probs = processed[stoch_rows].softmax(dim=-1, dtype=torch.float32)
            stoch_gens = {
                pos: batch.generators[row]
                for pos, row in enumerate(stoch_rows)
                if row in batch.generators
            }
            tokens[stoch_rows] = random_sample(probs, stoch_gens, self.sampler.use_fp64_gumbel)
            if self.watermark is not None:
                marked = self.watermark.mark(batch, self.requests)
                if len(marked.rows):
                    tokens = self.watermark.apply(processed, tokens, marked)
        for row, token in replay.forced.items():
            tokens[row] = token
        masks = replay.supports(processed)
        logprobs = self.sampler.build_logprobs(
            logits, processed, tokens, batch, self.requests, range(num_rows)
        )
        return [[int(t)] for t in tokens.tolist()], logprobs, masks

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

    rejection: RejectionSampler
    # A draft model proposes once `allocate` gives it a cache.
    proposer: NgramProposer | SuffixDecodingProposer | Drafter | Drafting
    requests: Mapping[str, CachedRequestState] = field(default_factory=dict)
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
            req_id: accepted(host[req_id], batch.spec_token_ids[index])
            for index, req_id in enumerate(batch.req_ids)
            if req_id in host
        }

    def sample(
        self, logits: torch.Tensor, rows: Sequence[int], batch: InputBatch
    ) -> tuple[list[list[int]], LogprobsLists | None]:
        """Each request's tokens and their logprobs from its `rows` consecutive rows of
        `logits`, in batch order: one row per draft vLLM's batch holds for it, then one more."""
        return self.rejection.sample(logits, rows, batch, self.requests)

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
        self.requests = requests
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
            case NgramProposer():
                drafts = self.proposer.propose(
                    count, sampled, batch.num_tokens_no_spec, batch.token_ids_cpu
                )
            # Suffix decoding keys its cache by request ID: a request missing from the batch ends,
            # and its response stays to draft for later requests.
            case SuffixDecodingProposer():
                drafts = self.proposer.propose(count, batch, sampled)
            case Drafting():
                drafts = self.proposer.propose(batch, sampled, count)
            case Drafter():
                raise RuntimeError("initialize_kv_cache must precede drafting")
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
