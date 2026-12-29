"""Accept a draft prefix as vLLM's rejection does, and propose the drafts vLLM schedules next."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, TypeAlias, assert_never

import torch
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer

from furiosa_opt_vllm.decoder.drafter import Drafter
from furiosa_opt_vllm.decoder.tokens import read

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from vllm.v1.outputs import LogprobsLists
    from vllm.v1.worker.gpu_input_batch import InputBatch

    import furiosa_opt_models as engine
    from furiosa_opt_vllm.decoder.tokens import Token

Proposer: TypeAlias = NgramProposer | SuffixDecodingProposer | Drafter


def accepted(targets: Sequence[int], drafts: Sequence[int]) -> list[int]:
    """The tokens greedy rejection keeps from the greedy `targets` of a request's sampled rows,
    one per draft and one more: each draft's target while it equals the draft, then the first
    that differs or, after the last draft, the last row's."""
    pairs = enumerate(zip(targets[:-1], drafts, strict=True))
    kept = next((index for index, (target, draft) in pairs if target != draft), len(drafts))
    return list(targets[: kept + 1])


@dataclass(slots=True)
class Speculation:
    """vLLM's rejection of the scheduled drafts, beside the `proposer` of the next ones."""

    rejection: RejectionSampler
    proposer: Proposer
    # The drafts proposed after the last sampled step, until vLLM takes them.
    drafts: DraftTokenIds | None = None

    @property
    def drafter(self) -> Drafter | None:
        """The draft model, whose weights and cache follow the target's."""
        return self.proposer if isinstance(self.proposer, Drafter) else None

    def accept(
        self, tokens: Mapping[str, Sequence[Token]], batch: InputBatch, device: engine.Device
    ) -> dict[str, list[int]]:
        """The tokens greedy rejection keeps of each request's argmax `tokens` on `device`, one per
        draft vLLM's `batch` holds for it and one more."""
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
        counts = [len(tokens) for tokens in drafts]
        if list(rows) != [count + 1 for count in counts]:
            raise RuntimeError("a request's sampled rows must number one more than its drafts")
        ends = list(accumulate(rows))
        bonus = [end - 1 for end in ends]
        metadata = SpecDecodeMetadata(
            draft_token_ids=_int32(token for tokens in drafts for token in tokens),
            num_draft_tokens=counts,
            cu_num_draft_tokens=_int32(accumulate(counts)),
            cu_num_sampled_tokens=_int32(ends),
            target_logits_indices=_int32(
                index
                for last, count in zip(bonus, counts, strict=True)
                for index in range(last - count, last)
            ),
            bonus_logits_indices=_int32(bonus),
            logits_indices=torch.arange(ends[-1], dtype=torch.int32),
        )
        result = self.rejection.forward(metadata, None, logits, batch.sampling_metadata)
        return RejectionSampler.parse_output(
            result.sampled_token_ids, batch.vocab_size, logprobs_tensors=result.logprobs_tensors
        )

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


def _int32(values: Iterable[int]) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.int32)
