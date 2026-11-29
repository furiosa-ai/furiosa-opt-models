"""Serve SGLang's speculative schedule with one chain of drafts a request.

- A proposer drafts each decoding request: a `Corpus` from the requests' own n-grams, a `Draft`
  from a draft model.
- The worker verifies each request's last token and ready drafts, and commits the matching drafts
  and the target's next token.
- A disjoint draft device can prepare a completed request's next drafts while later target calls
  verify other requests.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, final, overload

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from typing_extensions import override

from furiosa_opt_engine.batch import Batch
from furiosa_opt_engine.speculative import DraftRequest
from furiosa_opt_sglang.generation import Sampled, integers, sequence
from furiosa_opt_sglang.speculative.standalone import Draft

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs

    from furiosa_opt_sglang import worker
    from furiosa_opt_sglang.speculative.ngram import Corpus


@dataclass(frozen=True, slots=True)
class Speculative:
    """A proposer and the dimensions of the target's verification calls."""

    block: int
    proposer: Corpus | Draft
    # How many tokens a verification holds a request: its last token and the drafts after it.
    width: int


@final
@dataclass(frozen=True, slots=True)
class _Tokens(Sequence[int]):
    """An indexable view of SGLang's prompt and generated tokens, without copying their prefix."""

    prompt: Sequence[int]
    output: Sequence[int]

    def __len__(self) -> int:
        return len(self.prompt) + len(self.output)

    @overload
    def __getitem__(self, index: int, /) -> int: ...

    @overload
    def __getitem__(self, index: slice, /) -> tuple[int, ...]: ...

    def __getitem__(self, index: int | slice, /) -> int | tuple[int, ...]:
        size = len(self)
        if isinstance(index, slice):
            return tuple(self[position] for position in range(*index.indices(size)))
        position = index + size if index < 0 else index
        if not 0 <= position < size:
            raise IndexError("token position out of range")
        if position < len(self.prompt):
            return self.prompt[position]
        return self.output[position - len(self.prompt)]


@dataclass(frozen=True, slots=True)
class _BlockIds(Sequence[int]):
    """A live page-table view; the session snapshots the initial list and later appended pages."""

    slots: torch.Tensor
    block: int

    def __len__(self) -> int:
        return len(self.slots)

    def __getitem__(self, position: int, /) -> int:
        index = position + len(self) if position < 0 else position
        if not 0 <= index < len(self):
            raise IndexError("page-table position out of range")
        return int(self.slots[index]) // self.block

    def __iter__(self) -> Iterator[int]:
        return iter(integers(self.slots // self.block))


@dataclass(frozen=True, slots=True)
class Decoding:
    """A decoding request as a proposer reads it, with a live token view through its call."""

    rid: str
    # The target caches every token but the last; source lists stay stable through propose.
    tokens: Sequence[int]
    # The most drafts the request's context leaves room for.
    drafts: int
    # The request's cache blocks up to its last draft.
    blocks: Sequence[int]

    @property
    def cached(self) -> int:
        return len(self.tokens) - 1

    @classmethod
    def parse(cls, request: Req, cached: int, room: int, blocks: Sequence[int]) -> Decoding:
        """`request`, of which SGLang caches `cached` tokens, with `room` positions from its last
        token on in `blocks`."""
        tokens = _Tokens(request.origin_input_ids, request.output_ids)
        if type(room) is not int or room < 1:
            raise ValueError("decode room must include the request's last known token")
        if cached != len(tokens) - 1:
            raise ValueError(f"SGLang caches {cached} of a decoding request's {len(tokens)} tokens")
        return cls(request.rid, tokens, room - 1, blocks)


@final
class Worker(BaseSpecWorker):
    """SGLang's speculative worker over the runner's speculative target."""

    # SGLang's scheduler reads the worker's draft worker; the proposer drafts instead.
    _draft_worker: None = None

    # SGLang constructs every speculative worker with this signature.
    def __init__(
        self, server_args: ServerArgs, gpu_id: int, nccl_port: int, target_worker: worker.Worker
    ) -> None:
        super().__init__()
        runner = target_worker.runner
        assert runner.speculative is not None, "the runner loads the proposer under speculation"
        assert runner.req_to_token_pool is not None, "SGLang builds its pools before this worker"
        self.speculative: Speculative = runner.speculative
        self.pool: ReqToTokenPool = runner.req_to_token_pool
        self.server_args: ServerArgs = server_args
        self._target_worker: worker.Worker = target_worker
        self.model_runner: ModelRunner = target_worker.model_runner

    @property
    @override
    def target_worker(self) -> worker.Worker:
        return self._target_worker

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish: Callable[[torch.Tensor], None] | None = None,
        grammar_barrier: Callable[[], None] | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> GenerationBatchResult:
        # The synchronous schedule publishes no future tokens and runs no grammar or pipeline.
        _ = on_publish, grammar_barrier, pp_proxy_tensors
        speculative = self.speculative
        width = speculative.width

        def pack(committed: tuple[tuple[int, ...], ...]) -> torch.Tensor:
            # SGLang reads a request's committed tokens at a stride of the verification's width.
            if any(len(tokens) > width for tokens in committed):
                raise ValueError("committed tokens exceed the speculative verification width")
            padded = [list(tokens) + [0] * (width - len(tokens)) for tokens in committed]
            return torch.tensor(padded, dtype=torch.int64).flatten()

        match batch.forward_mode:
            case ForwardMode.EXTEND:
                # EXTEND may rebuild a request's token and page-table prefixes, so invalidate its
                # draft state before SGLang's target worker can rewrite either.
                speculative.proposer.forget({request.rid for request in batch.reqs})
                result = self.target_worker.forward_batch_generation(batch)
                if isinstance(result, Sampled):
                    result.collect()
                assert isinstance(result.next_token_ids, torch.Tensor)
                committed = tuple((int(token),) for token in result.next_token_ids)
                packed = pack(committed)
                # SGLang keeps a prompt step's sequence lengths as they are.
                new_seq_lens = batch.seq_lens
            case ForwardMode.DECODE:
                runner = self.target_worker.runner
                context = self.target_worker.model_config.context_len
                block = speculative.block
                cached = integers(batch.seq_lens)

                def decoding(request: Req, start: int) -> Decoding:
                    room = min(width, context - start)
                    # A block's first slot names the block.
                    slots = self.pool.req_to_token[request.kv.req_pool_idx, : start + room : block]
                    return Decoding.parse(request, start, room, _BlockIds(slots, block))

                decodings = tuple(
                    decoding(request, start)
                    for request, start in zip(batch.reqs, cached, strict=True)
                )
                chains = tuple(
                    (decoding.tokens[-1], *drafts)
                    for decoding, drafts in zip(
                        decodings, speculative.proposer.propose(decodings), strict=True
                    )
                )
                predicted: list[list[int | None]] = [[None] * len(chain) for chain in chains]
                committed_rows: list[tuple[int, ...] | None] = [None] * len(chains)

                def commit(
                    chain: tuple[int, ...], targets: Sequence[int | None]
                ) -> tuple[int, ...]:
                    # A draft is kept while it equals the target's token at the position before it.
                    tokens = tuple(token for token in targets if token is not None)
                    if len(tokens) != len(chain):
                        raise RuntimeError("the engine returned no token for a chain position")
                    kept = next(
                        (
                            i
                            for i, (draft, token) in enumerate(
                                zip(chain[1:], tokens[:-1], strict=True)
                            )
                            if draft != token
                        ),
                        len(chain) - 1,
                    )
                    return tokens[: kept + 1]

                # A verification reads its tokens back to the host; no row keeps a device-selected
                # one.
                runner.selected.clear()
                ready: list[DraftRequest[str]] = []
                planned_calls = sequence.call_starts(
                    tuple(map(len, chains)), speculative.target.rows
                )
                for call_index, (rows, output) in enumerate(
                    sequence.forward(
                        runner, batch, Batch(chains, tuple(cached)), every=True, feed={}
                    )
                ):
                    for (request, offset), token in zip(
                        rows, output.to_host().numpy()[: len(rows)], strict=True
                    ):
                        predicted[request][offset] = int(token)
                    for request in dict.fromkeys(request for request, _ in rows):
                        if committed_rows[request] is not None or any(
                            token is None for token in predicted[request]
                        ):
                            continue
                        accepted = commit(chains[request], predicted[request])
                        committed_rows[request] = accepted
                        proposer = speculative.proposer
                        if isinstance(proposer, Draft) and proposer.disjoint:
                            decoding = decodings[request]
                            next_start = cached[request] + len(accepted)
                            next_room = min(width, context - next_start)
                            next_drafts = max(0, next_room - 1)
                            if next_drafts:
                                ready.append(
                                    DraftRequest(
                                        decoding.rid,
                                        decoding.tokens,
                                        decoding.cached,
                                        (decoding.blocks,),
                                        next_drafts,
                                    ).with_accepted(accepted)
                                )
                    if ready and call_index + 1 < len(planned_calls):
                        proposer = speculative.proposer
                        if isinstance(proposer, Draft):
                            proposer.prefetch(ready)
                        ready.clear()

                if any(tokens is None for tokens in committed_rows):
                    raise RuntimeError("the engine returned no complete request verification")
                committed = tuple(tokens for tokens in committed_rows if tokens is not None)
                if isinstance(speculative.proposer, Draft):
                    speculative.proposer.synchronize()
                new_seq_lens = batch.seq_lens + torch.tensor([len(tokens) for tokens in committed])
                packed = pack(committed)
                result = GenerationBatchResult(
                    logits_output=LogitsProcessorOutput(next_token_logits=None),
                    next_token_ids=packed,
                    can_run_cuda_graph=False,
                )
            case mode:
                raise ValueError(f"speculative decoding schedules no {mode} step")
        result.accept_lens = torch.tensor([len(tokens) for tokens in committed])
        result.new_seq_lens = new_seq_lens
        result.next_draft_input = NgramVerifyInput(
            draft_token_num=width,
            new_seq_lens=new_seq_lens,
            accept_tokens=packed,
            accept_lens=result.accept_lens,
        )
        result.speculative_num_draft_tokens = width
        return result

    @override
    def clear_cache_pool(self) -> None:
        self.speculative.proposer.reset()
