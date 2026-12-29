"""SGLang's synchronous speculative schedule with one chain of drafts a request.

- A proposer drafts each decoding request: a `Corpus` from the requests' own n-grams, a `Drafter`
  from a draft model.
- `Worker` verifies every request's last token and drafts in one engine call, whose rows return the
  target's greedy tokens, and commits the matching drafts and the target's next token.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice, takewhile
from typing import TYPE_CHECKING, final, overload

import numpy as np
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from typing_extensions import override

from furiosa_opt_sglang.decoder.cache import integers
from furiosa_opt_sglang.decoder.step import Inputs, forward

if TYPE_CHECKING:
    from collections.abc import Callable, Set

    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs

    from furiosa_opt_sglang import worker
    from furiosa_opt_sglang.decoder.contracts import Ngram
    from furiosa_opt_sglang.decoder.drafter import Drafter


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
        positions, prompt = range(len(self))[index], len(self.prompt)
        if isinstance(positions, range):
            return tuple(self[position] for position in positions)
        return self.prompt[positions] if positions < prompt else self.output[positions - prompt]


@dataclass(frozen=True, slots=True)
class Decoding:
    """A decoding request as a proposer reads it, with a live token view through its call."""

    rid: str
    # The target caches every token but the last; source lists stay stable through propose.
    tokens: Sequence[int]
    # The most drafts the request's context leaves room for.
    drafts: int
    # The request's cache blocks up to its last draft.
    blocks: tuple[int, ...]


def accepted(chain: Sequence[int], targets: Sequence[int]) -> Sequence[int]:
    """The tokens to commit of `targets`, which the target selects after each position of `chain`:
    those that equal the draft after them, and the one after the last kept draft."""
    kept = takewhile(lambda pair: pair[0] == pair[1], zip(chain[1:], targets, strict=False))
    return targets[: 1 + sum(1 for _ in kept)]


@final
class Worker(BaseSpecWorker):
    """SGLang's speculative worker over the runner's target and proposer."""

    # SGLang's scheduler reads the worker's draft worker; the proposer drafts instead.
    _draft_worker: None = None

    # SGLang constructs every speculative worker with this signature.
    def __init__(
        self, server_args: ServerArgs, gpu_id: int, nccl_port: int, target_worker: worker.Worker
    ) -> None:
        super().__init__()
        proposer = target_worker.runner.proposer
        assert proposer is not None, "the runner loads the proposer under speculation"
        self.proposer: Corpus | Drafter = proposer
        # A verification holds a request's last token and the drafts after it.
        self.width: int = get_spec().speculative_num_draft_tokens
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
        match batch.forward_mode:
            case ForwardMode.EXTEND:
                # A request that prefills again lost the cache its proposer kept.
                self.proposer.forget({request.rid for request in batch.reqs})
                result = self.target_worker.forward_batch_generation(batch)
                result.collect()
                committed = [[token] for token in integers(result.next_token_ids)]
                # SGLang keeps a prompt step's sequence lengths as they are.
                ends = batch.seq_lens
            case ForwardMode.DECODE:
                committed = self.verify(batch)
                result = GenerationBatchResult(
                    logits_output=LogitsProcessorOutput(next_token_logits=None),
                    can_run_cuda_graph=False,
                )
                ends = batch.seq_lens + torch.tensor([len(tokens) for tokens in committed])
            case mode:
                raise ValueError(f"speculative decoding schedules no {mode} step")
        # SGLang reads a request's committed tokens at a stride of the verification's width.
        packed = torch.zeros((len(committed), self.width), dtype=torch.int64)
        for row, tokens in zip(packed, committed, strict=True):
            row[: len(tokens)] = torch.tensor(tokens)
        if batch.forward_mode is ForwardMode.DECODE:
            result.next_token_ids = packed.flatten()
        result.accept_lens = torch.tensor([len(tokens) for tokens in committed])
        result.new_seq_lens = ends
        result.next_draft_input = NgramVerifyInput(
            draft_token_num=self.width,
            new_seq_lens=ends,
            accept_tokens=packed.flatten(),
            accept_lens=result.accept_lens,
        )
        result.speculative_num_draft_tokens = self.width
        return result

    def verify(self, batch: ScheduleBatch) -> list[Sequence[int]]:
        """Draft each request's chain, and return the tokens the target commits of it."""
        runner = self.target_worker.runner
        cached = integers(batch.seq_lens)
        requests = tuple(map(self.decoding, batch.reqs, cached))
        chains = tuple(
            (request.tokens[-1], *drafts)
            for request, drafts in zip(requests, self.proposer.propose(requests), strict=True)
        )
        # A verification reads its tokens back to the host; no row keeps a device-selected one.
        runner.selected.clear()
        device = runner.model.decoder.device
        inputs = Inputs(chains, tuple(cached))
        # Every row returns the target's token, in the order of the chains.
        targets = iter(
            [
                int(token)
                for rows, output in forward(runner, batch, inputs, every=True, feed={})
                for token in output.to_host(device).numpy()[: len(rows)]
            ]
        )
        return [accepted(chain, tuple(islice(targets, len(chain)))) for chain in chains]

    def decoding(self, request: Req, cached: int) -> Decoding:
        """`request`, of which SGLang caches `cached` tokens, with the blocks its drafts reach."""
        runner = self.target_worker.runner
        block = runner.model.decoder.cache.block_size
        tokens = _Tokens(request.origin_input_ids, request.output_ids)
        if cached != len(tokens) - 1:
            raise ValueError(f"SGLang caches {cached} of a decoding request's {len(tokens)} tokens")
        end = min(cached + self.width, self.target_worker.model_config.context_len)
        # A block's first slot names the block.
        slots = runner.req_to_token_pool.req_to_token[request.kv.req_pool_idx, :end:block]
        return Decoding(request.rid, tokens, end - len(tokens), tuple(integers(slots // block)))

    @override
    def clear_cache_pool(self) -> None:
        self.proposer.reset()


@final
class Corpus:
    """An n-gram corpus that drafts the first chain of its draft tree."""

    def __init__(self, options: Ngram, width: int) -> None:
        self.width = width
        self.depth = options.speculative_ngram_max_trie_depth
        self.corpus = NgramCorpus(
            min_bfs_breadth=options.speculative_ngram_min_bfs_breadth,
            max_bfs_breadth=options.speculative_ngram_max_bfs_breadth,
            match_type=options.speculative_ngram_match_type,
            capacity=options.speculative_ngram_capacity,
            max_trie_depth=self.depth,
            draft_token_num=width,
            # The platform refuses an external corpus.
            external_sam_budget=0,
            external_corpus_max_tokens=options.speculative_ngram_external_corpus_max_tokens,
        )
        # The requests whose match state the corpus keeps.
        self.matched: set[str] = set()

    def propose(self, requests: Sequence[Decoding]) -> list[list[int]]:
        """Each request's drafts after its last token."""
        tails = [list(request.tokens[-self.depth :]) for request in requests]
        rids = [request.rid for request in requests]
        self.forget(self.matched - set(rids))
        self.matched.update(rids)
        self.corpus.batch_put(tails)
        self.corpus.synchronize()
        tokens, masks = self.corpus.batch_get(
            rids, tails, [len(request.tokens) for request in requests]
        )
        order = np.arange(self.width)
        # The corpus returns a draft tree; a position's parent is the last earlier one it attends.
        parents = np.where(
            masks.reshape(-1, self.width, self.width) & (order < order[:, None]), order, -1
        ).max(axis=-1)
        # A chain runs while each position's parent is the one before it.
        ends = np.cumprod(parents == order - 1, axis=-1).sum(axis=-1)
        return [
            row[1 : min(end, 1 + request.drafts)].tolist()
            for row, end, request in zip(
                tokens.reshape(-1, self.width), ends, requests, strict=True
            )
        ]

    def forget(self, rids: Set[str]) -> None:
        """Drop the match state of `rids`."""
        self.corpus.erase_match_state(list(rids))
        self.matched -= rids

    def reset(self) -> None:
        self.corpus.reset()
        self.matched.clear()


def pinned(handle: Callable[[ServerArgs], None], arguments: ServerArgs) -> None:
    """SGLang's handling of the speculative options, reading the draft's config at the draft's
    revision where it resolves the algorithm's alias."""
    from sglang.srt.arg_groups import speculative_hook

    # SGLang resolves the alias by a private function that drops the revision.
    name = "_resolve_speculative_algorithm_alias"
    resolve: Callable[..., str | None] = getattr(speculative_hook, name)
    revision = arguments.speculative_draft_model_revision

    def revised(
        algorithm: str | None,
        path: str | None,
        trust_remote_code: bool = False,
        kwargs: dict[str, object] | None = None,
    ) -> str | None:
        return resolve(algorithm, path, trust_remote_code, {**(kwargs or {}), "revision": revision})

    setattr(speculative_hook, name, revised)
    try:
        handle(arguments)
    finally:
        setattr(speculative_hook, name, resolve)
