"""SGLang's synchronous speculative schedule with one chain of drafts a request.

- A proposer drafts each decoding request: a `Corpus` from the requests' own n-grams, a `Draft`
  from a draft model. A draft config with a mask token drafts the later positions in parallel;
  other checkpoints draft each position from the previous draft.
- `Worker` verifies every request's last token and drafts in one engine call, whose rows return the
  target's greedy tokens, and commits the matching drafts and the target's next token.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast, final, overload

import numpy as np
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_exec, get_model, get_serving
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer
from typing_extensions import override

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused, checkpoint
from furiosa_opt_sglang.decoder.admit import CACHE_DTYPES, DRAFT_PLACEMENT_ENV
from furiosa_opt_sglang.decoder.cache import budget, integers
from furiosa_opt_sglang.decoder.draft import (
    DraftRequest,
    DraftSession,
    draft_device,
    validate_draft_decoder,
    validate_draft_vocabulary,
)
from furiosa_opt_sglang.decoder.model import RELEASED, Decoder
from furiosa_opt_sglang.decoder.step import Inputs, Sampled, forward

if TYPE_CHECKING:
    from collections.abc import Callable, Set

    from numpy.typing import NDArray
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs

    from furiosa_opt_sglang import worker
    from furiosa_opt_sglang.decoder.admit import CacheDtype, Ngram, Options, Standalone


@dataclass(frozen=True, slots=True)
class Speculative:
    """A proposer and the dimensions of the target's verification calls."""

    block: int
    proposer: Corpus | Draft
    # How many tokens a verification holds a request: its last token and the drafts after it.
    width: int

    @property
    def draft(self) -> Draft | None:
        """The draft model, whose cache shares the target's memory and block tables."""
        return self.proposer if isinstance(self.proposer, Draft) else None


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
class Decoding:
    """A decoding request as a proposer reads it, with a live token view through its call."""

    rid: str
    # The target caches every token but the last; source lists stay stable through propose.
    tokens: Sequence[int]
    # The most drafts the request's context leaves room for.
    drafts: int
    # The request's cache blocks up to its last draft.
    blocks: tuple[int, ...]

    @classmethod
    def parse(cls, request: Req, cached: int, room: int, blocks: tuple[int, ...]) -> Decoding:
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
            strided = torch.zeros((len(committed), width), dtype=torch.int64)
            for row, tokens in zip(strided, committed, strict=True):
                row[: len(tokens)] = torch.tensor(tokens)
            return strided.flatten()

        match batch.forward_mode:
            case ForwardMode.EXTEND:
                # A prompt step commits the target's one next token a request; a request that
                # prefills again lost the cache its proposer kept.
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
                    return Decoding.parse(request, start, room, tuple(integers(slots // block)))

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
                # A verification reads its tokens back to the host; no row keeps a device-selected
                # one.
                runner.selected.clear()
                device = runner.model.decoder.device
                for rows, output in forward(
                    runner, batch, Inputs(chains, tuple(cached)), every=True, feed={}
                ):
                    for (request, offset), token in zip(
                        rows, output.to_host(device).numpy()[: len(rows)], strict=True
                    ):
                        predicted[request][offset] = int(token)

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

                committed = tuple(
                    commit(chain, targets) for chain, targets in zip(chains, predicted, strict=True)
                )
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

    def propose(self, requests: tuple[Decoding, ...]) -> tuple[tuple[int, ...], ...]:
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

        def drafts(
            row: NDArray[np.int64], parent: NDArray[np.int64], request: Decoding
        ) -> tuple[int, ...]:
            # A chain runs while each position's parent is the one before it.
            end = next((i for i in range(1, self.width) if parent[i] != i - 1), self.width)
            return tuple(int(token) for token in row[1 : min(end, 1 + request.drafts)])

        return tuple(
            drafts(row, parent, request)
            for row, parent, request in zip(
                tokens.reshape(-1, self.width), parents, requests, strict=True
            )
        )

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
    resolve = cast("Callable[..., str | None]", getattr(speculative_hook, name))
    revision = cast("str | None", getattr(arguments, "speculative_draft_model_revision", None))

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


@final
class Draft:
    """A draft model on the selected device, cached beside the target's token pool."""

    def __init__(self, options: Standalone, target: Decoder, context: int) -> None:
        serving, model = get_serving(), get_model()
        path = options.speculative_draft_model_path
        revision = options.speculative_draft_model_revision

        def tokens(name: str, **revisions: str | None) -> Mapping[str, int]:
            return get_tokenizer(
                name,
                tokenizer_mode=serving.tokenizer_mode,
                trust_remote_code=model.trust_remote_code,
                tokenizer_backend=serving.tokenizer_backend,
                **revisions,
            ).get_vocab()

        drafted = tokens(path, tokenizer_revision=revision, revision=revision)
        if tokens(serving.tokenizer_path, tokenizer_revision=model.revision) != drafted:
            raise Refused(
                "speculative_draft_model_path",
                "speculative_draft_model_path requires the target's token-to-id mapping",
            )
        directory = checkpoint.checkout(path, revision)
        config: dict[str, object] = json.loads((Path(directory) / "config.json").read_bytes())
        vocabulary = config.get("vocab_size")

        def refused(reason: object) -> Refused:
            return Refused("speculative_draft_model_path", str(reason))

        if not isinstance(vocabulary, int):
            raise refused("requires a draft config that names its vocab_size")
        try:
            validate_draft_vocabulary(target.vocabulary, vocabulary)
            mask = resolve_mask_token(config, vocabulary)
        except ValueError as error:
            raise refused(error) from None
        location = checkpoint.Location(directory, None)
        try:
            mapped = location.mapped()
        except (NotImplementedError, ValueError) as error:
            raise refused(f"could not map the draft checkpoint: {error}") from error
        cache_dtype = options.speculative_draft_kv_cache_dtype or cast(
            "CacheDtype", model.kv_cache_dtype
        )
        target_spec = target.model.spec
        loads: Options = {
            "chips": target_spec.chips,
            "kv_cache": CACHE_DTYPES[cache_dtype],
            # As the target's load is under deterministic inference.
            "batch_invariant": cast(
                "bool", get_exec().deterministic.enable_deterministic_inference
            ),
        }
        # The stored root is selected from the config alone, so a draft model whose cache cannot
        # follow the target's is refused before a device opens or a weight is read.
        try:
            stored = engine.CausalLM(mapped, **loads)
            validate_draft_decoder(target_spec, stored.spec, context)
        except (NotImplementedError, ValueError) as error:
            raise refused(error) from None
        requested = options.draft_placement
        placement = None if requested is None else requested.engine()
        try:
            device = draft_device(target.device, placement, target_spec.chips)
        except ValueError as error:
            raise Refused(DRAFT_PLACEMENT_ENV, str(error)) from None
        try:
            self._decoder: Decoder = Decoder.load(
                stored, location, device, vocabulary, options=loads
            )
        except (NotImplementedError, ValueError) as error:
            raise refused(error) from None
        self._mask: int | None = mask
        self._session: DraftSession | None = None

    def capacity(self, target: Decoder, target_memory: int, utilization: float) -> int:
        """Target blocks that fit this draft cache under colocated or disjoint placement."""
        draft = self._decoder
        if draft.device.placement == target.device.placement:
            return target.blocks(target_memory, draft)
        return min(target.blocks(target_memory), draft.blocks(budget(draft.device, utilization)))

    def allocate(self, blocks: int) -> None:
        """Allocate a shared draft session with the target token pool's block capacity."""
        self._session = DraftSession(
            self._decoder.model.spec.cache,
            self._decoder.device,
            blocks,
            self._decoder.vocabulary,
            self._mask,
        )

    def propose(self, requests: tuple[Decoding, ...]) -> list[list[int]]:
        """Draft each request from its known tokens, reusing the common draft-cache prefix."""
        draft, session = self._decoder, self._session
        if draft.loaded is None:
            raise RuntimeError(RELEASED)
        if session is None:
            raise RuntimeError("the target's token pool must be sized before drafting")
        session.retain(tuple(request.rid for request in requests))
        return session.propose(
            # A draft loads as a causal language model only.
            cast("engine.CausalLM[engine.device.Dram]", draft.loaded),
            tuple(
                DraftRequest(
                    request.rid,
                    request.tokens,
                    (request.blocks,),
                    request.drafts,
                )
                for request in requests
            ),
        )

    def forget(self, rids: Set[str]) -> None:
        """Drop the cached tokens of `rids`."""
        if self._session is not None:
            for rid in rids:
                self._session.retire(rid)

    def reset(self) -> None:
        """Forget every cached request prefix."""
        if self._session is not None:
            self._session.reset()


def resolve_mask_token(config: Mapping[str, object], vocabulary: int) -> int | None:
    """The mask token a parallel draft model's config names: `dflash_config.mask_token_id` if
    present, a set `mask_token_id`, else the first present of `dspark_noise_token_id`, `pard_token`
    and `ptd_token_id`; none if that names none, and refused unless in `vocabulary`."""
    dflash = config.get("dflash_config")
    if isinstance(dflash, Mapping) and "mask_token_id" in dflash:
        token = cast("Mapping[str, object]", dflash)["mask_token_id"]
    elif config.get("mask_token_id") is not None:
        token = config["mask_token_id"]
    else:
        names = ("dspark_noise_token_id", "pard_token", "ptd_token_id")
        token = next((config[name] for name in names if name in config), None)
    # A JSON boolean is an `int` too, and names no token.
    if token is None or (type(token) is int and 0 <= token < vocabulary):
        return token
    raise ValueError(f"mask token ID {token!r} must lie in the vocabulary of {vocabulary} tokens")
