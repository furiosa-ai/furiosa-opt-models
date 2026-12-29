"""Draft each request's next tokens with a causal language model loaded beside the target.

- `Drafter.load` loads the draft model once the target is loaded, sharing its device for a matching
  placement and opening another for disjoint chips; it refuses partial overlap and a cache that
  cannot follow the target's token IDs, block size or context window.
- `DraftSession` owns the draft caches, which the target's block tables address, and the leading
  tokens of each request it holds there.
- A draft model drafts each position after the first from the draft before it; under parallel
  drafting it reads its mask token there instead, in the calls that append the known tokens, so
  that one step's drafts are the outputs of one forward of the known tokens and the masks.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast, final

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder.cache import block_bytes, budget, fit
from furiosa_opt_vllm.decoder.model import RELEASED, Decoder
from furiosa_opt_vllm.decoder.step import gather, read, upload

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray
    from vllm.config import ModelConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    from furiosa_opt_vllm.decoder.admit import Draft, Root
    from furiosa_opt_vllm.decoder.step import Token


def tokenizer_vocabulary(config: ModelConfig) -> Mapping[str, int]:
    """The token-to-ID mapping of vLLM's resolved tokenizer settings."""
    from vllm import tokenizers

    return tokenizers.get_tokenizer(
        config.tokenizer,
        revision=config.tokenizer_revision,
        tokenizer_mode=config.tokenizer_mode,
        trust_remote_code=config.trust_remote_code,
    ).get_vocab()


def draft_device(
    target: engine.Device, requested: engine.Placement | None, parallelism: int
) -> engine.Device:
    """The device of a draft model on `parallelism` chips: the target's, by default or for its own
    placement, or one opened on disjoint chips; partial overlap is refused."""
    if requested is None:
        return target
    if len(requested.chips) != parallelism:
        raise ValueError(
            f"draft placement must provide {parallelism} chips; got {len(requested.chips)}"
        )
    if requested == target.placement:
        return target
    if set(requested.chips) & set(target.placement.chips):
        raise ValueError(
            f"draft placement {requested!r} overlaps target placement {target.placement!r}"
        )
    return engine.Device(requested)


@dataclass(slots=True)
class Drafter:
    """A draft model, and once `allocate` sizes it, the session of its cache."""

    decoder: Decoder
    target_device: engine.Device
    draft: Draft
    # None before the target's cache is sized, and while sleep mode released the draft's.
    session: DraftSession | None = None
    blocks: int = 0
    # The runner's live requests, so that each proposal reads current block tables.
    requests: Mapping[str, CachedRequestState] = field(default_factory=dict)

    @classmethod
    def load(
        cls, draft: Draft, target: Decoder | None, target_config: ModelConfig | None
    ) -> Drafter:
        """Load `draft` beside token-input `target` after matching tokenizer IDs and cache shape."""

        def refused(reason: object) -> Refused:
            return Refused("speculative_config.model", str(reason))

        if target is None or target.loaded is None:
            raise refused(
                "speculative_config.model requires a target whose attention cache takes token IDs"
            )
        if target_config is None:
            raise refused("requires the target tokenizer configuration")
        # The vocabulary decides before the draft model loads, so a refusal reads no weight.
        vocabulary = draft.model.get_vocab_size()
        if vocabulary != target.vocabulary:
            raise refused(
                f"draft vocabulary size {vocabulary} does not match target vocabulary size "
                f"{target.vocabulary}"
            )
        if tokenizer_vocabulary(target_config) != tokenizer_vocabulary(draft.model):
            raise refused(
                "speculative_config.model requires matching target and draft token-to-ID mappings"
            )
        location = checkpoint.located(draft.model, draft.download_dir)
        mapped, options = location.mapped(), draft.options
        # The config alone selects the stored model, so a draft model whose cache cannot follow the
        # target's is refused before a device opens or a weight is read.
        try:
            model = engine.CausalLM(mapped, **options)
            validate_draft_decoder(target.model, model, draft.max_model_len)
        except (NotImplementedError, ValueError) as error:
            raise refused(error) from None
        try:
            requested = None if draft.placement is None else draft.placement.engine()
            device = draft_device(target.device, requested, options["chips"])
        except ValueError as error:
            raise Refused("additional_config.furiosa.draft_placement", str(error)) from None
        released = Decoder(model, None, None, options, location, device, vocabulary)
        decoder = released.placed(model, staged=target_config.enable_sleep_mode)
        return cls(decoder, target.device, draft)

    def capacity(self, blocks: int, target_bytes_per_block: int) -> int:
        """Target blocks that fit beside draft KV under each placement's cache budget.

        `blocks` is target capacity at `target_bytes_per_block`. Colocation splits that resolved
        budget; disjoint placement applies the framework's utilization headroom to the draft cache.
        """
        caches = self.decoder.model.spec.cache
        device = self.decoder.device
        if device.placement == self.target_device.placement:
            shared = blocks * target_bytes_per_block
            blocks = shared // (target_bytes_per_block + block_bytes(caches))
            return min(blocks, *(cache.capacity for cache in caches))
        memory = budget(device, self.draft.memory_utilization)
        return min(blocks, fit(caches, memory))

    def allocate(self, blocks: int, requests: Mapping[str, CachedRequestState]) -> None:
        """Give the draft model an empty cache of `blocks` blocks, which the block tables of
        `requests` address."""
        self.blocks, self.requests = blocks, requests
        decoder = self.decoder
        self.session = DraftSession(
            decoder.model.spec.cache, decoder.device, blocks, decoder.vocabulary, self.draft.mask
        )

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> list[list[int]]:
        """Up to `count` greedy drafts after each request's known tokens in `batch`, in batch order;
        none for a request that sampled no token this step."""
        # vLLM's batch keeps its counts in an untyped array.
        known = cast("NDArray[np.int32]", batch.num_tokens_no_spec)
        requests = {
            index: DraftRequest(
                req_id,
                batch.token_ids_cpu[index, : int(known[index])],
                tuple(map(tuple, self.requests[req_id].block_ids)),
                count,
            )
            for index, (req_id, tokens) in enumerate(zip(batch.req_ids, sampled, strict=True))
            if tokens and count
        }
        if self.decoder.loaded is None:
            raise RuntimeError(RELEASED)
        if self.session is None:
            raise RuntimeError("the draft cache must be allocated and awake before drafting")
        # `load` opens no other root.
        assert isinstance(self.decoder.loaded, engine.CausalLM)
        proposals = self.session.propose(self.decoder.loaded, list(requests.values()))
        drafted = dict(zip(requests, proposals, strict=True))
        return [drafted.get(index, []) for index in range(len(sampled))]

    def retire(self, req_id: str) -> None:
        """Forget what the cache holds of `req_id`, whose blocks vLLM freed or replaced."""
        if self.session is not None:
            self.session.retire(req_id)


@dataclass(frozen=True, slots=True, eq=False)
class DraftRequest:
    """A request's known tokens, at least one, its block table of each cache, and how many
    drafts it asks for."""

    sequence: str
    tokens: NDArray[np.int32]
    blocks: tuple[tuple[int, ...], ...]
    drafts: int


@dataclass(frozen=True, slots=True, eq=False)
class _Plan:
    """A request's `count` drafts, once its tokens from `start` on are in the caches."""

    request: DraftRequest
    start: int
    count: int

    @property
    def end(self) -> int:
        return len(self.request.tokens)


@dataclass(frozen=True, slots=True)
class _Run:
    """Consecutive positions `start:start + length` of the plan at `index` in one call."""

    index: int
    start: int
    length: int


@final
class DraftSession:
    """The draft caches, and the known-token prefix each request has written into them.

    A request retires before its tokens or blocks are replaced.
    """

    def __init__(
        self,
        specs: Sequence[engine.decoder.cache.Spec],
        device: engine.Device,
        blocks: int,
        vocabulary: int,
        mask: int | None = None,
    ) -> None:
        """A session of `blocks` blocks of a cache of each of `specs`, for draft models on `device`
        whose token IDs index `vocabulary`."""
        self._sizes = _block_sizes(specs, "draft")
        self._specs = list(specs)
        self._device = device
        self._vocabulary = vocabulary
        self._mask = mask
        self._caches = [engine.decoder.Cache(spec, device, blocks) for spec in specs]
        self._held: dict[str, int] = {}

    def retire(self, sequence: str) -> None:
        """Forget a prefix before its request ID, tokens or blocks are reused."""
        _ = self._held.pop(sequence, None)

    def reset(self) -> None:
        """Forget every prefix, whose cache contents no longer count."""
        self._held.clear()

    def propose(
        self, model: engine.CausalLM[engine.device.Dram], requests: Sequence[DraftRequest]
    ) -> list[list[int]]:
        """Each request's drafts by `model` in input order, bounded by its blocks and the model's
        window."""
        if model.spec.cache != self._specs:
            raise ValueError("the draft model's caches differ from the session's")
        plans = self._plan(requests, model.spec.window)
        # A failed call may leave partial writes, so a retry rebuilds the prefix.
        for plan in plans.values():
            self.retire(plan.request.sequence)
        drafted = self._append(plans, model)
        if self._mask is None:
            self._extend(plans, drafted, model)
        proposed = read(drafted, self._device)
        for plan in plans.values():
            # Mask rows fill the drafted positions, so only the known tokens outlive the step.
            held = plan.end + plan.count - 1 if self._mask is None else plan.end
            self._held[plan.request.sequence] = held
        return [proposed.get(index, []) for index in range(len(requests))]

    def _plan(self, requests: Sequence[DraftRequest], window: int) -> dict[int, _Plan]:
        plans: dict[int, _Plan] = {}
        for index, request in enumerate(requests):
            capacity = min(
                window,
                *(
                    len(table) * size
                    for table, size in zip(request.blocks, self._sizes, strict=True)
                ),
            )
            # The last known row yields the first draft without another cache slot. That row always
            # runs again, because rejection may have replaced the draft it held.
            count = min(request.drafts, capacity - len(request.tokens) + 1)
            if count > 0:
                start = min(self._held.get(request.sequence, 0), len(request.tokens) - 1)
                plans[index] = _Plan(request, start, count)
        return plans

    def _calls(
        self, plans: Mapping[int, _Plan], runs: Sequence[_Run], limits: engine.decoder.Spec
    ) -> Iterator[tuple[_Run, ...]]:
        """`runs` split into the calls that `limits` allows, in order: within its rows and prompt
        slots, and each cache slot written once a call, as requests sharing a prefix block would
        not."""
        pending = deque(runs)
        while pending:
            rows, prompts = limits.rows, limits.prompt_slots
            written: set[tuple[int, int]] = set()
            call: list[_Run] = []
            later: list[_Run] = []
            while pending and rows:
                run = pending.popleft()
                length = min(run.length, rows)
                if length > 1 and prompts == 0:
                    length = 1
                tables = plans[run.index].request.blocks
                slots = {
                    (cache, table[position // size] * size + position % size)
                    for cache, (table, size) in enumerate(zip(tables, self._sizes, strict=True))
                    for position in range(run.start, run.start + length)
                }
                if not written.isdisjoint(slots):
                    later.append(run)
                    continue
                written |= slots
                rows -= length
                if length > 1 and prompts is not None:
                    prompts -= 1
                call.append(_Run(run.index, run.start, length))
                if length < run.length:
                    later.append(_Run(run.index, run.start + length, run.length - length))
            pending.extendleft(reversed(later))
            yield tuple(call)

    def _append(
        self, plans: Mapping[int, _Plan], model: engine.CausalLM[engine.device.Dram]
    ) -> dict[int, list[Token]]:
        """Write each plan's known tokens, and its masks after them, and return the drafts that
        those rows select."""
        drafted: dict[int, list[Token]] = {index: [] for index in plans}
        runs = [
            _Run(
                index,
                plan.start,
                plan.end - plan.start + (0 if self._mask is None else plan.count - 1),
            )
            for index, plan in plans.items()
        ]
        for call in self._calls(plans, runs, model.spec):
            ids: list[int] = []
            sequences: list[engine.decoder.Sequence] = []
            kept: list[int] = []
            for run in call:
                plan, stop = plans[run.index], run.start + run.length
                known = plan.request.tokens[run.start : stop].tolist()
                ids += known
                if self._mask is not None:
                    ids += [self._mask] * (run.length - len(known))
                # The last known row selects the first draft, and each mask row one more.
                rows = max(0, stop - max(run.start, plan.end - 1))
                sequences.append(_sequence(plan, run, range(run.length - rows, run.length)))
                kept += [run.index] * rows
            tokens = upload(ids, self._vocabulary, self._device)
            batch = engine.decoder.Batch(engine.decoder.Input.ids(tokens), sequences)
            output = model.forward(self._device, self._caches, batch)
            for row, index in enumerate(kept):
                drafted[index].append((output, row))
        return drafted

    def _extend(
        self,
        plans: Mapping[int, _Plan],
        drafted: Mapping[int, list[Token]],
        model: engine.CausalLM[engine.device.Dram],
    ) -> None:
        """Append each plan's further drafts to `drafted`, one a step, each from the one before."""
        for step in range(1, max((plan.count for plan in plans.values()), default=0)):
            runs = [
                _Run(index, plan.end + step - 1, 1)
                for index, plan in plans.items()
                if plan.count > step
            ]
            for call in self._calls(plans, runs, model.spec):
                tokens = gather([drafted[run.index][-1] for run in call], self._device)
                sequences = [
                    _sequence(plans[run.index], run, engine.decoder.Keep.LAST) for run in call
                ]
                batch = engine.decoder.Batch(engine.decoder.Input.ids(tokens), sequences)
                output = model.forward(self._device, self._caches, batch)
                for row, run in enumerate(call):
                    drafted[run.index].append((output, row))


def _sequence(plan: _Plan, run: _Run, keep: engine.decoder.Keep | range) -> engine.decoder.Sequence:
    tables = [engine.decoder.cache.Table.paged(table) for table in plan.request.blocks]
    return engine.decoder.Sequence(run.length, run.start, tables, keep=keep)


def _block_sizes(specs: Sequence[engine.decoder.cache.Spec], role: str) -> list[int]:
    """The block size of each paged cache, refusing any other kind of cache."""
    sizes = [spec.block_size for spec in specs if isinstance(spec, engine.decoder.cache.Spec.Paged)]
    if not sizes or len(sizes) != len(specs):
        raise ValueError(f"{role} decoder requires paged attention caches")
    return sizes


def validate_draft_decoder(
    target: Root[engine.host.Storage], draft: engine.CausalLM[engine.host.Storage], context: int
) -> None:
    """Require paged caches of the same block sizes, whose block tables both can read, and a draft
    window of `context` positions."""
    wanted = _block_sizes(target.spec.cache, "target")
    blocks = _block_sizes(draft.spec.cache, "draft")
    if blocks != wanted:
        raise ValueError(
            f"target and draft cache block sizes differ (target {wanted}, draft {blocks})"
        )
    window = draft.spec.window
    if window < context:
        raise ValueError(
            f"draft context window {window} is shorter than required context {context}"
        )
