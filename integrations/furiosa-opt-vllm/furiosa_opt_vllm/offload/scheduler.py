"""vLLM's offloading connector scheduler over the plugin's tiers.

- A prefix scan asks the tiering manager for all its keys at once, so the promotions it starts
  share one host-tier allocation.
- A request's new block hashes are keyed from where its keys stop, instead of from its first hash.
- Store jobs are built over the requests with a chunk to store; vLLM's loop over the others ends
  with no effect.
- A step's new mirrors (`spread.Mirrored.leased`) join the blocks it allocates, so vLLM flushes a
  store still pending on one before the step writes it, as for a block a request's table reuses.
- With `partial_store`, a prompt's last computed step also stores what a resume at its `Partial`
  boundary reads past the last aligned block, unless the prefill server computed the prompt, and a
  request that names its decode server computes its prompt up to that boundary; with
  `partial_load`, a request whose cached prefix reaches that aligned block loads it and computes
  from the boundary on, and a request that names its prefill server waits for the record until a
  publish of it or of the prompt's last chunk, at most `WAIT`.
- With `partial_resume` as well, a request whose cached prefix ends at the aligned block before
  the boundary of a record a server stored for a prompt it extends loads that record and computes
  from the boundary on.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, Final, cast, final

from typing_extensions import override
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    GroupOffloadConfig,
    OffloadingConnectorScheduler,
    RequestOffloadState,
    TransferJobStatus,
    _create_req_context,  # pyright: ignore[reportPrivateUsage]
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LookupResult,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.request import RequestStatus

from furiosa_opt_vllm import window
from furiosa_opt_vllm.additional import Section
from furiosa_opt_vllm.offload.disk import Disk, End
from furiosa_opt_vllm.offload.primary import Primary
from furiosa_opt_vllm.offload.spec import BINDINGS
from furiosa_opt_vllm.offload.tiering import Tiering
from furiosa_opt_vllm.offload.trace import Trace
from furiosa_opt_vllm.offload.watch import Published
from furiosa_opt_vllm.spread import DECODER, Mirrored, handed

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.kv_offload.base import OffloadingSpec
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

# The group field of a partial record's offload keys: this flag, the cache group and the block's
# place among the group's record blocks; an aligned group's blocks also carry the committed version
# of their open C128 group's state as this bit.
PARTIAL: Final = 1 << 16
VERSION: Final = 1 << 15

# Partial records a traced or resuming prefill server remembers by their anchor hash.
ANCHORS: Final = 1 << 16

# Seconds a request that names its prefill server waits for that server's record to reach a tier,
# and once the prompt's last chunk reached the shared tier without it.
WAIT: Final = 5.0
SETTLE: Final = 0.1


def last(prompt: int, hashed: int) -> int:
    """The last multiple of the block hash below a prompt's last token, where a decode server
    resumes a prompt of `prompt` tokens."""
    return (prompt - 1) // hashed * hashed


def keyed(block: bytes, group: int) -> OffloadKey:
    """The offload key of cache group `group`'s chunk that ends at the block hash `block`."""
    return cast("OffloadKey", block + make_offload_key(b"", group))


def cut(request: Request, length: int, hashed: int) -> None:
    """Shortens a request vLLM's scheduler has not scheduled yet to its first `length` prompt
    tokens, a multiple of the block hash."""
    assert request.num_computed_tokens == 0 and request.num_output_tokens == 0
    assert request.prompt_token_ids is not None and request.prompt_is_token_ids is None
    assert length % hashed == 0 and len(request.block_hashes) >= length // hashed
    request.prompt_token_ids = request.prompt_token_ids[:length]
    request.num_prompt_tokens = length
    del request._all_token_ids[length:]  # pyright: ignore[reportPrivateUsage]
    del request.block_hashes[length // hashed :]


@final
class State(RequestOffloadState):
    """vLLM's offloading state of a request, which keys its new block hashes only."""

    __slots__ = ("awaited", "capped", "due", "handoff_deadline", "settled")

    @override
    def update_offload_keys(self) -> None:
        hashes = self.req.block_hashes
        # Keys follow the block hashes alone: none is due before a group's next chunk of hashes.
        if len(hashes) < getattr(self, "due", 0):
            return
        # A running request stores no chunk past its offloadable cap; its next lookup keys the rest.
        running = self.req.status is RequestStatus.RUNNING
        if running and getattr(self, "capped", False):
            return
        limit = len(hashes)
        if running:
            caps = [self.req.num_prompt_tokens] if self.config.offload_prompt_only else []
            if self.max_offload_tokens is not None:
                caps.append(self.max_offload_tokens)
            if caps:
                limit = min(limit, min(caps) // self.config.tokens_per_hash)
        positions = self.req_context._offload_key_positions  # pyright: ignore[reportPrivateUsage]
        configs = self.config.kv_group_configs
        for config, state in zip(configs, self.group_states, strict=True):
            keys, step = state.offload_keys, config.hashes_per_chunk
            tokens = config.tokens_per_chunk
            first = step * len(keys) + step - 1
            if first >= limit:
                continue
            group = make_offload_key(b"", config.group_idx)
            new = cast("list[OffloadKey]", [block + group for block in hashes[first:limit:step]])
            end = (len(keys) + 1) * tokens
            keys.extend(new)
            positions.update(zip(new, range(end, end + len(new) * tokens, tokens), strict=True))
        self.due = min(
            config.hashes_per_chunk * (len(state.offload_keys) + 1)
            for config, state in zip(configs, self.group_states, strict=True)
        )
        self.capped = limit < len(hashes) and self.due > limit


@dataclass(frozen=True, slots=True)
class Offers:
    """The part of a step's output vLLM's store-job builder reads, for the requests it keeps."""

    num_scheduled_tokens: dict[str, int]
    finished_req_ids: list[str]


@final
@dataclass(frozen=True, slots=True)
class Partial:
    """Where a prompt resumes past its last aligned block, and the blocks of each cache group a
    resume there reads beyond what the aligned prefix holds: `boundary`, a multiple of the block
    hash, the hash it keys under, and each group's block indices, every group's window from its
    first kept block, the full history's and an aligned group's from the last aligned block;
    `versioned`, the aligned groups, whose open C128 group state the decoder commits in one of two
    versions."""

    boundary: int
    anchor: int
    blocks: tuple[range, ...]
    versioned: tuple[int, ...]

    @classmethod
    def of(
        cls,
        prompt: int,
        specs: Sequence[KVCacheSpec],
        hashed: int,
        aligned: int,
        *,
        end: bool = False,
    ) -> Partial | None:
        """The partial record a decode server resumes a prompt of `prompt` tokens from, at the
        last multiple of the block hash below its last token, or with `end` the one a prefill
        server stores at the end of its prompt; `None` when the boundary is aligned, where the
        aligned prefix alone resumes, or with `end` no multiple of the block hash."""
        boundary = prompt if end else last(prompt, hashed)
        if boundary % hashed or boundary % aligned == 0:
            return None
        start = boundary // aligned * aligned
        blocks: list[range] = []
        for group in specs:
            size = group.block_size
            params = group.manager_config.params
            if issubclass(group.manager_cls, window.AlignedManager) and isinstance(
                params, SlidingWindowManager.Params
            ):
                first = boundary // params.sliding_window * params.sliding_window // size
            elif isinstance(params, SlidingWindowManager.Params):
                first = max(0, boundary - params.sliding_window + 1) // size
            else:
                first = start // size
            blocks.append(range(first, cdiv(boundary, size)))
        versioned = tuple(
            at
            for at, group in enumerate(specs)
            if issubclass(group.manager_cls, window.AlignedManager)
        )
        return cls(boundary, boundary // hashed - 1, tuple(blocks), versioned)

    def places(
        self, hashes: Sequence[bytes], offloaded: Sequence[int], host: int, version: int = 0
    ) -> list[list[tuple[OffloadKey, int, int]]]:
        """Each offloaded group's record blocks as a load or store names them: the key, the cache
        group and the block index of each, an aligned group's keyed with `version`. The groups vLLM
        does not offload ride with the offloaded group at `host`, whose blocks a copy moves as a
        page of every lane."""
        anchor = hashes[self.anchor]

        def keyed(group: int) -> list[tuple[OffloadKey, int, int]]:
            flag = PARTIAL | (VERSION if version and group in self.versioned else 0)
            return [
                (make_offload_key(anchor, flag | group << 8 | place), group, block)
                for place, block in enumerate(self.blocks[group])
            ]

        riders = [group for group in range(len(self.blocks)) if group not in offloaded]
        return [
            keyed(group)
            + ([item for rider in riders for item in keyed(rider)] if at == host else [])
            for at, group in enumerate(offloaded)
        ]


@final
class Written(GPULoadStoreSpec):
    """A store's device blocks, which launches before its step wrote: the worker starts it with
    the step's loads, not a step later as vLLM's stores."""


@final
class Reset(OffloadingConnectorMetadata):
    """Connector metadata after a cache reset, whose flushed transfers must complete before host
    slots are reused."""


@final
class _FilteredOnComputeHandler:
    """Wrap OnComputeStoreHandler to skip settled requests and steps with no storable chunk."""

    trigger = StoreTrigger.ON_COMPUTE

    def __init__(self, inner: Any, scheduler: Scheduler) -> None:
        self._inner = inner
        self._scheduler = scheduler

    @property
    def _next_stored_chunk_idxs(self) -> dict[str, list[int]]:
        return self._inner._next_stored_chunk_idxs

    def on_load_scheduled(self, req_status: RequestOffloadState, num_cached_tokens: int) -> None:
        self._inner.on_load_scheduled(req_status, num_cached_tokens)

    def on_request_removed(self, req_id: str) -> None:
        self._scheduler._settled.discard(req_id)
        self._inner.on_request_removed(req_id)

    def on_request_restarted(self, req_id: str) -> None:
        self._scheduler._settled.discard(req_id)
        self._inner.on_request_restarted(req_id)

    def reset(self) -> None:
        self._scheduler._settled.clear()
        self._inner.reset()

    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        return self._inner.first_live_chunk_idx(req_status, config_group_idx)

    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: dict[str, RequestOffloadState],
        sink: Any,
    ) -> None:
        offered = self._scheduler._filter_store_offers(
            scheduler_output, self._inner._next_stored_chunk_idxs
        )
        if offered is not None:
            self._inner.build_store_jobs(offered, req_states, sink)


@final
class _PartialStoreHandler:
    trigger = StoreTrigger.ON_COMPUTE

    def __init__(self, scheduler: Scheduler) -> None:
        self._scheduler = scheduler

    def on_load_scheduled(self, _req_status: RequestOffloadState, _num_cached_tokens: int) -> None:
        return

    def on_request_removed(self, req_id: str) -> None:
        self._scheduler.completed.discard(req_id)

    def on_request_restarted(self, req_id: str) -> None:
        self._scheduler.completed.discard(req_id)

    def reset(self) -> None:
        self._scheduler.completed.clear()

    def first_live_chunk_idx(
        self, _req_status: RequestOffloadState, _config_group_idx: int
    ) -> int | None:
        return None

    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        _req_statuses: dict[str, RequestOffloadState],
        sink: Any,
    ) -> None:
        sched = self._scheduler
        if sched.completed:
            preempted = scheduler_output.preempted_req_ids
            pending = sched.completed - set(preempted) if preempted else sched.completed
            for name in pending:
                sink.jobs |= sched.record(name)
            sched.completed = set()
        req_status_get = sched._req_status.get
        completed_add = sched.completed.add
        for name, count in scheduler_output.num_scheduled_tokens.items():
            status = req_status_get(name)
            if status is None:
                continue
            req = status.req
            computed = req.num_computed_tokens
            if computed < req.num_prompt_tokens <= computed + count:
                completed_add(name)
        if scheduler_output.finished_req_ids:
            tables = sched.tables
            settled_reqs = sched._settled
            for name in scheduler_output.finished_req_ids:
                _ = tables.pop(name, None)
                settled_reqs.discard(name)


@final
class Scheduler(OffloadingConnectorScheduler):
    """vLLM's connector scheduler, whose prefix scan asks a tiering manager for all its keys at
    once, so the promotions the scan starts share one host-tier allocation."""

    def __init__(
        self, spec: OffloadingSpec, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> None:
        super().__init__(spec, vllm_config, kv_cache_config)
        extra = spec.extra_config
        self.partial_store = bool(extra.get("partial_store", False))
        self.partial_load = bool(extra.get("partial_load", False))
        self.partial_resume = bool(extra.get("partial_resume", False))
        # Every cache group's spec, the groups vLLM offloads among them, and the offloaded group
        # whose blocks the others' record blocks ride with: the first windowed one.
        self.specs: list[KVCacheGroup] = list(kv_cache_config.kv_cache_groups)
        self.offloaded = [config.group_idx for config in self.config.kv_group_configs]
        self.host = next(
            (
                at
                for at, config in enumerate(self.config.kv_group_configs)
                if config.sliding_window_size_in_chunks is not None
            ),
            0,
        )
        # Each request's block IDs of every group and the requests whose prompt the last step
        # completed (with `partial_store`), and the record and its committed version each request
        # with `partial_load` loads in its next allocation.
        self.tables: dict[str, list[list[int]]] = {}
        self.completed: set[str] = set()
        self.partials: dict[str, tuple[Partial, int]] = {}
        self._settled: set[str] = set()
        if hasattr(self, "_store_handlers"):
            if (on_compute := self._store_handlers.get(StoreTrigger.ON_COMPUTE)) is not None:
                self._store_handlers[StoreTrigger.ON_COMPUTE] = _FilteredOnComputeHandler(
                    on_compute, self
                )
            if self.partial_store:
                self._store_handlers["_furiosa_partial"] = _PartialStoreHandler(self)
        self._has_swa_tails = (
            any(
                self._final_swa_alignment_blocks(config) is not None
                for config in self.config.kv_group_configs
            )
            if hasattr(self, "_final_swa_alignment_blocks")
            else bool(getattr(self, "_sliding_window_groups", ()))
        )
        self.reset = False
        self.engine = spec.config.engine_id
        # An aligned group keeps its open state only at its boundaries, as a Mamba group does in
        # align mode: vLLM's lookup rounds the hit window down to them.
        aligned = [
            group.manager_config.params.sliding_window
            for group in self.specs
            if issubclass(group.manager_cls, window.AlignedManager)
            and isinstance(group.manager_config.params, SlidingWindowManager.Params)
        ]
        if aligned:
            self._mamba_align_size = max(aligned)
        # The trace directory, and whether each load's keys are logged there for its check.
        section = Section.parse(vllm_config)
        self.directory = section.trace
        self.check = section.check
        self.trace = Trace.open(self.directory)
        # The boundary of each partial record a traced or resuming server stored, by its anchor
        # hash.
        self.anchors: OrderedDict[bytes, int] = OrderedDict()
        # The names published into the shared tier, which end a hand-off's wait for its record.
        shared = next(
            (
                tier
                for tier in getattr(self.manager, "secondary_tiers", ())
                if isinstance(tier, Disk) and tier.shared
            ),
            None,
        )
        self.published = (
            shared.watch or Published(shared.directory)
            if self.partial_load and shared is not None
            else None
        )
        if shared is not None and shared.watch is None:
            shared.watch = self.published
        # Each block ID's places in the sliding-window groups' block IDs of the requests: the
        # request, its state, the window group's index and the position.
        self.places: dict[int, list[tuple[str, RequestOffloadState, int, int]]] = {}
        # The windowed groups, whose states below each request's `End` a whole tier evicts first.
        tiers = getattr(self.manager, "secondary_tiers", ())
        self.windowed = (
            frozenset(
                config.group_idx
                for config in self.config.kv_group_configs
                if config.sliding_window_size_in_chunks is not None
            )
            if any(isinstance(tier, Disk) and tier.whole for tier in tiers)
            else None
        )

        self.capacity_probe = None
        if probe := extra.get("prefix_capacity_probe"):
            from furiosa_opt_vllm.offload.capacity import Capacity

            if not isinstance(self.manager, Tiering) or shared is None:
                raise ValueError("prefix capacity experiment requires shared P tiering")
            self.capacity_probe = Capacity(self, shared, self.manager.primary_tier, probe)

    @override
    def _lookup(self, req_status, max_num_new_tokens=None):
        # Upstream has keyed all groups and set the actual device prefix here. The ordinary
        # lookup below can promote files and evict host chunks.
        if self.capacity_probe is not None:
            self.capacity_probe.predict(req_status, max_num_new_tokens)
        return super()._lookup(req_status, max_num_new_tokens)

    @override
    def reset_cache(self) -> None:
        super().reset_cache()
        self.reset = bool(self._current_batch_jobs_to_flush)
        # Every request stores from its first chunk again: each place it holds is pending.
        self.places = {}
        self._settled.clear()
        for name, status in self._req_status.items():
            status.settled = False
            for i, grp_idx in enumerate(self._sliding_window_groups):
                for j, block in enumerate(status.group_states[grp_idx].block_ids):
                    if block != 0:
                        self.places.setdefault(block, []).append((name, status, i, j))

    @override
    def shutdown(self) -> None:
        if self.capacity_probe is not None:
            self.capacity_probe.close()
        if self.published is not None:
            self.published.close()
        super().shutdown()
        if self.trace is not None:
            self.trace.close()

    def partial(self, request: Request) -> Partial | None:
        aligned = self.config.alignment_tokens
        if not aligned:
            return None
        return Partial.of(
            request.num_prompt_tokens, self.specs, self.config.tokens_per_hash, aligned
        )

    @override
    def get_num_new_matched_tokens(self, request, num_computed_tokens, max_num_new_tokens=None):
        result = self.matched(request, num_computed_tokens, max_num_new_tokens)
        if self.trace is not None:
            self.trace("lookup", request.request_id, "retry" if result[0] is None else result[0])
        return result

    def matched(
        self, request: Request, num_computed_tokens: int, max_num_new_tokens: int | None
    ) -> tuple[int | None, bool]:
        """vLLM's new matched tokens, up to a partial record's boundary when the tiers hold the
        record, and none while the hand-off waits for a prompt the prefill server completed."""
        if self.asleep(request):
            return None, False
        result = super().get_num_new_matched_tokens(
            request, num_computed_tokens, max_num_new_tokens
        )
        hit, _ = result
        self.partials.pop(request.request_id, None)
        aligned = self.config.alignment_tokens
        if (
            bool(
                request.sampling_params is not None
                and request.sampling_params.skip_reading_prefix_cache
            )
            or not aligned
            or request.num_tokens != request.num_prompt_tokens
            or max_num_new_tokens is not None
        ):
            return result
        if hit is None:
            self.prefetch(request)
            return result
        state = self._req_status[request.request_id]
        if state.max_load_tokens is not None:
            return result
        target = ((request.num_prompt_tokens - 1) // aligned) * aligned
        end = num_computed_tokens + hit
        if self.partial_store and end < target and (self.trace is not None or self.partial_resume):
            stored = self.stored(request, end)
            held = self.trace is not None and self.held(request, stored)
            claimed = (
                self.claim(request, stored, state, num_computed_tokens)
                if stored is not None and self.partial_resume
                else None
            )
            if self.trace is not None:
                boundary = 0 if stored is None else stored.boundary
                # The prompt tokens the claim skips past the hit, 0 when it resumes at none.
                skipped = boundary - end if claimed is not None and claimed[1] else 0
                self.trace("resume", request.request_id, end, boundary, held, f"claimed={skipped}")
            if claimed is not None:
                return claimed
        if num_computed_tokens + hit >= target:
            partial = self.partial(request) if self.partial_load else None
            if partial is None or num_computed_tokens + hit != target:
                return result
            claimed = self.claim(request, partial, state, num_computed_tokens)
            if claimed is not None:
                return claimed
        if not handed(request):
            return result
        now = monotonic()
        if not hasattr(state, "handoff_deadline"):
            state.handoff_deadline = now + WAIT
        partial = self.partial(request) if self.partial_load else None
        if self.published is not None:
            hashes = request.block_hashes
            if partial is not None:
                record = [
                    bytes(key).hex()
                    for version in (0, 1)
                    for items in partial.places(hashes, self.offloaded, self.host, version)
                    for key, _, _ in items
                ]
                chunk = self.chunk(request, target)
                if chunk is not None and self.published.seen([chunk]):
                    state.handoff_deadline = min(state.handoff_deadline, now + SETTLE)
                state.awaited = [*record, *([] if chunk is None else [chunk])]
            elif target > 0:
                names = [
                    bytes(keyed(hashes[at], c.group_idx)).hex()
                    for c in self.config.kv_group_configs
                    if 0
                    <= (at := target // c.tokens_per_chunk * c.hashes_per_chunk - 1)
                    < len(hashes)
                ]
                if unseen := [n for n in names if not self.published.seen([n])]:
                    state.awaited = unseen
                elif names:
                    state.handoff_deadline = min(state.handoff_deadline, now + SETTLE)
        if now < state.handoff_deadline:
            return None, False
        return result

    def asleep(self, request: Request) -> bool:
        """Whether `request` is a hand-off that waits on with none of the names it awaits
        published: a publish of one, or its deadline, sends it to the tiers again."""
        state = self._req_status.get(request.request_id)
        if state is None:
            return False
        awaited = getattr(state, "awaited", None)
        if not awaited or self.published is None or monotonic() >= state.handoff_deadline:
            return False
        if self.published.seen(awaited):
            state.awaited = None
            return False
        return True

    def chunk(self, request: Request, end: int) -> str | None:
        """The shared tier's name of the full history's chunk of `request` that ends at `end`,
        `None` past its block hashes."""
        hashes = request.block_hashes
        for config in self.config.kv_group_configs:
            if config.sliding_window_size_in_chunks is None:
                at = end // config.tokens_per_chunk * config.hashes_per_chunk - 1
                if not 0 <= at < len(hashes):
                    return None
                return bytes(keyed(hashes[at], config.group_idx)).hex()
        return None

    def prefetch(self, request: Request) -> None:
        """Starts the promotion of the record of a prompt the prefill server completed while its
        prefix still promotes, so both promotions end in one step."""
        if not self.partial_load or not handed(request):
            return
        partial, state = self.partial(request), self._req_status[request.request_id]
        if partial is not None and state.max_load_tokens is None:
            _ = self.find(partial, state)

    def claim(
        self, request: Request, partial: Partial, state: RequestOffloadState, computed: int
    ) -> tuple[int | None, bool] | None:
        """vLLM's new matched tokens of `request`, `computed` of them local, up to `partial`'s
        boundary when the tiers hold the record, a retry while a tier still promotes it, and
        `None` when they lack it."""
        found, version = self.find(partial, state)
        if found is LookupResult.HIT:
            self.partials[request.request_id] = (partial, version)
            state.update_num_hit_chunks(partial.boundary)
            return partial.boundary - computed, True
        # A record a tier still promotes is asked for again, as a pending prefix is.
        if found is LookupResult.HIT_PENDING:
            return None, False
        return None

    def stored(self, request: Request, end: int) -> Partial | None:
        """The partial record a server stored for a prefix of `request` at the deepest boundary
        past `end` within its aligned block, `None` for none: this server's by its anchors, another
        server's by the tiers."""
        hashed, aligned = self.config.tokens_per_hash, self.config.alignment_tokens
        assert aligned
        hashes = request.block_hashes
        top = min(
            end // aligned * aligned + aligned - hashed,
            len(hashes) * hashed,
            last(request.num_prompt_tokens, hashed),
        )
        for at in range(top, end, -hashed):
            partial = Partial.of(at, self.specs, hashed, aligned, end=True)
            if partial is None:
                continue
            if self.anchors.get(hashes[at // hashed - 1]) == at:
                return partial
            if self.recorded(request, partial):
                return partial
        return None

    def recorded(self, request: Request, partial: Partial) -> bool:
        """Whether a tier holds the first block of `partial`, a record of a prefix of `request`,
        under either version."""
        manager = self.manager
        primary = manager.primary_tier if isinstance(manager, Tiering) else manager
        tiers = getattr(manager, "secondary_tiers", ())
        disks = [tier for tier in tiers if isinstance(tier, Disk)]
        hashes = request.block_hashes
        for version in (0, 1):
            key = partial.places(hashes, self.offloaded, self.host, version)[self.host][0][0]
            if isinstance(primary, Primary) and primary.holds(key):
                return True
            if any(disk.has(key) for disk in disks):
                return True
        return False

    def recordless(self, name: str) -> bool:
        """Whether request `name` stores no partial record: the prefill server computed its prompt,
        or this server already did."""
        status = self._req_status.get(name)
        if status is None:
            return True
        request = status.req
        return handed(request) or request.num_computed_tokens >= request.num_prompt_tokens

    def held(self, request: Request, partial: Partial | None) -> bool:
        """Whether the host tier holds `partial`, a record of a prefix of `request`."""
        primary = self.manager.primary_tier if isinstance(self.manager, Tiering) else None
        if partial is None or not isinstance(primary, Primary):
            return False
        places = partial.places(request.block_hashes, self.offloaded, self.host)
        return primary.holds(places[self.host][0][0])

    def find(self, partial: Partial, state: RequestOffloadState) -> tuple[LookupResult, int]:
        """Whether every block of `partial` is in a tier, under the keys of either committed
        version: a hit, a miss, or a pending lookup, and the version found."""
        found = LookupResult.MISS
        hashes = state.req.block_hashes
        for version in (0, 1):
            keys = [
                key
                for items in partial.places(hashes, self.offloaded, self.host, version)
                for key, _, _ in items
            ]
            for key in keys:
                state.req_context.set_offload_key_position(key, partial.boundary)
            if isinstance(self.manager, Tiering):
                results = self.manager.lookup_prefix(keys, state.req_context)
            else:
                results = [self.manager.lookup(key, state.req_context) for key in keys]
            if LookupResult.MISS in results or len(results) < len(keys):
                continue
            if all(result is LookupResult.HIT for result in results):
                return LookupResult.HIT, version
            found = LookupResult.HIT_PENDING
        return found, 0

    @override
    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        found = self.partials.pop(request.request_id, None)
        state = self._req_status[request.request_id]
        if (
            found is None
            or state.num_locally_computed_tokens + num_external_tokens != found[0].boundary
        ):
            super().update_state_after_alloc(request, blocks, num_external_tokens)
        else:
            self.load(request, blocks, *found, state)
        # A request the step takes from the waiting queue looked its blocks up anew, and a load
        # sets the chunks it stored.
        state.settled = False
        self._settled.discard(request.request_id)
        if self.trace is not None and num_external_tokens:
            self.trace("issue", request.request_id, *sorted(state.transfer_jobs))

    @override
    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        if self.capacity_probe is not None:
            self.capacity_probe.scheduled(scheduler_output)
        if self.trace is not None:
            for new in scheduler_output.scheduled_new_reqs:
                self.trace("first", new.req_id)
        meta = super().build_connector_meta(scheduler_output)
        if self.reset:
            self.reset = False
            assert isinstance(meta, OffloadingConnectorMetadata)
            return Reset(meta.load_jobs, meta.store_jobs, meta.jobs_to_flush)
        return meta

    @override
    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if self.trace is not None:
            for name in connector_output.finished_recving or ():
                self.trace("recved", name)
        super().update_connector_output(connector_output)

    def load(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        partial: Partial,
        version: int,
        state: RequestOffloadState,
    ) -> None:
        """Starts the load of a request that resumes at `partial`'s boundary: its full history's
        chunks from the device's prefix to the last aligned block, then the record's blocks, its
        aligned groups' open C128 states declared committed in `version` before any launch."""
        local = state.num_locally_computed_tokens
        aligned = self.config.alignment_tokens
        assert aligned
        start = partial.boundary // aligned * aligned
        places = partial.places(request.block_hashes, self.offloaded, self.host, version)
        keys: list[OffloadKey] = []
        versioned: list[int] = []
        targets: list[int] = []
        sizes: list[int] = []
        indices: list[int] = []
        for config, group, items in zip(
            self.config.kv_group_configs, state.group_states, places, strict=True
        ):
            owned = blocks.blocks[config.group_idx]
            fresh = cdiv(local, config.tokens_per_block)
            named: list[tuple[OffloadKey, int, int]] = []
            if config.sliding_window_size_in_chunks is None:
                named += [
                    (group.offload_keys[index], config.group_idx, index)
                    for index in range(fresh, start // config.tokens_per_block)
                ]
            named += items
            count, first = 0, None
            for key, owner, index in named:
                block = blocks.blocks[owner][index]
                # A block of the device's prefix holds its hash; one past the window is null.
                if block.is_null or block.block_hash is not None:
                    continue
                keys.append(key)
                targets.append(block.block_id)
                if owner in partial.versioned:
                    versioned.append(block.block_id)
                count += 1
                first = index if first is None else first
            sizes.append(count)
            indices.append(first or 0)
            self._current_batch_allocated_block_ids.update(
                block.block_id for block in owned if block.block_id != 0
            )
            if state.offloading_context.policy == OffloadPolicy.CHUNK_LEVEL:
                if hasattr(group, "next_stored_chunk_idx"):
                    group.next_stored_chunk_idx = partial.boundary // config.tokens_per_chunk
                elif hasattr(self, "_store_handlers"):
                    on_compute = self._store_handlers.get(StoreTrigger.ON_COMPUTE)
                    if on_compute is not None:
                        on_compute.on_load_scheduled(state, partial.boundary)
        for owner, owned in enumerate(blocks.blocks):
            if owner not in self.offloaded:
                self._current_batch_allocated_block_ids.update(
                    block.block_id for block in owned if block.block_id != 0
                )
        job = self._generate_job_id()
        self._current_batch_load_jobs[job] = TransferJob(
            req_id=request.request_id,
            src_spec=self.manager.prepare_load(keys, state.req_context),
            dst_spec=GPULoadStoreSpec(targets, group_sizes=sizes, block_indices=indices),
        )
        if versioned:
            versions = BINDINGS[self.engine].versions
            assert versions is not None
            versions.decoder.commit(versions.cache, versioned, [version] * len(versioned))
            if self.trace is not None:
                self.trace("commit", request.request_id, version, len(versioned))
        # A load can only be issued when no other jobs are pending.
        assert not state.transfer_jobs
        state.transfer_jobs.add(job)
        job_map = self._job_statuses if hasattr(self, "_job_statuses") else self._jobs
        job_map[job] = TransferJobStatus(
            req_id=request.request_id,
            pending_count=self.config.num_workers,
            keys=tuple(keys),
            is_store=False,
        )
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.update(keys)
        if self.check and self.directory is not None:
            # The keys of the load's blocks in the order the worker reads them back.
            with (self.directory / f"check-{os.getpid()}.log").open("a") as log:
                _ = log.write(f"record {job} {' '.join(bytes(key).hex() for key in keys)}\n")

    @override
    def on_new_request(self, request: Request) -> None:
        prompt = request.num_prompt_tokens
        hashed, aligned = self.config.tokens_per_hash, self.config.alignment_tokens
        if self.partial_store and DECODER in (request.kv_transfer_params or {}):
            if (boundary := last(prompt, hashed)) > 0 and (not aligned or boundary % aligned != 0):
                cut(request, boundary, hashed)
        context = _create_req_context(request, self)
        if self.windowed is not None and aligned:
            end = last(prompt, aligned)
            context.set_state(End(end, self.windowed, aligned, self.config.retention_interval))
        self._req_status[request.request_id] = State(
            config=self.config,
            req=request,
            req_context=context,
            offloading_context=self.manager.on_new_request(context),
        )

    @override
    def _maximal_prefix_lookup(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
        req: Request,
        group_config: GroupOffloadConfig,
        start_chunk_idx: int,
    ) -> int | None:
        if not isinstance(self.manager, Tiering):
            return super()._maximal_prefix_lookup(
                keys, req_context, req, group_config, start_chunk_idx
            )
        keys = list(keys)
        results = self.manager.lookup_prefix(keys, req_context)
        for index, result in enumerate(results):
            if result is LookupResult.HIT:
                chunk = start_chunk_idx + index
                self._events_tracker.record_lookup(req, group_config, chunk, keys[index])
        if LookupResult.HIT_PENDING in results or LookupResult.RETRY in results:
            return None
        return results.count(LookupResult.HIT)

    @override
    def _update_req_states(self, scheduler_output: SchedulerOutput) -> None:
        if isinstance(scheduler_output, Mirrored):
            self._current_batch_allocated_block_ids.update(scheduler_output.leased)
        self._update_states(scheduler_output)

    def _update_states(self, scheduler_output: SchedulerOutput) -> None:
        """vLLM's `_update_req_states`, which finds the pending store positions that hold a block
        the step allocates through the places of each block ID. A request that stored every chunk
        below its fixed cap (`settled`) takes no new key or block position: its new blocks only
        flush the stores that read them."""
        new_block_ids_end: dict[str, tuple[int, ...]] = {}
        allocated = self._current_batch_allocated_block_ids
        req_status_map, partial_store, tables = self._req_status, self.partial_store, self.tables
        sw_groups = self._sliding_window_groups

        def record_blocks(req_id: str, groups: tuple[list[int], ...], replace: bool) -> None:
            for ids in groups:
                if ids:
                    allocated.update(ids)
            allocated.discard(0)
            if partial_store and (req_id in tables or not self.recordless(req_id)):
                table = tables.get(req_id)
                if table is None or replace:
                    tables[req_id] = [list(ids) for ids in groups]
                else:
                    for held, ids in zip(table, groups, strict=True):
                        if ids:
                            held.extend(ids)

        for req_data in scheduler_output.scheduled_new_reqs:
            req_id, groups = req_data.req_id, req_data.block_ids
            req_status = req_status_map[req_id]
            settled = getattr(req_status, "settled", False)
            if not settled:
                req_status.update_offload_keys()
            if groups:
                if not settled:
                    if sw_groups:
                        new_block_ids_end[req_id] = tuple(
                            len(req_status.group_states[g].block_ids) for g in sw_groups
                        )
                    req_status.update_block_id_groups(groups)
                record_blocks(req_id, groups, True)
        cached_reqs = scheduler_output.scheduled_cached_reqs
        settled_reqs = self._settled
        for req_id, groups in zip(cached_reqs.req_ids, cached_reqs.new_block_ids, strict=True):
            if req_id in settled_reqs:
                if groups:
                    record_blocks(req_id, groups, False)
                continue
            req_status = req_status_map[req_id]
            if getattr(req_status, "settled", False):
                settled_reqs.add(req_id)
                if groups:
                    record_blocks(req_id, groups, False)
                continue
            req_status.update_offload_keys()
            if groups:
                if sw_groups:
                    new_block_ids_end[req_id] = tuple(
                        len(req_status.group_states[g].block_ids) for g in sw_groups
                    )
                req_status.update_block_id_groups(groups)
                record_blocks(req_id, groups, False)
        for copy in scheduler_output.kv_cache_block_copies or ():
            allocated.add(copy.dst_block_id)
        if not sw_groups:
            return
        blocks_per_chunk = self.config.blocks_per_chunk
        places = self.places
        if places:
            for block in allocated:
                found = places.get(block)
                if found is None:
                    continue
                # A place stays while it holds the block past stored chunks, as one of this step's.
                kept: list[tuple[str, RequestOffloadState, int, int]] = []
                for place in found:
                    name, status, i, j = place
                    state = status.group_states[sw_groups[i]]
                    block_ids = state.block_ids
                    next_stored = (
                        state.next_stored_chunk_idx
                        if hasattr(state, "next_stored_chunk_idx")
                        else (
                            (
                                on_compute._next_stored_chunk_idxs.get(name, None)
                                if (on_compute := self._store_handlers.get(StoreTrigger.ON_COMPUTE))
                                is not None
                                else None
                            )
                            or [0] * len(status.group_states)
                        )[sw_groups[i]]
                    )
                    if (
                        req_status_map.get(name) is not status
                        or j >= len(block_ids)
                        or block_ids[j] != block
                        or j < next_stored * blocks_per_chunk
                    ):
                        continue
                    ends = new_block_ids_end.get(name)
                    if j < (ends[i] if ends is not None else len(block_ids)):
                        block_ids[j] = 0
                    else:
                        kept.append(place)
                if kept:
                    places[block] = kept
                else:
                    del places[block]
        # The step's new positions join after the pass: vLLM leaves them as they are.
        for name, ends in new_block_ids_end.items():
            status = req_status_map[name]
            for i, grp_idx in enumerate(sw_groups):
                block_ids = status.group_states[grp_idx].block_ids
                for j in range(ends[i], len(block_ids)):
                    if (block := block_ids[j]) != 0:
                        places.setdefault(block, []).append((name, status, i, j))

    def _filter_store_offers(
        self,
        scheduler_output: SchedulerOutput,
        next_stored_map: dict[str, list[int]],
    ) -> SchedulerOutput | None:
        """Offer vLLM's ON_COMPUTE handler only requests with a new chunk or finished SWA tail."""
        tails = self._has_swa_tails
        req_status_get, stores, running_status = (
            self._req_status.get,
            self.stores,
            RequestStatus.RUNNING,
        )
        settled_reqs = self._settled
        offered_sched: dict[str, int] = {}
        if tails:
            for name, count in scheduler_output.num_scheduled_tokens.items():
                if name in settled_reqs:
                    status = req_status_get(name)
                    if (
                        status is not None
                        and status.req.status is not running_status
                        and status.req.is_finished()
                    ):
                        offered_sched[name] = count
                    continue
                if (status := req_status_get(name)) is None:
                    continue
                if (status.req.status is not running_status and status.req.is_finished()) or (
                    not getattr(status, "settled", False)
                    and stores(name, count, next_stored_map.get(name))
                ):
                    offered_sched[name] = count
        else:
            for name, count in scheduler_output.num_scheduled_tokens.items():
                if name in settled_reqs:
                    continue
                if (status := req_status_get(name)) is None:
                    continue
                if getattr(status, "settled", False):
                    settled_reqs.add(name)
                elif stores(name, count, next_stored_map.get(name)):
                    offered_sched[name] = count
        offered_fin = [
            name
            for name in scheduler_output.finished_req_ids or ()
            if (status := req_status_get(name)) is not None
            and (
                (tails and status.req.is_finished())
                or (
                    not getattr(status, "settled", False)
                    and stores(name, 0, next_stored_map.get(name))
                )
            )
        ]
        if not offered_sched and not offered_fin:
            return None
        return cast("SchedulerOutput", Offers(offered_sched, offered_fin))  # pyright: ignore[reportInvalidCast]

    def record(self, name: str) -> dict[int, TransferJob]:
        """The store job of the partial record at the end of request `name`'s prompt, which the
        last step completed, its aligned groups keyed with the version their open state is
        committed in after that step's launches: none when the end is no boundary, a block the
        record reads is gone, or the decoder holds no open state there."""
        status = self._req_status.get(name)
        table = self.tables.get(name)
        binding = BINDINGS.get(self.engine)
        versions = None if binding is None else binding.versions
        if status is None or table is None or versions is None:
            return {}
        request = status.req
        if handed(request):
            return {}
        aligned = self.config.alignment_tokens
        partial = (
            Partial.of(
                request.num_prompt_tokens,
                self.specs,
                self.config.tokens_per_hash,
                aligned,
                end=True,
            )
            if aligned
            else None
        )
        job_map = self._job_statuses if hasattr(self, "_job_statuses") else self._jobs
        if (
            partial is None
            or request.status is RequestStatus.FINISHED_ABORTED
            or request.num_computed_tokens != request.num_prompt_tokens
            or len(request.block_hashes) <= partial.anchor
            or any(not job_map[job].is_store for job in status.transfer_jobs)
        ):
            return {}
        blocks = [
            table[group][index]
            for group in partial.versioned
            for index in partial.blocks[group]
            if index < len(table[group]) and table[group][index] != 0
        ]
        committed = set(versions.decoder.committed(versions.cache, blocks))
        if len(committed) != 1 or None in committed:
            return {}
        (version,) = committed
        assert version is not None
        places = partial.places(request.block_hashes, self.offloaded, self.host, version)
        for items in places:
            for key, owner, index in items:
                if index >= len(table[owner]) or table[owner][index] == 0:
                    return {}
                status.req_context.set_offload_key_position(key, partial.boundary)
        stored = self.manager.prepare_store(
            [key for items in places for key, _, _ in items],
            status.req_context,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        if stored is None or not stored.keys_to_store:
            return {}
        chosen = set(stored.keys_to_store)
        sources: list[int] = []
        sizes: list[int] = []
        indices: list[int] = []
        for items in places:
            picked = [(table[owner][index], index) for key, owner, index in items if key in chosen]
            sources += [block for block, _ in picked]
            sizes.append(len(picked))
            indices.append(picked[0][1] if picked else 0)
        job = self._generate_job_id()
        status.transfer_jobs.add(job)
        # A step that takes a block of a finished request flushes the store first.
        for block in sources:
            self._block_id_to_pending_jobs.setdefault(block, set()).add(job)
            if block in self._current_batch_allocated_block_ids:
                self._current_batch_jobs_to_flush.add(job)
        job_map[job] = TransferJobStatus(
            req_id=name,
            pending_count=self.config.num_workers,
            keys=tuple(chosen),
            is_store=True,
            fenced_block_ids=sources,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        if self.trace is not None or self.partial_resume:
            anchor = request.block_hashes[partial.anchor]
            self.anchors[anchor] = partial.boundary
            self.anchors.move_to_end(anchor)
            while len(self.anchors) > ANCHORS:
                _ = self.anchors.popitem(last=False)
        return {
            job: TransferJob(
                req_id=name,
                src_spec=Written(sources, group_sizes=sizes, block_indices=indices),
                dst_spec=stored.store_spec,
            )
        }

    def stores(self, name: str, scheduled: int, next_idxs: Sequence[int] | None = None) -> bool:
        """Whether vLLM's store-job builder finds a chunk to store for request `name`, of which a
        step schedules `scheduled` tokens; without one it leaves the request as it was."""
        status = self._req_status.get(name)
        if status is None or getattr(status, "settled", False):
            return False
        request = status.req
        if request.status is RequestStatus.FINISHED_ABORTED:
            tokens = request.num_computed_tokens
        elif request.is_finished():
            tokens = max(request.num_prompt_tokens, request.num_tokens - 1)
        else:
            tokens = request.num_computed_tokens + scheduled
        offloadable = status.num_offloadable_tokens(tokens)
        # A group stores a chunk only past its stored ones, keyed and within the offloadable tokens.
        for idx, (config, state) in enumerate(
            zip(self.config.kv_group_configs, status.group_states, strict=True)
        ):
            stored = next_idxs[idx] if next_idxs is not None else 0
            if (
                len(state.offload_keys) > stored
                and offloadable >= (stored + 1) * config.tokens_per_chunk
                and status.storable_chunks(config, state, offloadable) > stored
            ):
                return True
        # At its fixed cap of offloadable tokens a request stores no chunk until a load or a reset
        # sets its stored chunks.
        caps = [request.num_prompt_tokens] if self.config.offload_prompt_only else []
        if status.max_offload_tokens is not None:
            caps.append(status.max_offload_tokens)
        if caps and offloadable == min(caps):
            status.settled = True
            self._settled.add(name)
        return False
