"""The host tier: vLLM's CPU offloading manager over the engine's host slots.

With the plugin's LRU, a call pins, records, stores or promotes its chunks together, with the
results, slots and effects of vLLM's loops over them; other policies run vLLM's loops.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from itertools import filterfalse, groupby
from operator import itemgetter
from typing import TYPE_CHECKING, cast, final

from typing_extensions import override
from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    OffloadingEvent,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    StoreTrigger,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import (
    CPUOffloadingManager,
    _RequestCacheAccess,  # pyright: ignore[reportPrivateUsage]
)
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager

from furiosa_opt_vllm.offload.eviction import LRU

if TYPE_CHECKING:
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

# An offload key ends with its cache group's index.
SUFFIX: Callable[[OffloadKey], bytes] = itemgetter(slice(-4, None))


@final
class Primary(CPUPrimaryTierOffloadingManager):
    def __init__(self, spec: CPUOffloadingSpec) -> None:
        CPUOffloadingManager.__init__(
            self,
            num_chunks=spec.num_chunks,
            cache_policy=spec.eviction_policy,
            cache_policy_module_path=spec.cache_policy_module_path,
            enable_events=spec.kv_events_config.enable_kv_cache_events,
            store_threshold=int(spec.extra_config.get("store_threshold", 0)),
            max_tracker_size=int(spec.extra_config.get("max_tracker_size", 64000)),
        )
        if spec.eviction_policy == "lru":
            self._policy = LRU(spec.num_chunks)
        self.complete_read = self.complete_load
        self.prepare_write = self.prepare_store
        self.complete_write = self.complete_store
        # Only the stride is consumed by vLLM's metrics; engine slots own the actual bytes.
        self.view = memoryview(bytearray(spec.kv_bytes_per_chunk)).cast(
            "B", shape=[1, spec.kv_bytes_per_chunk]
        )

    @override
    def get_kv_memoryview(self) -> memoryview:
        return self.view

    @override
    def prepare_read(self, keys: Collection[OffloadKey], req_context: ReqContext) -> LoadStoreSpec:
        return self._prepare_load(keys, req_context, record_access=False)

    def watch_removals(self, notify: Callable[[OffloadKey], None]) -> bool:
        """Register a secondary tier to revisit keys when the host drops them."""
        if not isinstance(self._policy, LRU):
            return False
        self._policy.on_remove.append(notify)
        return True

    def holds(self, key: OffloadKey) -> bool:
        return self._policy.get(key) is not None

    def promote(self, keys: Sequence[OffloadKey], req_context: ReqContext) -> list[int]:
        """The slots `prepare_write([key], req_context)` allocates for each of `keys` in turn, up
        to the first it refuses, with the same effects. The tier holds none of `keys`, which are
        distinct, and admits every offer (no store threshold)."""
        assert self.counts is None
        policy, state = self._policy, self._get_request_cache_access(req_context)
        if not isinstance(policy, LRU):
            return self._promote_each(keys, req_context)
        assert policy.chunks.keys().isdisjoint(keys) and len(set(keys)) == len(keys)
        fresh = self._num_chunks - self._num_allocated_chunks
        free = self._free_list
        # An eviction for one chunk never meets another: the promoted chunks are not ready.
        count = min(
            len(keys),
            fresh + len(free) + min(self._num_evictable_cache_chunks, len(policy.evictable)),
        )
        # A refused chunk is recorded as the ones before it.
        offered = keys[: count + 1]
        misses = [key for key in offered if key not in state.store_miss_keys]
        if misses:
            policy.on_store_miss(misses, req_context)
            state.store_miss_keys.update(misses)
        self._record_request_cache_access(offered, req_context)
        self.allocation_sizes_in_current_batch.extend([1] * len(offered))
        start = self._num_allocated_chunks
        taken = min(count, fresh)
        slots = list(range(start, start + taken))
        self._num_allocated_chunks += taken
        slots += [free.pop() for _ in range(min(count - taken, len(free)))]
        evicted = policy.evict(count - len(slots), set())
        assert evicted is not None
        self._num_evictable_cache_chunks -= len(evicted)
        slots += [chunk.chunk_id for _, chunk in evicted]
        if self.events is not None:
            self.events.extend(
                OffloadingEvent([key], self.medium, removed=True) for key, _ in evicted
            )
        promoted = keys[:count]
        policy.extend(zip(promoted, map(ChunkStatus, slots), strict=True))
        self._num_write_pending_chunks += count
        state.inserted_keys.update(promoted)
        return slots

    def _promote_each(self, keys: Sequence[OffloadKey], req_context: ReqContext) -> list[int]:
        slots: list[int] = []
        for key in keys:
            output = CPUOffloadingManager.prepare_store(
                self, [key], req_context, trigger=StoreTrigger.ON_COMPUTE
            )
            if output is None:
                break
            assert isinstance(output.store_spec, CPULoadStoreSpec)
            slots += cast("list[int]", output.store_spec.chunk_ids.tolist())
        return slots

    @override
    def _prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext, *, record_access: bool
    ) -> LoadStoreSpec:
        policy = self._policy
        if not isinstance(policy, LRU):
            return super()._prepare_load(keys, req_context, record_access=record_access)
        chunks, evictable = policy.chunks, policy.evictable
        slots: list[int] = []
        pinned = 0
        for key in keys:
            chunk = chunks.get(key)
            assert chunk is not None, f"Chunk {key!r} not found in cache"
            count = chunk.ref_cnt
            assert count >= 0, f"Chunk {key!r} is not ready for reading"
            if count == 0:
                evictable.remove(key)
                pinned += 1
            chunk.ref_cnt = count + 1
            slots.append(chunk.chunk_id)
        self._num_evictable_cache_chunks -= pinned
        assert self._num_evictable_cache_chunks >= 0
        if record_access:
            self._record_request_cache_access(keys, req_context, reused_keys=keys)
        return CPULoadStoreSpec(slots)

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger = StoreTrigger.ON_COMPUTE,
    ) -> PrepareStoreOutput | None:
        policy = self._policy
        if not isinstance(policy, LRU) or self.counts is not None:
            return super().prepare_store(keys, req_context, trigger=trigger)
        keys = list(keys)
        found = list(map(policy.chunks.get, keys))
        keys_to_store = [key for key, chunk in zip(keys, found, strict=True) if chunk is None]
        ready = [
            key
            for key, chunk in zip(keys, found, strict=True)
            if chunk is not None and chunk.ref_cnt >= 0
        ]
        state = self._get_request_cache_access(req_context)
        misses = [key for key in keys_to_store if key not in state.store_miss_keys]
        if misses:
            policy.on_store_miss(misses, req_context)
            state.store_miss_keys.update(misses)
        recorded = {*keys_to_store, *ready}
        self._record_request_cache_access(
            filter(recorded.__contains__, keys), req_context, reused_keys=ready
        )
        if not keys_to_store:
            return PrepareStoreOutput(
                keys_to_store=[], store_spec=CPULoadStoreSpec([]), evicted_keys=[]
            )
        self.allocation_sizes_in_current_batch.append(len(keys_to_store))
        evictions = len(keys_to_store) - self._get_num_free_chunks()
        evicted_keys: list[OffloadKey] = []
        if evictions > 0:
            if evictions > self._num_evictable_cache_chunks:
                return None
            evicted = policy.evict(evictions, set(keys))
            if evicted is None:
                return None
            self._num_evictable_cache_chunks -= len(evicted)
            self._free_list.extend(chunk.chunk_id for _, chunk in evicted)
            evicted_keys = [key for key, _ in evicted]
            if self.events is not None:
                self.events.append(OffloadingEvent(evicted_keys, self.medium, removed=True))
        stored = self._allocate_chunks(keys_to_store)
        policy.extend(zip(keys_to_store, stored, strict=True))
        self._num_write_pending_chunks += len(keys_to_store)
        state.inserted_keys.update(keys_to_store)
        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=CPULoadStoreSpec([chunk.chunk_id for chunk in stored]),
            evicted_keys=evicted_keys,
        )

    @override
    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        policy = self._policy
        if not isinstance(policy, LRU):
            super().complete_load(keys, req_context)
            return
        self._num_evictable_cache_chunks += policy.release(keys)

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
        *,
        trigger: StoreTrigger = StoreTrigger.ON_COMPUTE,
    ) -> None:
        policy = self._policy
        if not isinstance(policy, LRU) or not success:
            super().complete_store(keys, req_context, trigger=trigger, success=success)
            return
        stored = policy.ready(keys)
        self._num_write_pending_chunks -= len(stored)
        self._num_evictable_cache_chunks += len(stored)
        if stored and self.events is not None:
            self.events.append(OffloadingEvent(keys=stored, medium=self.medium, removed=False))

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        policy = self._policy
        if not isinstance(policy, LRU):
            super().on_request_finished(req_context)
            return
        state = req_context.get_state(_RequestCacheAccess)
        if (
            state is None
            or state.owner is not self
            or state.cache_generation != self._cache_generation
            or state.finished
        ):
            return
        state.finished = True
        # vLLM orders each group's keys by their positions, then all of them, if each has one.
        positions = req_context._offload_key_positions  # pyright: ignore[reportPrivateUsage]
        order: list[OffloadKey] = []
        placed = True
        for group in sorted(state.key_groups):
            keys = state.key_groups[group]
            if all(map(positions.__contains__, keys)):
                keys = sorted(keys, key=positions.__getitem__)
            else:
                placed = False
            order += keys
        if placed:
            order.sort(key=positions.__getitem__)
        policy.use(reversed(order))

    @override
    def _record_request_cache_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
        inserted_keys: Iterable[OffloadKey] = (),
        reused_keys: Iterable[OffloadKey] = (),
    ) -> None:
        state = self._get_request_cache_access(req_context)
        seen = state.seen_keys
        new = [key for key in dict.fromkeys(keys) if key not in seen]
        if new:
            assert not state.finished, "New cache keys observed after request finalization"
            groups = state.key_groups
            for suffix, run in groupby(new, SUFFIX):
                index = get_offload_group_idx(OffloadKey(suffix))
                groups.setdefault(index, []).extend(run)
            seen.update(new)
        state.inserted_keys.update(inserted_keys)
        # Re-reading a chunk inserted by this request is an internal transfer, not a cache access.
        state.reused_keys.update(filterfalse(state.inserted_keys.__contains__, reused_keys))

    @override
    def shutdown(self) -> None:
        CPUOffloadingManager.shutdown(self)
        self.view.release()
