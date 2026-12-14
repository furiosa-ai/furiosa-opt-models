"""vLLM's LRU eviction for the host tier, kept in recency order instead of a lazy heap."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from itertools import filterfalse, islice, takewhile
from typing import final

from typing_extensions import override
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus, order_request_keys


@final
class LRU(CachePolicy):
    """vLLM's `LRUCachePolicy`: storing a chunk or a request's use of it makes it the most recent,
    an eviction takes the least recent evictable chunks, and a pinned chunk keeps its place, so it
    leaves in that order once it is evictable again.

    Every chunk sits in one recency order, least recent first: the pinned chunks an eviction has
    passed at its least recent end wait in `front`, the others in `order`. An eviction then
    passes each pinned chunk once, where vLLM's heap rebuilds itself as it fills with stale entries.
    """

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self.evictable: set[OffloadKey] = set()
        self.on_remove: list[Callable[[OffloadKey], None]] = []
        self.front: OrderedDict[OffloadKey, None] = OrderedDict()
        self.order: OrderedDict[OffloadKey, None] = OrderedDict()

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        self.chunks[key] = chunk
        if key in self.front:
            del self.front[key]
        self.order[key] = None
        self.order.move_to_end(key)
        if chunk.ref_cnt == 0:
            self.evictable.add(key)

    def extend(self, pairs: Iterable[tuple[OffloadKey, ChunkStatus]]) -> None:
        """`insert` of each pair in turn."""
        chunks, front, order, evictable = self.chunks, self.front, self.order, self.evictable
        for key, chunk in pairs:
            chunks[key] = chunk
            if key in front:
                del front[key]
            order[key] = None
            order.move_to_end(key)
            if chunk.ref_cnt == 0:
                evictable.add(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        self.evictable.discard(key)
        for notify in self.on_remove:
            notify(key)
        if key in self.front:
            del self.front[key]
        else:
            del self.order[key]

    @override
    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        self.use(reversed(list(keys)))

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys, reused_keys
        self.use(reversed(order_request_keys(key_groups, req_context)))

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []
        evictable, order = self.evictable, self.order
        candidates = filterfalse(protected.__contains__, filter(evictable.__contains__, order))
        selected = list(islice(candidates, n))
        evicted: list[tuple[OffloadKey, ChunkStatus]] | None = None
        if len(selected) == n:
            evicted = [(key, self.chunks[key]) for key in selected]
            assert all(chunk.ref_cnt == 0 for _, chunk in evicted)
            for key in selected:
                del self.chunks[key]
                del order[key]
            evictable.difference_update(selected)
            for notify in self.on_remove:
                for key in selected:
                    notify(key)
        # The pinned chunks the selection passed lead `order` now.
        for key in list(takewhile(lambda key: key not in evictable, order)):
            del order[key]
            self.front[key] = None
        return evicted

    @override
    def clear(self) -> None:
        for notify in self.on_remove:
            for key in self.chunks:
                notify(key)
        self.chunks.clear()
        self.evictable.clear()
        self.front.clear()
        self.order.clear()

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        if key in self.front:
            # `front` must stay ahead of `order`, so the chunks after `key` leave with it.
            while (last := self.front.popitem()[0]) != key:
                self.order[last] = None
                self.order.move_to_end(last, last=False)
            self.order[key] = None
            self.order.move_to_end(key, last=False)
        elif key not in self.order:
            raise KeyError(key)
        self.evictable.add(key)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self.evictable.remove(key)

    def release(self, keys: Iterable[OffloadKey]) -> int:
        """Ends a read of each chunk of `keys` in turn, as vLLM's `complete_load` does; returns
        how many of them became evictable."""
        chunks, front, evictable = self.chunks, self.front, self.evictable
        freed = 0
        for key in keys:
            chunk = chunks.get(key)
            assert chunk is not None, f"Chunk {key!r} not found"
            count = chunk.ref_cnt
            assert count > 0, f"Chunk {key!r} ref_cnt is already 0"
            chunk.ref_cnt = count - 1
            if count == 1:
                freed += 1
                if key in front:
                    self.mark_evictable(key)
                else:
                    evictable.add(key)
        return freed

    def ready(self, keys: Iterable[OffloadKey]) -> list[OffloadKey]:
        """Makes each written chunk of `keys` readable and evictable, as vLLM's successful
        `complete_store` does; returns those keys in order."""
        chunks, front, evictable = self.chunks, self.front, self.evictable
        stored: list[OffloadKey] = []
        for key in keys:
            chunk = chunks.get(key)
            if chunk is None or chunk.ref_cnt >= 0:
                continue
            chunk.ref_cnt = 0
            if key in front:
                self.mark_evictable(key)
            else:
                evictable.add(key)
            stored.append(key)
        return stored

    def use(self, keys: Iterable[OffloadKey]) -> None:
        """Makes each held chunk of `keys`, in turn, the most recent."""
        chunks, front, order = self.chunks, self.front, self.order
        for key in keys:
            if key not in chunks:
                continue
            if key in front:
                del front[key]
                order[key] = None
            else:
                order.move_to_end(key)
