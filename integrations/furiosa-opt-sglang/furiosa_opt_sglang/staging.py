"""Shared bounded host staging for SGLang's NIXL and Mooncake transports."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.staging_buffer import (
    StagingAllocator,
    staging_grid_tokens,
)
from sglang.srt.disaggregation.common.staging_handler import DecodeStagingHandler

import furiosa_opt_engine as engine
from furiosa_opt_engine.cache_transfer import (
    HostStaging,
    HostStagingCopy,
    HostStagingGroup,
    HostStagingPages,
    LayerPageRoutes,
    cache_staging_page_bytes,
)

CLEARED_CHUNK_STAGING_INFO = (-1, -1, 0, -1, 0)
# SGLang 0.5.22 uses TP inequality as its staging selector; this is not a real TP size.
STAGING_BRANCH_TP_SENTINEL = -1


class StagingBuffer:
    """Adapt SGLang's staging API to a registered HostPool allocation."""

    def __init__(self, size_bytes: int, register_memory: Callable[[int, int], None]) -> None:
        if type(size_bytes) is not int or size_bytes <= 0:
            raise ValueError("SGLang staging buffers must contain bytes")
        self._size_bytes = size_bytes
        self._register_memory: Callable[[int, int], None] | None = register_memory
        self._attachment: tuple[HostStaging, tuple[tuple[int, int], ...]] | None = None

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def get_ptr(self) -> int:
        attachment = self._attachment
        if attachment is None:
            raise RuntimeError("SGLang staging buffer is not attached to the engine cache")
        return attachment[1][0][0]

    def get_size(self) -> int:
        return self.size_bytes

    def fits(self, required_bytes: int) -> bool:
        return required_bytes <= self.size_bytes

    def attach_cache(
        self,
        cache: engine.decoder.Cache,
        chips: int,
        group: HostStagingGroup,
    ) -> HostStaging:
        """Attach an engine-owned pinned allocation to SGLang's registered staging protocol."""
        attachment = self._attachment
        existing = attachment[0] if attachment is not None else None
        if existing is None:
            page_bytes = cache_staging_page_bytes(cache, chips)
            capacity_pages = self.size_bytes // page_bytes
            if capacity_pages <= 0:
                raise ValueError(
                    f"SGLang staging buffer ({self.size_bytes} bytes) cannot hold one cache page "
                    f"({page_bytes} bytes)"
                )
        else:
            capacity_pages = existing.layout.capacity_pages
        staging = group.attach(existing, capacity_pages)
        if existing is None:
            regions = staging.regions()
            if capacity_pages * staging.layout.page_bytes != self.size_bytes:
                raise ValueError(
                    "SGLang staging size differs from its page-aligned engine allocations"
                )
            self._attachment = (staging, regions)

        register_memory = self._register_memory
        if register_memory is not None:
            assert self._attachment is not None
            for address, size in self._attachment[1]:
                register_memory(address, size)
            self._register_memory = None
        return staging


def _manager_staging_buffers(manager: Any) -> tuple[StagingBuffer, ...]:
    context = getattr(manager, "_staging_ctx", None)
    buffers = list(getattr(context, "buffers", ()) or ())
    allocator = getattr(context, "allocator", None)
    if allocator is not None:
        buffers.append(allocator.buffer)
    unique = {id(buffer): buffer for buffer in buffers}
    return tuple(unique.values())


def attach_manager_staging(
    manager: Any, cache: engine.decoder.Cache, chips: int
) -> HostStagingGroup:
    """Attach this manager's staging pools to the current engine cache generation."""
    group = getattr(manager, "_staging_group", None)
    if group is not None and group.cache is not cache:
        release_manager_staging(manager)
        group = None
    created = group is None
    if created:
        group = HostStagingGroup(cache, chips)
    try:
        for buffer in _manager_staging_buffers(manager):
            buffer.attach_cache(cache, chips, group)
    except BaseException as attach_error:
        if created:
            try:
                group.close()
            except BaseException as close_error:
                raise BaseExceptionGroup(
                    "SGLang staging attach and cleanup failed", [attach_error, close_error]
                ) from None
            raise
    if created:
        manager._staging_group = group
    return group


def manager_staging_group(manager: Any) -> HostStagingGroup | None:
    """Return this manager's group for its current engine cache generation."""
    return getattr(manager, "_staging_group", None)


def release_manager_staging(manager: Any) -> None:
    """Close the generation group before SGLang releases its engine KV storage."""
    group = getattr(manager, "_staging_group", None)
    if group is None:
        return
    try:
        group.close()
    finally:
        if group.closed:
            manager._staging_group = None


class BoundedStagingAllocator(StagingAllocator):
    """SGLang's ring and watermark allocator over engine-owned pinned memory."""

    def __init__(self, size_bytes: int, register_memory: Callable[[int, int], None]) -> None:
        self.buffer = StagingBuffer(size_bytes, register_memory)
        self.total_size = size_bytes
        self.head = 0
        self.round = 0
        self.allocations: dict[int, tuple[int, int, int]] = {}
        self.alloc_order: list[int] = []
        self.next_alloc_id = 0
        self.watermark_round = 0
        self.watermark_tail = 0
        self.lock = threading.Lock()
        self._scatter_stream: _TransferDrain | None = None

    @property
    def base_ptr(self) -> int:
        return self.buffer.get_ptr()


def staging_chunk_pages(chunked_prefill_size: int, page_size: int, backend: str) -> int:
    """Return the page-aligned transfer grid used by SGLang's staging protocol."""
    if type(chunked_prefill_size) is not int or chunked_prefill_size < 0:
        raise ValueError(f"SGLang {backend} staging chunk size must be a nonnegative integer")
    if type(page_size) is not int or page_size <= 0:
        raise ValueError(f"SGLang {backend} staging requires a positive page size")
    pages = staging_grid_tokens(chunked_prefill_size, page_size) // page_size
    if pages <= 0:
        raise ValueError(f"SGLang {backend} staging chunks must contain at least one page")
    return pages


def init_prefill_staging_buffers(
    register_memory: Callable[[int, int], None],
    kv_args: Any,
    count: int,
    chunked_prefill_size: int,
    backend: str,
) -> list[StagingBuffer]:
    """Prepare one bounded staging region per worker; attach_cache registers each region."""
    pages = staging_chunk_pages(chunked_prefill_size, kv_args.page_size, backend)
    size_bytes = pages * sum(kv_args.kv_item_lens)
    return [StagingBuffer(size_bytes, register_memory) for _ in range(count)]


def init_decode_staging_allocator(
    register_memory: Callable[[int, int], None], size_bytes: int, page_bytes: int
) -> BoundedStagingAllocator:
    """Prepare SGLang's page-aligned decode ring for registration when its cache attaches."""
    if type(size_bytes) is not int:
        raise ValueError("SGLANG_DISAGG_STAGING_POOL_SIZE_MB must be an integer byte count")
    if type(page_bytes) is not int or page_bytes <= 0:
        raise ValueError("SGLang decode staging requires a positive cache page size")
    size_bytes -= size_bytes % page_bytes
    if size_bytes < page_bytes:
        raise ValueError("SGLANG_DISAGG_STAGING_POOL_SIZE_MB must be positive")
    return BoundedStagingAllocator(size_bytes, register_memory)


def submit_packed_cache_pages(
    handler: EngineDecodeStagingHandler,
    decode_req: Any,
    staging: HostStaging,
    cache: engine.decoder.Cache,
    page_ids: Sequence[int],
    host_pages: Sequence[int],
    *,
    to_host: bool,
) -> _TransferBatch:
    """Submit page routes and track their Engine and SGLang lifetimes together."""
    if len(page_ids) != len(host_pages):
        raise ValueError("SGLang page and staging page lists must have equal lengths")
    reservation = staging.reserve_pages(host_pages)
    pages_by_layer = {
        index: LayerPageRoutes(page_ids, host_pages) for index in range(len(staging.layout.layers))
    }
    try:
        transfer = staging.copy_pages(cache, pages_by_layer, reservation, to_host=to_host)
    except BaseException:
        staging.release(reservation)
        raise
    return _TransferBatch(handler, decode_req, staging, reservation, transfer)


class _TransferBatch:
    """Track one asynchronous engine copy through SGLang's staging lifecycle."""

    def __init__(
        self,
        handler: EngineDecodeStagingHandler,
        decode_req: Any,
        staging: HostStaging,
        reservation: HostStagingPages,
        transfer: HostStagingCopy,
    ) -> None:
        self.handler = handler
        self.decode_req = decode_req
        self._staging = staging
        self._reservation = reservation
        self._transfer = transfer
        self._lock = threading.Lock()
        self._finished = False

    def query(self) -> bool:
        if not self._transfer.done():
            return False
        self.synchronize()
        return True

    def synchronize(self, observed_error: Exception | None = None) -> None:
        with self._lock:
            if self._finished:
                return
            failures = []
            try:
                self._transfer.wait()
            except BaseException as error:
                failures.append(error)
            try:
                self._staging.release(self._reservation)
            except BaseException as error:
                failures.append(error)
            self._finished = True
            if not failures:
                failure = observed_error
            elif len(failures) == 1:
                failure = failures[0]
            else:
                failure = BaseExceptionGroup("SGLang DMA and staging release failed", failures)
        with self.handler._transfer_lock:
            self.handler._transfer_batches.discard(self)
        if failure is None:
            return
        self.decode_req._staging_failed = True
        room = self.decode_req.req.bootstrap_room
        reporting_errors = []
        try:
            self.handler.kv_manager.record_failure(room, str(failure))
        except BaseException as error:
            reporting_errors.append(error)
        try:
            self.handler.kv_manager.update_status(room, KVPoll.Failed)
        except BaseException as error:
            reporting_errors.append(error)
        if reporting_errors:
            raise BaseExceptionGroup(
                "SGLang could not report a staging transfer failure",
                [failure, *reporting_errors],
            )


class _TransferDrain:
    """Drain every submitted engine DMA before SGLang releases staging pages."""

    def __init__(self, handler: EngineDecodeStagingHandler) -> None:
        self.handler = handler

    def synchronize(self) -> None:
        with self.handler._transfer_lock:
            batches = tuple(self.handler._transfer_batches)
        errors = []
        for batch in batches:
            try:
                batch.synchronize()
            except BaseException as error:
                errors.append(error)
        if errors:
            raise BaseExceptionGroup("SGLang staging transfer drain failed", errors)


class EngineDecodeStagingHandler(DecodeStagingHandler):
    """Keep SGLang's arrival/watermark lifecycle and DMA pages into engine HBM."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._transfer_batches: set[_TransferBatch] = set()
        self._transfer_lock = threading.Lock()
        self.staging_allocator._scatter_stream = _TransferDrain(self)

    def submit_chunk_scatter(
        self, room: int, chunk_idx: int, page_start: int, num_pages: int
    ) -> bool:
        with self._transfer_lock:
            decode_req = self._room_to_decode_req.get(room)
            if decode_req is None or decode_req._staging_failed:
                return False
            receiver = self._room_to_receiver.get(room)
            infos = receiver.chunk_staging_infos if receiver is not None else []
            if not 0 <= chunk_idx < len(infos):
                return False
            alloc_id, staging_offset, _, _, _ = infos[chunk_idx]
            if alloc_id < 0 or staging_offset < 0:
                return False
            try:
                batch = self._scatter_region(staging_offset, page_start, num_pages, decode_req)
            except Exception as error:
                decode_req._staging_failed = True
                self.kv_manager.record_failure(room, str(error))
                self.kv_manager.update_status(room, KVPoll.Failed)
                return False
            self._transfer_batches.add(batch)
            decode_req._chunk_events.append((batch, alloc_id))
            infos[chunk_idx] = CLEARED_CHUNK_STAGING_INFO
            return True

    def _scatter_region(
        self,
        staging_offset: int,
        page_start: int,
        num_pages: int,
        decode_req: Any,
    ) -> _TransferBatch:
        if page_start < 0:
            raise ValueError("SGLang staging page start cannot be negative")
        if num_pages <= 0:
            raise ValueError("SGLang staging scatter must contain pages")
        cache = self.kv_manager.engine_cache
        if cache is None:
            raise RuntimeError("SGLang staging receive has no attached engine cache")
        storage = cache.storage
        if storage is None:
            raise RuntimeError("engine KV storage was released during staging receive")
        page_size = cache.page_size
        group = manager_staging_group(self.kv_manager)
        if group is None:
            raise RuntimeError("SGLang staging receive has no attached engine group")
        staging_buffer = self.staging_allocator.buffer
        pool = staging_buffer.attach_cache(storage, cache.pages.chips, group)
        if staging_offset % pool.layout.page_bytes:
            raise ValueError("SGLang staging offset is not engine-page aligned")

        req_pool_idx = decode_req.req.kv.req_pool_idx
        token_start = decode_req.req.kv.cache_protected_len + page_start * page_size
        token_end = token_start + num_pages * page_size
        token_ids = self.scheduler.req_to_token_pool.req_to_token[
            req_pool_idx, token_start:token_end
        ]
        if token_ids.numel() != num_pages * page_size:
            raise ValueError("SGLang request table does not cover the received KV pages")
        page_ids = [int(token) // page_size for token in token_ids[::page_size].tolist()]
        if len(page_ids) != num_pages:
            raise ValueError("SGLang request table page count differs from staging")

        first_host_page = staging_offset // pool.layout.page_bytes
        host_pages = tuple(range(first_host_page, first_host_page + num_pages))
        if host_pages[-1] >= pool.layout.capacity_pages:
            raise ValueError("SGLang staging scatter exceeds its HostPool capacity")
        return submit_packed_cache_pages(
            self,
            decode_req,
            pool,
            cache,
            page_ids,
            host_pages,
            to_host=False,
        )
