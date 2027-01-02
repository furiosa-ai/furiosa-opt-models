"""Adapt SGLang's bounded staging rings to native pinned pages and DMA copies."""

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

from furiosa_opt_models.cache_transfer import PageTransfer
from furiosa_opt_models.serving.staging import (
    LayerPageRoutes,
    PageLease,
    PageLeasePool,
    PageStaging,
    PageStagingGroup,
    TransferKind,
)
from furiosa_opt_sglang.decoder.cache import Cache

CLEARED_CHUNK_STAGING_INFO = (-1, -1, 0, -1, 0)
# SGLang 0.5.22 uses TP inequality only to select its staging path. This is not the transfer TP.
STAGING_BRANCH_TP_SENTINEL = -1


class PointerlessStagingKVDataPointers(list[int]):
    """Keep KV addresses empty while enabling SGLang's pointer-truthiness guard."""

    def __bool__(self) -> bool:
        # SGLang's NIXL and Mooncake transfer workers use truthiness to test whether
        # KV storage exists before checking staging metadata. Furiosa owns those
        # pages, so the pointer list must remain empty for every address consumer.
        return True


class StagingBuffer:
    """One registered contiguous staging ring backed by a native pinned page pool."""

    def __init__(self, size_bytes: int, register_memory: Callable[[int, int], None]) -> None:
        if type(size_bytes) is not int or size_bytes <= 0:
            raise ValueError("SGLang staging buffers must contain bytes")
        self._size_bytes = size_bytes
        self._register_memory: Callable[[int, int], None] | None = register_memory
        self._staging: PageStaging | None = None
        self._group: PageStagingGroup | None = None
        self._host_pool = None
        self._leases: PageLeasePool | None = None

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def get_ptr(self) -> int:
        return self._require_staging().region()[0]

    def get_size(self) -> int:
        return self.size_bytes

    def fits(self, required_bytes: int) -> bool:
        return required_bytes <= self.size_bytes

    @property
    def lease_pool(self) -> PageLeasePool:
        if self._leases is None:
            raise RuntimeError("SGLang staging buffer is not attached to the model cache")
        return self._leases

    def idle(self) -> bool:
        return self._leases is None or self._leases.idle()

    def pause_if_idle(self) -> bool:
        return self._leases is None or self._leases.pause_if_idle()

    def resume(self) -> None:
        if self._leases is not None:
            self._leases.resume()

    def attach_cache(self, cache: Cache, group: PageStagingGroup) -> PageStaging:
        if self._group is group and self._staging is not None:
            return self._staging
        staging = self._staging
        if staging is None:
            capacity_pages, remainder = divmod(self.size_bytes, group.layout.buffer_bytes)
            if remainder or capacity_pages <= 0:
                raise ValueError(
                    "SGLang staging size must contain a whole number of engine cache pages"
                )
        else:
            capacity_pages = staging.capacity_pages

        staging = group.attach(staging, capacity_pages, host=self._host_pool)
        if staging.capacity_pages * staging.page_bytes != self.size_bytes:
            raise ValueError("SGLang staging size differs from its native page allocation")
        self._staging = staging
        self._group = group
        self._host_pool = staging.host
        if self._leases is None:
            self._leases = PageLeasePool(capacity_pages)
        elif self._leases.capacity_pages != capacity_pages:
            if not self._leases.idle():
                raise RuntimeError("cannot resize SGLang staging with active page leases")
            self._leases = PageLeasePool(capacity_pages)

        register = self._register_memory
        if register is not None:
            region = staging.region()
            if region[1] != self.size_bytes:
                raise ValueError("SGLang staging requires one region covering its ring")
            register(*region)
            self._register_memory = None
        return staging

    def detach_cache(self) -> None:
        if self._leases is not None and not self._leases.idle():
            raise RuntimeError("cannot detach SGLang cache staging with active page leases")
        if self._staging is not None:
            self._host_pool = self._staging.host
            self._staging = None
            self._group = None

    def _require_staging(self) -> PageStaging:
        if self._staging is None:
            raise RuntimeError("SGLang staging buffer is not attached to the model cache")
        return self._staging


def _manager_staging_buffers(manager: Any) -> tuple[StagingBuffer, ...]:
    context = getattr(manager, "_staging_ctx", None)
    buffers = list(getattr(context, "buffers", ()) or ())
    allocator = getattr(context, "allocator", None)
    if allocator is not None:
        buffers.append(allocator.buffer)
    return tuple({id(buffer): buffer for buffer in buffers}.values())


def attach_manager_staging(manager: Any, cache: Cache) -> PageStagingGroup:
    """Attach every SGLang ring to one shared copier for this model-cache generation."""
    caches = tuple(cache.storages)
    if not caches:
        raise RuntimeError("SGLang staging requires allocated engine cache storage")
    group = getattr(manager, "_staging_group", None)
    if group is not None and tuple(map(id, group.caches)) != tuple(map(id, caches)):
        release_manager_staging(manager)
        group = None
    created = group is None
    if created:
        group = PageStagingGroup(caches, cache.accelerator)
    buffers = _manager_staging_buffers(manager)
    newly_attached: list[StagingBuffer] = []
    try:
        for buffer in buffers:
            was_attached = buffer._group is group
            try:
                buffer.attach_cache(cache, group)
            except BaseException:
                if not was_attached and buffer._group is group:
                    newly_attached.append(buffer)
                raise
            if not was_attached:
                newly_attached.append(buffer)
    except BaseException as attach_error:
        try:
            for buffer in newly_attached:
                buffer.detach_cache()
            if created:
                group.close()
        except BaseException as close_error:
            raise BaseExceptionGroup(
                "SGLang staging attachment and cleanup failed", [attach_error, close_error]
            ) from None
        raise
    if created:
        manager._staging_group = group
    for buffer in buffers:
        buffer.resume()
    return group


def manager_staging_group(manager: Any) -> PageStagingGroup | None:
    return getattr(manager, "_staging_group", None)


def pause_manager_staging(manager: Any) -> None:
    """Close lease admission atomically when no transfer owns the cache generation."""
    paused: list[StagingBuffer] = []
    for buffer in _manager_staging_buffers(manager):
        if not buffer.pause_if_idle():
            for previous in paused:
                previous.resume()
            raise RuntimeError("cannot release SGLang cache staging with active page leases")
        paused.append(buffer)


def release_manager_staging(manager: Any) -> None:
    """Drop the native copy bridge before SGLang releases its cache storage."""
    group = manager_staging_group(manager)
    if group is None:
        return
    buffers = _manager_staging_buffers(manager)
    pause_manager_staging(manager)
    for buffer in buffers:
        buffer.detach_cache()
    group.close()
    manager._staging_group = None


class BoundedStagingAllocator(StagingAllocator):
    """SGLang's ring allocator whose bytes live in one native pinned page pool."""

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
    if type(chunked_prefill_size) is not int or chunked_prefill_size < 0:
        raise ValueError(f"SGLang {backend} staging chunk size must be nonnegative")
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
    pages = staging_chunk_pages(chunked_prefill_size, kv_args.page_size, backend)
    size_bytes = pages * sum(kv_args.kv_item_lens)
    return [StagingBuffer(size_bytes, register_memory) for _ in range(count)]


def init_decode_staging_allocator(
    register_memory: Callable[[int, int], None], size_bytes: int, page_bytes: int
) -> BoundedStagingAllocator:
    if type(size_bytes) is not int:
        raise ValueError("SGLANG_DISAGG_STAGING_POOL_SIZE_MB must be an integer byte count")
    if type(page_bytes) is not int or page_bytes <= 0:
        raise ValueError("SGLang decode staging requires a positive cache page size")
    size_bytes -= size_bytes % page_bytes
    if size_bytes < page_bytes:
        raise ValueError("SGLANG_DISAGG_STAGING_POOL_SIZE_MB must fit one cache page")
    return BoundedStagingAllocator(size_bytes, register_memory)


def staging_page_addresses(
    start_address: int,
    available_bytes: int,
    page_count: int,
    page_bytes: int,
    page_indices: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Resolve page offsets in the single contiguous region SGLang publishes to its peer."""
    if (
        type(start_address) is not int
        or type(available_bytes) is not int
        or type(page_count) is not int
        or type(page_bytes) is not int
        or start_address <= 0
        or available_bytes < 0
        or page_count <= 0
        or page_bytes <= 0
    ):
        raise ValueError("staging destination needs a valid address and page geometry")
    if page_count * page_bytes > available_bytes:
        raise ValueError("staging page transfer exceeds the registered region")
    indices = tuple(range(page_count)) if page_indices is None else tuple(page_indices)
    if len(indices) != page_count or any(
        type(index) is not int or index < 0 or (index + 1) * page_bytes > available_bytes
        for index in indices
    ):
        raise ValueError("staging page IDs exceed the registered region")
    return tuple(start_address + index * page_bytes for index in indices)


def submit_packed_cache_pages(
    handler: EngineDecodeStagingHandler,
    decode_req: Any,
    staging: PageStaging,
    cache: Cache,
    page_ids: Sequence[int],
    host_pages: Sequence[int],
    leases: PageLeasePool,
    *,
    to_host: bool,
) -> _TransferBatch:
    if len(page_ids) != len(host_pages):
        raise ValueError("SGLang cache and staging page lists must have equal lengths")
    routes = {
        layer: LayerPageRoutes(page_ids, host_pages)
        for engine_cache in cache.storages
        for layer in engine_cache.spec.layers
    }
    reservation = leases.reserve(host_pages)
    copy_started = False
    try:
        leases.begin(reservation, TransferKind.COPY)
        copy_started = True
        transfer = staging.copy_pages(routes, to_host=to_host)
    except BaseException as copy_error:
        cleanup_errors = []
        if copy_started:
            try:
                leases.finish(reservation, TransferKind.COPY)
            except BaseException as error:
                cleanup_errors.append(error)
        try:
            leases.release(reservation)
        except BaseException as error:
            cleanup_errors.append(error)
        if cleanup_errors:
            raise BaseExceptionGroup(
                "SGLang local copy submission and lease cleanup failed",
                [copy_error, *cleanup_errors],
            ) from None
        raise
    return _TransferBatch(handler, decode_req, staging, leases, reservation, transfer)


class _TransferBatch:
    """Track one native cache copy through SGLang's completion and failure lifecycle."""

    def __init__(
        self,
        handler: EngineDecodeStagingHandler,
        decode_req: Any,
        staging: PageStaging,
        leases: PageLeasePool,
        reservation: PageLease,
        transfer: PageTransfer,
    ) -> None:
        self.handler = handler
        self.decode_req = decode_req
        self._staging = staging
        self._leases = leases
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
                self._leases.finish(self._reservation, TransferKind.COPY)
                self._leases.release(self._reservation)
            except BaseException as error:
                failures.append(error)
            self._finished = True
            if not failures:
                failure = observed_error
            elif len(failures) == 1:
                failure = failures[0]
            else:
                failure = BaseExceptionGroup("SGLang DMA and page release failed", failures)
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
                "SGLang could not report a staging transfer failure", [failure, *reporting_errors]
            )


class _TransferDrain:
    """Drain submitted DMA before SGLang releases a staging ring."""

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
    """Scatter completed chunks from host staging pages into engine-owned cache pages."""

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
        if page_start < 0 or num_pages <= 0:
            raise ValueError("SGLang staging scatter needs a nonempty page range")
        cache: Cache = self.kv_manager.engine_cache
        if not cache.storages:
            raise RuntimeError("SGLang staging receive has no allocated cache storage")
        group = manager_staging_group(self.kv_manager)
        if group is None:
            raise RuntimeError("SGLang staging receive has no attached native copy bridge")
        staging = self.staging_allocator.buffer.attach_cache(cache, group)
        if staging_offset % staging.page_bytes:
            raise ValueError("SGLang staging offset is not cache-page aligned")

        page_size = cache.page_size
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
            raise ValueError("SGLang request table page count differs from the chunk")

        first_host_page = staging_offset // staging.page_bytes
        host_pages = tuple(range(first_host_page, first_host_page + num_pages))
        if host_pages[-1] >= staging.capacity_pages:
            raise ValueError("SGLang staging scatter exceeds its page pool")
        return submit_packed_cache_pages(
            self,
            decode_req,
            staging,
            cache,
            page_ids,
            host_pages,
            self.staging_allocator.buffer.lease_pool,
            to_host=False,
        )
