"""Shared bounded host staging for SGLang's NIXL and Mooncake transports."""

from __future__ import annotations

import struct
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
# SGLang 0.5.22 NIXL includes the GUARD frame in sends and strips it before parsing.
_NIXL_REGISTRATION_FRAME_COUNT = 24
_NIXL_SEGMENT_FRAME_INDEX = 23
_NIXL_ROOM_FRAME_INDEX = 1
# Mooncake parses its registration frames directly, without a GUARD frame.
_MOONCAKE_REGISTRATION_FRAME_COUNT = 20
_MOONCAKE_SEGMENT_FRAME_INDEX = 20
_MOONCAKE_ROOM_FRAME_INDEX = 0
_STAGING_SEGMENTS_MAGIC = b"FURSG001"
_STAGING_SEGMENTS_HEADER = struct.Struct("!8sI")
_STAGING_SEGMENT = struct.Struct("!QQ")


@dataclass(frozen=True, slots=True)
class StagingSegments:
    """Map SGLang's logical staging offsets to registered host allocations."""

    regions: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        regions = tuple(tuple(region) for region in self.regions)
        if not regions:
            raise ValueError("staging segments require at least one registered region")
        for region in regions:
            if (
                len(region) != 2
                or type(region[0]) is not int
                or type(region[1]) is not int
                or region[0] <= 0
                or region[1] <= 0
                or region[0] + region[1] > (1 << 64) - 1
                or region[1] > engine.HostBufferPool.MAX_ALLOCATION_BYTES
            ):
                raise ValueError(
                    "staging segments require valid addresses within the host allocation limit"
                )
        by_address = sorted(regions)
        if any(
            previous[0] + previous[1] > following[0]
            for previous, following in zip(by_address, by_address[1:], strict=False)
        ):
            raise ValueError("staging segment address ranges must not overlap")
        object.__setattr__(self, "regions", regions)

    @property
    def base_ptr(self) -> int:
        return self.regions[0][0]

    @property
    def total_bytes(self) -> int:
        return sum(size for _, size in self.regions)

    def encode(self) -> bytes:
        payload = bytearray(
            _STAGING_SEGMENTS_HEADER.pack(_STAGING_SEGMENTS_MAGIC, len(self.regions))
        )
        for address, size in self.regions:
            payload.extend(_STAGING_SEGMENT.pack(address, size))
        return bytes(payload)

    @classmethod
    def decode(cls, payload: bytes, *, base_ptr: int, total_bytes: int) -> StagingSegments:
        if len(payload) < _STAGING_SEGMENTS_HEADER.size:
            raise ValueError("truncated SGLang staging segment metadata")
        magic, count = _STAGING_SEGMENTS_HEADER.unpack_from(payload)
        if magic != _STAGING_SEGMENTS_MAGIC:
            raise ValueError("unsupported SGLang staging segment protocol")
        expected_bytes = _STAGING_SEGMENTS_HEADER.size + count * _STAGING_SEGMENT.size
        if count < 2 or len(payload) != expected_bytes:
            raise ValueError("invalid SGLang staging segment count or payload size")
        regions = tuple(
            _STAGING_SEGMENT.unpack_from(
                payload, _STAGING_SEGMENTS_HEADER.size + index * _STAGING_SEGMENT.size
            )
            for index in range(count)
        )
        segments = cls(regions)
        if segments.base_ptr != base_ptr or segments.total_bytes != total_bytes:
            raise ValueError("SGLang staging segment map differs from its published base and size")
        return segments

    def page_addresses(self, offset: int, page_count: int, page_bytes: int) -> tuple[int, ...]:
        """Translate page-aligned ring offsets into physical allocation addresses."""
        if (
            type(offset) is not int
            or type(page_count) is not int
            or type(page_bytes) is not int
            or offset < 0
            or page_count <= 0
            or page_bytes <= 0
            or offset % page_bytes
        ):
            raise ValueError("staging page transfer needs a nonnegative, page-aligned range")
        required_bytes = page_count * page_bytes
        if offset + required_bytes > self.total_bytes:
            raise ValueError("staging page transfer exceeds the registered segment map")
        boundary = 0
        for _, size in self.regions[:-1]:
            boundary += size
            if boundary % page_bytes:
                raise ValueError("staging segment boundary splits a cache page")

        addresses = []
        logical_start = 0
        next_page_offset = offset
        pages_left = page_count
        for address, size in self.regions:
            logical_end = logical_start + size
            if next_page_offset >= logical_end:
                logical_start = logical_end
                continue
            local_offset = next_page_offset - logical_start
            pages_here = min(pages_left, (size - local_offset) // page_bytes)
            if pages_here == 0:
                raise ValueError("staging segment boundary splits a cache page")
            addresses.extend(
                address + local_offset + index * page_bytes for index in range(pages_here)
            )
            pages_left -= pages_here
            next_page_offset += pages_here * page_bytes
            logical_start = logical_end
            if pages_left == 0:
                return tuple(addresses)
        raise ValueError("staging page transfer exceeds the registered segment map")


def parse_staging_registration(
    original: Callable[..., Any],
    cls: type,
    message: list[bytes],
    *,
    segment_frame_index: int,
) -> Any:
    """Attach the optional Furiosa segment map to an upstream peer registration."""
    registration = original(cls, message)
    if len(message) <= segment_frame_index:
        return registration
    payload = message[segment_frame_index]
    if not payload.startswith(_STAGING_SEGMENTS_MAGIC):
        raise ValueError("unexpected trailing frame in SGLang staging registration")
    segments = StagingSegments.decode(
        payload,
        base_ptr=registration.staging_base_ptr,
        total_bytes=registration.staging_total_size,
    )
    registration._furiosa_staging_segments = segments
    return registration


def staging_page_addresses(
    segments: StagingSegments | None,
    start_address: int,
    available_bytes: int,
    page_count: int,
    page_bytes: int,
) -> tuple[int, ...]:
    """Resolve a framework destination range, falling back to its native contiguous ABI."""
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
        raise ValueError("staging destination needs a valid byte range and page geometry")
    required_bytes = page_count * page_bytes
    if required_bytes > available_bytes:
        raise ValueError(
            f"staging transfer needs {required_bytes} bytes, destination has {available_bytes}"
        )
    if segments is None:
        return tuple(start_address + index * page_bytes for index in range(page_count))
    return segments.page_addresses(start_address - segments.base_ptr, page_count, page_bytes)


class _StagingRegistrationSocket:
    """Append segment metadata to SGLang's existing peer-registration message."""

    def __init__(
        self,
        socket: Any,
        staging_buffer: StagingBuffer,
        *,
        frame_count: int,
        room_frame_index: int,
    ) -> None:
        self._socket = socket
        self._staging_buffer = staging_buffer
        self._frame_count = frame_count
        self._room_frame_index = room_frame_index

    def send_multipart(self, message: Sequence[bytes], *args: Any, **kwargs: Any) -> Any:
        if len(message) == self._frame_count and message[self._room_frame_index] == b"None":
            payload = self._staging_buffer.segment_metadata()
            if payload is not None:
                message = [*message, payload]
        return self._socket.send_multipart(message, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._socket, name)


class _StagingRegistrationMixin:
    """Add segment metadata while leaving SGLang's registration messages intact."""

    _registration_frame_count: int
    _registration_room_frame_index: int

    def _connect_to_bootstrap_server(self, bootstrap_info: Any) -> tuple[Any, Any]:
        socket, lock = super()._connect_to_bootstrap_server(bootstrap_info)
        context = getattr(self.kv_mgr, "_staging_ctx", None)
        allocator = getattr(context, "allocator", None)
        if allocator is not None:
            socket = _StagingRegistrationSocket(
                socket,
                allocator.buffer,
                frame_count=self._registration_frame_count,
                room_frame_index=self._registration_room_frame_index,
            )
        return socket, lock


class StagingBuffer:
    """Adapt SGLang's logical staging ring to registered engine host allocations.

    For a multi-region ring, `get_ptr()` is the published base address; Furiosa peers use the
    attached segment metadata to resolve logical offsets to physical addresses.
    """

    def __init__(self, size_bytes: int, register_memory: Callable[[int, int], None]) -> None:
        if type(size_bytes) is not int or size_bytes <= 0:
            raise ValueError("SGLang staging buffers must contain bytes")
        self._size_bytes = size_bytes
        self._register_memory: Callable[[int, int], None] | None = register_memory
        self._registered_regions: set[tuple[int, int]] = set()
        self._attachment: tuple[HostStaging, tuple[tuple[int, int], ...]] | None = None

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def get_ptr(self) -> int:
        attachment = self._attachment
        if attachment is None:
            raise RuntimeError("SGLang staging buffer is not attached to the engine cache")
        return attachment[1][0][0]

    def segment_metadata(self) -> bytes | None:
        attachment = self._attachment
        if attachment is None:
            raise RuntimeError("SGLang staging buffer is not attached to the engine cache")
        segments = StagingSegments(attachment[1])
        return segments.encode() if len(segments.regions) > 1 else None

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
                if (address, size) in self._registered_regions:
                    continue
                register_memory(address, size)
                self._registered_regions.add((address, size))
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
