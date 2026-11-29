"""Completion and error handling for KV cache transfers submitted by serving adapters."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from time import monotonic
from typing import NamedTuple, Protocol, TypeVar, final

import furiosa_opt_engine as engine

from . import host_region as _host_region


class PendingTransfer(Protocol):
    """The completion operations adapters need for a submitted host transfer."""

    def done(self) -> bool: ...

    def wait(self) -> None: ...


TransferT = TypeVar("TransferT", bound=PendingTransfer)


@final
@dataclass(frozen=True, slots=True, init=False)
class LayerPageRoutes:
    """Device pages and corresponding host pages for one cache layer."""

    device_pages: tuple[int, ...]
    host_pages: tuple[int, ...]

    def __init__(self, device_pages: Sequence[int], host_pages: Sequence[int]) -> None:
        device_pages = tuple(device_pages)
        host_pages = tuple(host_pages)
        if len(device_pages) != len(host_pages):
            raise ValueError("cache page and staging page lists must have equal lengths")
        if any(type(page) is not int or page < 0 for page in device_pages):
            raise ValueError("cache device page IDs must be nonnegative integers")
        if any(type(page) is not int or page < 0 for page in host_pages):
            raise ValueError("cache staging page IDs must be nonnegative integers")
        object.__setattr__(self, "device_pages", device_pages)
        object.__setattr__(self, "host_pages", host_pages)


@final
@dataclass(frozen=True, slots=True)
class HostStagingLayerLayout:
    """One layer's byte range within each page-major host page."""

    byte_offset: int
    page_bytes: int

    def __post_init__(self) -> None:
        if type(self.byte_offset) is not int or self.byte_offset < 0:
            raise ValueError("cache staging layer offset must be a nonnegative integer")
        if type(self.page_bytes) is not int or self.page_bytes <= 0:
            raise ValueError("cache staging layer page size must be a positive integer")


@final
@dataclass(frozen=True, slots=True)
class HostStagingLayout:
    """Immutable page-major geometry shared by transfer adapters."""

    page_bytes: int
    capacity_pages: int
    layers: tuple[HostStagingLayerLayout, ...]

    def __post_init__(self) -> None:
        if type(self.page_bytes) is not int or self.page_bytes <= 0:
            raise ValueError("cache staging page size must be a positive integer")
        if type(self.capacity_pages) is not int or self.capacity_pages <= 0:
            raise ValueError("cache staging capacity must be a positive integer")
        layers = tuple(self.layers)
        if not layers:
            raise ValueError("cache staging layout requires at least one layer range")
        if any(type(layer) is not HostStagingLayerLayout for layer in layers):
            raise TypeError("cache staging layers must use HostStagingLayerLayout")
        object.__setattr__(self, "layers", layers)

        ranges = sorted(
            (layer.byte_offset, layer.byte_offset + layer.page_bytes) for layer in layers
        )
        cursor = 0
        for start, end in ranges:
            if start != cursor:
                raise ValueError("cache staging layer ranges must cover a packed page")
            cursor = end
        if cursor != self.page_bytes:
            raise ValueError("cache staging layer ranges differ from the packed page size")


def submit(transfers: Iterable[TransferT]) -> tuple[TransferT, ...]:
    """Submit copies and drain earlier work if a later copy cannot be submitted."""
    submitted: list[TransferT] = []
    try:
        for transfer in transfers:
            submitted.append(transfer)
    except BaseException as submit_error:
        drain_error = settle(submitted)
        if drain_error is not None and drain_error is not submit_error:
            raise submit_error from drain_error
        raise
    return tuple(submitted)


def settle(transfers: Iterable[PendingTransfer]) -> BaseException | None:
    """Wait for every submitted copy and return the first failure after draining the rest."""
    failure = None
    for transfer in transfers:
        try:
            transfer.wait()
        except BaseException as error:
            if failure is None:
                failure = error
    return failure


def _cache_page_bytes(cache: engine.decoder.Cache) -> tuple[int, ...]:
    """Validate the cache spec and return each layer's page size in engine order."""
    if cache.blocks <= 0:
        raise ValueError("cache transfers require at least one block")
    device_layers: list[engine.HbmBuffer] = cache.layers
    if not device_layers:
        raise ValueError("cache transfers require at least one layer")

    page_bytes_by_layer: list[int | None] = [None] * len(device_layers)
    for group in cache.spec.groups:
        if not 0 <= group.pool < len(cache.spec.pools):
            raise ValueError(f"engine cache group names unknown pool {group.pool}")
        page_bytes = cache.spec.pools[group.pool].bytes
        if page_bytes <= 0:
            raise ValueError("cache pages must contain bytes")
        for index in group.layers:
            if not 0 <= index < len(page_bytes_by_layer):
                raise ValueError(f"engine cache group names unknown layer {index}")
            if page_bytes_by_layer[index] is not None:
                raise ValueError(f"engine cache layer {index} appears in multiple groups")
            if len(device_layers[index]) != cache.blocks * page_bytes:
                raise ValueError(
                    f"engine cache layer {index} allocation disagrees with its page size"
                )
            page_bytes_by_layer[index] = page_bytes

    if any(page_bytes is None for page_bytes in page_bytes_by_layer):
        raise ValueError("engine cache groups do not cover every layer exactly once")
    return tuple(page_bytes for page_bytes in page_bytes_by_layer if page_bytes is not None)


def _logical_group_layers(cache: engine.decoder.Cache) -> tuple[tuple[int, ...], ...]:
    """Return complete logical cache groups in the order used by ``Cache.layout``."""
    layers_by_group: dict[int, list[int]] = {}
    for group in cache.spec.groups:
        layers_by_group.setdefault(group.logical_group, []).extend(group.layers)

    groups = tuple(tuple(layers) for _, layers in sorted(layers_by_group.items()))
    seen_layers: set[int] = set()
    for layers in groups:
        if not layers:
            raise ValueError("engine cache logical groups must contain layers")
        for layer in layers:
            if layer in seen_layers:
                raise ValueError(f"engine cache layer {layer} appears in multiple logical groups")
            seen_layers.add(layer)
    if seen_layers != set(range(len(cache.layers))):
        raise ValueError("engine cache logical groups must cover every layer exactly once")
    return groups


def _cache_transfer_geometry(
    cache: engine.decoder.Cache, chips: int
) -> tuple[engine.TransferLayout, tuple[HostStagingLayerLayout, ...], tuple[tuple[int, ...], ...]]:
    """Derive per-layer byte ranges from the engine's logical-group transfer layout."""
    if type(chips) is not int or chips <= 0:
        raise ValueError("cache staging requires at least one chip")
    page_bytes = _cache_page_bytes(cache)
    groups = _logical_group_layers(cache)
    layout = cache.layout()
    if len(layout.layer_ranges) != len(groups):
        raise ValueError("engine transfer layout differs from cache logical groups")

    layers: list[HostStagingLayerLayout | None] = [None] * len(page_bytes)
    for group_layers, ranges in zip(groups, layout.layer_ranges, strict=True):
        if len(group_layers) != len(ranges):
            raise ValueError("engine transfer layout differs from cache layer membership")
        for layer, (offset, size) in zip(group_layers, ranges, strict=True):
            expected_bytes = page_bytes[layer] * chips
            if size != expected_bytes or offset < 0 or offset + size > layout.buffer_bytes:
                raise ValueError("engine transfer layout differs from cache page geometry")
            if layers[layer] is not None:
                raise ValueError(f"engine transfer layout repeats cache layer {layer}")
            layers[layer] = HostStagingLayerLayout(byte_offset=offset, page_bytes=size)

    if any(layer is None for layer in layers):
        raise ValueError("engine transfer layout does not cover every cache layer")
    expected_page_bytes = sum(page_bytes) * chips
    if layout.buffer_bytes != expected_page_bytes:
        raise ValueError("engine transfer layout page size differs from cache page geometry")
    return layout, tuple(layer for layer in layers if layer is not None), groups


def cache_staging_page_bytes(cache: engine.decoder.Cache, chips: int) -> int:
    """Return pinned bytes needed for one cache page across all logical groups."""
    layout, _layers, _groups = _cache_transfer_geometry(cache, chips)
    return layout.buffer_bytes


def bounded_staging_capacity(page_bytes: int, budget_bytes: int, *, max_pages: int) -> int:
    """Fit a bounded number of pages into a pinned-memory budget."""
    if type(page_bytes) is not int or page_bytes <= 0:
        raise ValueError("cache staging page size must be positive")
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError("cache staging budget must be positive")
    if type(max_pages) is not int or max_pages <= 0:
        raise ValueError("cache staging maximum page count must be positive")

    capacity = min(max_pages, budget_bytes // page_bytes)
    if capacity <= 0:
        raise ValueError(
            f"cache staging budget ({budget_bytes} bytes) cannot hold one cache page "
            f"({page_bytes} bytes)"
        )
    return capacity


def cache_staging_capacity(
    cache: engine.decoder.Cache,
    chips: int,
    budget_bytes: int,
    *,
    max_pages: int | None = None,
) -> int:
    """Fit a bounded number of engine pages into a pinned-memory budget."""
    page_bytes = cache_staging_page_bytes(cache, chips)
    if max_pages is not None and (type(max_pages) is not int or max_pages <= 0):
        raise ValueError("cache staging maximum page count must be positive")
    return bounded_staging_capacity(
        page_bytes,
        budget_bytes,
        max_pages=min(cache.blocks, max_pages) if max_pages is not None else cache.blocks,
    )


def cache_layer_offsets(cache: engine.decoder.Cache, chips: int) -> tuple[int, ...]:
    """Return each layer's byte offset in the engine's logical-group packed page."""
    _layout, layers, _groups = _cache_transfer_geometry(cache, chips)
    return tuple(layer.byte_offset for layer in layers)


def cache_layer_page_bytes(cache: engine.decoder.Cache, chips: int) -> tuple[int, ...]:
    """Return each layer's host-page size, including every chip's shard."""
    _layout, layers, _groups = _cache_transfer_geometry(cache, chips)
    return tuple(layer.page_bytes for layer in layers)


def cache_copier(cache: engine.decoder.Cache, chips: int) -> engine.Copier:
    """Build the engine copy queue using its complete logical-group layout."""
    layout, _layers, _groups = _cache_transfer_geometry(cache, chips)
    return engine.Copier(cache, layout=layout)


def _shutdown_copier_after_failure(copier: engine.Copier, operation_error: BaseException) -> None:
    try:
        copier.shutdown()
    except BaseException as cleanup_error:
        _host_region.retain_until_exit(copier)
        operation_error.add_note(f"cache Copier cleanup failed: {cleanup_error!r}")


@final
@dataclass(frozen=True, slots=True)
class HostStagingPages:
    """Indices held in the bounded host staging pool."""

    identifier: int
    indices: tuple[int, ...]
    _owner: object = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.identifier) is not int or self.identifier < 0:
            raise ValueError("cache staging reservation ID must be a nonnegative integer")
        if self._owner is None:
            raise ValueError("cache staging reservation requires its allocator")
        indices = tuple(self.indices)
        if (
            not indices
            or any(type(index) is not int or index < 0 for index in indices)
            or tuple(sorted(set(indices))) != indices
        ):
            raise ValueError("cache staging reservation indices must be sorted and unique")
        object.__setattr__(self, "indices", indices)


class _FreeRun(NamedTuple):
    start: int
    length: int


@final
class StagingPageAllocator:
    """Reserve bounded host-page IDs where framework scheduling runs."""

    def __init__(self, capacity_pages: int) -> None:
        if type(capacity_pages) is not int or capacity_pages <= 0:
            raise ValueError("cache staging requires at least one page")
        self._capacity_pages = capacity_pages
        self._owner = object()
        # Sorted, disjoint, nonadjacent free runs.
        self._free_runs: list[_FreeRun] = [_FreeRun(0, capacity_pages)]
        self._reservations: dict[int, tuple[int, ...]] = {}
        self._next_identifier = 0
        self._lock = threading.Lock()

    @property
    def capacity_pages(self) -> int:
        """The fixed number of pages managed by this allocator."""
        return self._capacity_pages

    def try_acquire(self, page_count: int) -> HostStagingPages | None:
        """Reserve sorted page IDs, or return ``None`` when total free capacity is insufficient."""
        if type(page_count) is not int or page_count <= 0:
            raise ValueError("cache staging pages require at least one page")
        if page_count > self.capacity_pages:
            return None
        with self._lock:
            first_fit = None
            exact_fit = None
            for index, run in enumerate(self._free_runs):
                if run.length == page_count:
                    exact_fit = index
                    break
                if first_fit is None and run.length > page_count:
                    first_fit = index
            free_index = exact_fit if exact_fit is not None else first_fit
            if free_index is not None:
                start, length = self._free_runs[free_index]
                pages = tuple(range(start, start + page_count))
                if length == page_count:
                    del self._free_runs[free_index]
                else:
                    self._free_runs[free_index] = _FreeRun(start + page_count, length - page_count)
            else:
                if sum(run.length for run in self._free_runs) < page_count:
                    return None
                selected: list[int] = []
                remaining_runs: list[_FreeRun] = []
                for index, (start, length) in enumerate(self._free_runs):
                    take = min(length, page_count - len(selected))
                    selected.extend(range(start, start + take))
                    if take < length:
                        remaining_runs.append(_FreeRun(start + take, length - take))
                    if len(selected) == page_count:
                        remaining_runs.extend(self._free_runs[index + 1 :])
                        break
                pages = tuple(selected)
                self._free_runs = remaining_runs
            identifier = self._next_identifier
            self._next_identifier += 1
            self._reservations[identifier] = pages
            return HostStagingPages(identifier, pages, self._owner)

    def reserve(self, pages: Sequence[int]) -> HostStagingPages:
        """Reserve exact page IDs supplied by a separate scheduler."""
        if any(type(page) is not int for page in pages):
            raise ValueError("cache staging page IDs must be integers")
        requested = tuple(sorted(pages))
        if not requested:
            raise ValueError("cache staging pages require at least one page")
        if len(set(requested)) != len(requested):
            raise ValueError("cache staging cannot reserve a page more than once")
        if requested[0] < 0 or requested[-1] >= self.capacity_pages:
            raise ValueError("cache staging page index is out of range")

        with self._lock:
            requested_index = 0
            free_runs: list[_FreeRun] = []
            for run in self._free_runs:
                cursor = run.start
                end = run.start + run.length
                while requested_index < len(requested) and requested[requested_index] < end:
                    page = requested[requested_index]
                    if page < cursor:
                        raise ValueError("cache staging pages are already reserved")
                    if cursor < page:
                        free_runs.append(_FreeRun(cursor, page - cursor))
                    cursor = page + 1
                    requested_index += 1
                if cursor < end:
                    free_runs.append(_FreeRun(cursor, end - cursor))
            if requested_index < len(requested):
                raise ValueError("cache staging pages are already reserved")
            self._free_runs = free_runs
            identifier = self._next_identifier
            self._next_identifier += 1
            self._reservations[identifier] = requested
            return HostStagingPages(identifier, requested, self._owner)

    def release(self, reservation: HostStagingPages) -> None:
        """Return a page reservation's IDs exactly once."""
        with self._lock:
            pages = self._require_locked(reservation)
            del self._reservations[reservation.identifier]
            self._return_pages(pages)

    def require(self, reservation: HostStagingPages) -> tuple[int, ...]:
        """Validate and return the IDs of an active page reservation."""
        with self._lock:
            return self._require_locked(reservation)

    def has_active_reservations(self) -> bool:
        """Whether any staging pages are still reserved by a transfer caller."""
        with self._lock:
            return bool(self._reservations)

    def _require_locked(self, reservation: HostStagingPages) -> tuple[int, ...]:
        if reservation._owner is not self._owner:
            raise ValueError("cache staging page reservation belongs to another pool")
        pages = self._reservations.get(reservation.identifier)
        if pages is None or pages != reservation.indices:
            raise ValueError("cache staging page reservation is no longer active")
        return pages

    def _return_pages(self, pages: tuple[int, ...]) -> None:
        returned_runs: list[_FreeRun] = []
        run_start = pages[0]
        run_end = run_start + 1
        for page in pages[1:]:
            if page == run_end:
                run_end += 1
                continue
            returned_runs.append(_FreeRun(run_start, run_end - run_start))
            run_start = page
            run_end = page + 1
        returned_runs.append(_FreeRun(run_start, run_end - run_start))

        existing_index = 0
        returned_index = 0
        merged: list[_FreeRun] = []
        while existing_index < len(self._free_runs) or returned_index < len(returned_runs):
            if returned_index == len(returned_runs) or (
                existing_index < len(self._free_runs)
                and self._free_runs[existing_index].start < returned_runs[returned_index].start
            ):
                run = self._free_runs[existing_index]
                existing_index += 1
            else:
                run = returned_runs[returned_index]
                returned_index += 1

            if merged and merged[-1].start + merged[-1].length > run.start:
                raise RuntimeError("cache staging free runs overlap")
            if merged and merged[-1].start + merged[-1].length == run.start:
                previous = merged[-1]
                merged[-1] = _FreeRun(previous.start, previous.length + run.length)
            else:
                merged.append(run)
        self._free_runs = merged


@final
class HostStaging:
    """Manage reservations and transfer state for one bounded host buffer pool.

    HostBufferPool owns pinned bytes and DMA gates. Standalone HostStaging owns its Copier; use
    HostStagingGroup when several staging pools share one cache-generation Copier.
    """

    def __init__(
        self,
        cache: engine.decoder.Cache,
        chips: int,
        capacity_pages: int,
    ) -> None:
        self._initialize(cache, chips, capacity_pages, copier=None)

    @classmethod
    def _with_copier(
        cls,
        cache: engine.decoder.Cache,
        chips: int,
        capacity_pages: int,
        copier: engine.Copier,
    ) -> HostStaging:
        """Bind another pool to a caller-owned Copier with shared device-page gates."""
        staging = cls.__new__(cls)
        staging._initialize(cache, chips, capacity_pages, copier=copier)
        return staging

    def _initialize(
        self,
        cache: engine.decoder.Cache,
        chips: int,
        capacity_pages: int,
        *,
        copier: engine.Copier | None,
    ) -> None:
        if type(chips) is not int or chips <= 0:
            raise ValueError("cache staging requires at least one chip")
        if type(capacity_pages) is not int or capacity_pages <= 0:
            raise ValueError("cache staging requires at least one page")
        transfer_layout, layer_layouts, logical_groups = _cache_transfer_geometry(cache, chips)
        if transfer_layout.buffer_bytes > engine.HostBufferPool.MAX_PACKED_ALLOCATION_BYTES:
            raise ValueError("one cache staging page exceeds the HostBufferPool allocation limit")
        self._cache: engine.decoder.Cache | None = cache
        self._blocks = cache.blocks
        self._chips = chips
        self._page_bytes = tuple(layer.page_bytes // chips for layer in layer_layouts)
        self._logical_groups = logical_groups
        self._layout = HostStagingLayout(
            page_bytes=transfer_layout.buffer_bytes,
            capacity_pages=capacity_pages,
            layers=layer_layouts,
        )
        active_copier = copier if copier is not None else cache_copier(cache, chips)
        self._owns_copier = copier is None
        self._copier: engine.Copier | None = active_copier
        try:
            self._host_pool = engine.HostBufferPool(
                transfer_layout.buffer_bytes,
                capacity_pages,
                max_packed_allocation_bytes=engine.HostBufferPool.MAX_PACKED_ALLOCATION_BYTES,
            )
        except BaseException as operation_error:
            if self._owns_copier:
                _shutdown_copier_after_failure(active_copier, operation_error)
            raise

        self._page_allocator = StagingPageAllocator(capacity_pages)
        self._copying: set[int] = set()
        self._transport_access: dict[int, tuple[memoryview, ...]] = {}
        self._lock = threading.Lock()
        self._pages_available = threading.Condition(self._lock)
        self._cache_releasing = False

    @property
    def layout(self) -> HostStagingLayout:
        """The stable page-major layout for transport tensor views."""
        return self._layout

    def _matches_group(self, cache: engine.decoder.Cache, copier: engine.Copier) -> bool:
        """Whether this pool aliases the given cache generation and Copier."""
        with self._lock:
            return self._cache is cache and self._copier is copier

    def try_acquire(self, page_count: int) -> HostStagingPages | None:
        """Reserve pages, or return `None` while full or detached from the engine cache."""
        with self._lock:
            if self._cache is None or self._cache_releasing:
                return None
            return self._page_allocator.try_acquire(page_count)

    def acquire(self, page_count: int, *, timeout: float) -> HostStagingPages | None:
        """Wait up to ``timeout`` seconds for a bounded set of reusable pages."""
        if (
            type(page_count) is not int
            or page_count <= 0
            or page_count > self._layout.capacity_pages
        ):
            raise ValueError("cache staging acquisition exceeds its page capacity")
        if not isfinite(timeout) or timeout < 0:
            raise ValueError("cache staging acquisition timeout must be finite and nonnegative")

        deadline = monotonic() + timeout
        with self._pages_available:
            while True:
                if self._cache is None or self._cache_releasing:
                    raise RuntimeError(
                        "cannot acquire staging pages while the engine cache is released"
                    )
                pages = self._page_allocator.try_acquire(page_count)
                if pages is not None:
                    return pages
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return None
                self._pages_available.wait(remaining)

    def reserve_pages(self, pages: Sequence[int]) -> HostStagingPages:
        """Reserve exact page IDs supplied by a framework scheduler."""
        with self._lock:
            if self._cache is None or self._cache_releasing:
                raise RuntimeError("cannot reserve pages while the engine cache is released")
            return self._page_allocator.reserve(pages)

    def regions(self) -> tuple[tuple[int, int], ...]:
        """Return the pinned allocations used by this staging pool, in logical order."""
        with self._lock:
            if self._cache is None or self._cache_releasing:
                raise RuntimeError("cannot borrow host memory while the engine cache is releasing")
            host_pool = self._host_pool
        return tuple(host_pool.regions())

    def release_engine_cache(self, cache: engine.decoder.Cache) -> None:
        """Drain and drop Copier's HBM aliases before vLLM releases its cache."""
        with self._lock:
            if not self._owns_copier:
                raise RuntimeError("shared Copier lifecycle belongs to its owner")
            if self._cache is None:
                return
            self._require_cache(cache)
            if (
                self._page_allocator.has_active_reservations()
                or self._copying
                or self._transport_access
            ):
                raise RuntimeError(
                    "cannot release engine cache while staging pages, copies, or network "
                    "transfers remain active"
                )
            copier = self._copier
            if copier is None:
                raise RuntimeError("bounded staging cache has no Copier")
            self._cache_releasing = True
            self._pages_available.notify_all()

        try:
            copier.shutdown()
        finally:
            with self._lock:
                if self._copier is copier:
                    self._cache = None
                    self._copier = None
                self._cache_releasing = False
                self._pages_available.notify_all()

    def restore_engine_cache(self, cache: engine.decoder.Cache) -> None:
        """Bind a replacement engine cache to the existing registered host buffer."""
        with self._lock:
            if not self._owns_copier:
                raise RuntimeError("shared Copier lifecycle belongs to its owner")
            if self._cache is cache:
                return
            if self._cache is not None or self._cache_releasing:
                raise RuntimeError("bounded staging must release its old cache before rebinding")
            copier = self._new_copier(cache)
            self._copier = copier
            self._cache = cache
            self._pages_available.notify_all()

    def _begin_shared_copier_release(
        self, cache: engine.decoder.Cache, copier: engine.Copier
    ) -> None:
        """Block new pages and copies before the shared Copier is shut down."""
        with self._lock:
            if self._owns_copier:
                raise RuntimeError("bounded staging owns its Copier")
            self._require_cache(cache)
            if self._copier is not copier:
                raise ValueError("current Copier differs from bounded staging Copier")
            if self._cache_releasing:
                raise RuntimeError("bounded staging cache is already releasing")
            if (
                self._page_allocator.has_active_reservations()
                or self._copying
                or self._transport_access
            ):
                raise RuntimeError(
                    "cannot detach cache while staging pages, copies, or network "
                    "transfers remain active"
                )
            self._cache_releasing = True
            self._pages_available.notify_all()

    def _cancel_shared_copier_release(self) -> None:
        """Allow work again when another pool prevents shared shutdown from starting."""
        with self._lock:
            self._cache_releasing = False
            self._pages_available.notify_all()

    def _finish_shared_copier_release(
        self, cache: engine.decoder.Cache, copier: engine.Copier
    ) -> None:
        """Drop this pool's aliases after its shared Copier has shut down."""
        with self._lock:
            self._require_cache(cache)
            if self._copier is not copier or not self._cache_releasing:
                raise RuntimeError("bounded staging was not prepared for Copier release")
            self._cache = None
            self._copier = None
            self._cache_releasing = False
            self._pages_available.notify_all()

    def _restore_shared_copier(self, cache: engine.decoder.Cache, copier: engine.Copier) -> None:
        """Bind this pool's persistent allocation to a replacement shared Copier."""
        with self._lock:
            if self._owns_copier:
                raise RuntimeError("bounded staging owns its Copier")
            if self._cache is not None or self._cache_releasing:
                raise RuntimeError("bounded staging must detach its old Copier before rebinding")
            self._validate_cache_geometry(cache)
            self._copier = copier
            self._cache = cache
            self._pages_available.notify_all()

    def _new_copier(self, cache: engine.decoder.Cache) -> engine.Copier:
        self._validate_cache_geometry(cache)
        copier = cache_copier(cache, self._chips)
        return copier

    def _validate_cache_geometry(self, cache: engine.decoder.Cache) -> None:
        _layout, layers, logical_groups = _cache_transfer_geometry(cache, self._chips)
        page_bytes = tuple(layer.page_bytes // self._chips for layer in layers)
        if (
            cache.blocks != self._blocks
            or page_bytes != self._page_bytes
            or logical_groups != self._logical_groups
        ):
            raise ValueError("new engine cache does not match bounded staging geometry")
        if layers != self._layout.layers:
            raise ValueError("new engine cache layer offsets differ from registered staging")

    def _require_cache(self, cache: engine.decoder.Cache) -> None:
        if self._cache is None:
            raise RuntimeError("bounded staging has no engine cache; restore it before transfer")
        if cache is not self._cache:
            raise ValueError("current engine cache differs from bounded staging cache")
        # Engine Cache is frozen; identity preserves the geometry validated at creation/rebind.

    def release(self, reservation: HostStagingPages) -> None:
        """Return a completed transfer's pages to the pool exactly once."""
        with self._lock:
            self._page_allocator.require(reservation)
            if reservation.identifier in self._copying:
                raise RuntimeError("cannot release cache staging pages during an engine copy")
            if reservation.identifier in self._transport_access:
                raise RuntimeError("cannot release cache staging pages during a network transfer")
            self._page_allocator.release(reservation)
            self._pages_available.notify_all()

    def begin_transport(self, reservation: HostStagingPages) -> tuple[int, ...]:
        """Hold reserved buffers for transport and return their addresses in reservation order."""
        with self._lock:
            if self._cache is None or self._cache_releasing:
                raise RuntimeError("cannot begin transport while the engine cache is released")
            pages = self._page_allocator.require(reservation)
            if reservation.identifier in self._copying:
                raise RuntimeError("cannot start a network transfer during an engine copy")
            if reservation.identifier in self._transport_access:
                raise RuntimeError("cache staging reservation already has a network transfer")
            access = tuple(self._host_pool.buffer(page).access() for page in pages)
            addresses = tuple(ctypes.addressof(ctypes.c_ubyte.from_buffer(view)) for view in access)
            self._transport_access[reservation.identifier] = access
            return addresses

    def complete_transport(self, reservation: HostStagingPages) -> None:
        """Mark a transport complete so its pages can be copied or released."""
        with self._lock:
            self._page_allocator.require(reservation)
            if reservation.identifier not in self._transport_access:
                raise RuntimeError("cache staging reservation has no network transfer in flight")
            self._transport_access.pop(reservation.identifier)

    def copy_pages(
        self,
        cache: engine.decoder.Cache,
        pages_by_layer: Mapping[int, LayerPageRoutes],
        reservation: HostStagingPages,
        *,
        to_host: bool,
    ) -> HostStagingCopy:
        """Submit a page copy; wait before reusing or releasing its page reservation."""
        with self._lock:
            if self._cache_releasing:
                raise RuntimeError("cannot copy while the engine cache is being released")
            self._require_cache(cache)
            reserved_pages = set(self._page_allocator.require(reservation))
            if reservation.identifier in self._copying:
                raise RuntimeError("cache staging reservation already has an engine copy in flight")
            if reservation.identifier in self._transport_access:
                raise RuntimeError("cannot copy cache staging pages during a network transfer")
            copier = self._copier
            host_pool = self._host_pool
            if copier is None:
                raise RuntimeError("bounded staging has no active Copier")
            routes_by_page: dict[int, list[tuple[int, int]]] = {}
            if any(
                type(index) is not int or not 0 <= index < len(self._page_bytes)
                for index in pages_by_layer
            ):
                raise ValueError("cache staging names an unknown layer")

            for group_index, layers in enumerate(self._logical_groups):
                layer_routes = [pages_by_layer.get(index) for index in layers]
                if all(routes is None for routes in layer_routes):
                    continue
                if any(routes is None for routes in layer_routes):
                    raise ValueError("cache staging routes must cover a complete logical group")
                first_routes = layer_routes[0]
                assert first_routes is not None
                device_pages = first_routes.device_pages
                host_pages = first_routes.host_pages
                if any(
                    routes.device_pages != device_pages or routes.host_pages != host_pages
                    for routes in layer_routes[1:]
                    if routes is not None
                ):
                    raise ValueError(
                        "layers in one logical cache group must use identical page routes"
                    )
                for device_page, host_page in zip(device_pages, host_pages, strict=True):
                    if host_page not in reserved_pages:
                        raise ValueError("cache staging routes use an unreserved page")
                    if not 0 <= device_page < self._blocks:
                        raise ValueError("engine cache page index is out of range")
                    page_routes = routes_by_page.setdefault(host_page, [])
                    if any(existing_group == group_index for existing_group, _ in page_routes):
                        raise ValueError(
                            "cache staging routes repeat a logical group in one host page"
                        )
                    page_routes.append((group_index, device_page))
            copy_routes = [(page, routes_by_page[page]) for page in sorted(routes_by_page)]
            if not copy_routes:
                return HostStagingCopy.completed(self)
            self._copying.add(reservation.identifier)
        try:
            transfer = (
                copier.copy_out(copy_routes, host_pool)
                if to_host
                else copier.copy_in(copy_routes, host_pool)
            )
        except BaseException:
            self._finish_copy(reservation.identifier)
            raise
        return HostStagingCopy(self, reservation.identifier, transfer)

    def _finish_copy(self, identifier: int) -> None:
        with self._lock:
            self._copying.discard(identifier)


@final
class HostStagingGroup:
    """Share one cache-generation Copier across HostStaging pools and own its teardown."""

    def __init__(self, cache: engine.decoder.Cache, chips: int) -> None:
        if type(chips) is not int or chips <= 0:
            raise ValueError("cache staging requires at least one chip")
        self._cache: engine.decoder.Cache | None = cache
        self._chips = chips
        self._copier: engine.Copier | None = cache_copier(cache, chips)
        self._pools: list[HostStaging] = []
        self._closed = False
        self._lock = threading.Lock()

    @property
    def cache(self) -> engine.decoder.Cache | None:
        """The engine cache generation served while this group is open."""
        with self._lock:
            return self._cache

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def attach(self, staging: HostStaging | None, capacity_pages: int) -> HostStaging:
        """Create a pool or attach its persistent allocation to this cache generation."""
        with self._lock:
            if self._closed:
                raise RuntimeError("cache staging group is closed")
            cache = self._cache
            copier = self._copier
            if cache is None or copier is None:
                raise RuntimeError("open cache staging group has no active Copier")
            if type(capacity_pages) is not int or capacity_pages <= 0:
                raise ValueError("cache staging requires at least one page")
            if staging is None:
                staging = HostStaging._with_copier(cache, self._chips, capacity_pages, copier)
            elif staging.layout.capacity_pages != capacity_pages:
                raise ValueError("staging capacity differs from its registered allocation")
            else:
                for pool in self._pools:
                    if pool is staging:
                        if not staging._matches_group(cache, copier):
                            raise RuntimeError("staging pool no longer belongs to this group")
                        return staging
                staging._restore_shared_copier(cache, copier)
            self._pools.append(staging)
            return staging

    def close(self) -> None:
        """Drain the Copier and detach pools before release; reject active pages or transfers."""
        with self._lock:
            if self._closed:
                return
            cache = self._cache
            copier = self._copier
            if cache is None or copier is None:
                raise RuntimeError("open cache staging group has no active Copier")
            prepared: list[HostStaging] = []
            try:
                for staging in self._pools:
                    staging._begin_shared_copier_release(cache, copier)
                    prepared.append(staging)
            except BaseException:
                for staging in reversed(prepared):
                    staging._cancel_shared_copier_release()
                raise

            errors: list[BaseException] = []
            try:
                copier.shutdown()
            except BaseException as error:
                errors.append(error)
            for staging in prepared:
                try:
                    staging._finish_shared_copier_release(cache, copier)
                except BaseException as error:
                    errors.append(error)
            self._closed = True
            self._pools.clear()
            self._cache = None
            self._copier = None
            if errors:
                if len(errors) == 1:
                    raise errors[0]
                raise BaseExceptionGroup("cache staging teardown failed", errors)


@final
class HostStagingCopy:
    """Completion handle that keeps a page reservation busy through asynchronous DMA."""

    def __init__(
        self,
        staging: HostStaging,
        identifier: int | None,
        transfer: PendingTransfer | None,
    ) -> None:
        if (identifier is None) != (transfer is None):
            raise ValueError("cache staging copy needs both a reservation ID and transfer")
        if identifier is not None and (type(identifier) is not int or identifier < 0):
            raise ValueError("cache staging copy reservation ID must be nonnegative")
        self._staging = staging
        self._identifier = identifier
        self._transfer = transfer
        self._wait_lock = threading.Lock()
        self._finished = transfer is None

    @classmethod
    def completed(cls, staging: HostStaging) -> HostStagingCopy:
        return cls(staging, None, None)

    def done(self) -> bool:
        transfer = self._transfer
        return True if transfer is None else transfer.done()

    def wait(self) -> None:
        with self._wait_lock:
            if self._finished:
                return
            try:
                assert self._transfer is not None
                self._transfer.wait()
            finally:
                self._finished = True
                if self._identifier is not None:
                    self._staging._finish_copy(self._identifier)
