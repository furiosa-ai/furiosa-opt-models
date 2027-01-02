"""Framework-owned page leases over native pinned storage and batched cache copies."""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from threading import Lock
from typing import final
from weakref import ReferenceType, ref

from furiosa_opt_models import Device, decoder

from ..cache_transfer import PageCopies, PageLayout, PagePool, PageRoutes, PageTransfer


@dataclass(frozen=True, slots=True)
class PageLease:
    """A set of host pages reserved by one framework request or staging ring."""

    identifier: int
    pages: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LayerPageRoutes:
    """Device cache entries paired with their host staging page IDs."""

    device_pages: tuple[int, ...]
    host_pages: tuple[int, ...]

    def __init__(self, device_pages: Sequence[int], host_pages: Sequence[int]) -> None:
        device_pages, host_pages = tuple(device_pages), tuple(host_pages)
        if len(device_pages) != len(host_pages):
            raise ValueError("device and host page routes must have equal lengths")
        if any(type(page) is not int or page < 0 for page in (*device_pages, *host_pages)):
            raise ValueError("page IDs must be nonnegative integers")
        object.__setattr__(self, "device_pages", device_pages)
        object.__setattr__(self, "host_pages", host_pages)


class TransferKind(Enum):
    """The one active operation that keeps a staging lease from being released."""

    COPY = 1
    TRANSPORT = 2


@final
class PageLeasePool:
    """Track framework leases independently of local DMA and transport implementations."""

    def __init__(self, capacity: int) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("staging capacity must contain at least one page")
        self.capacity: int = capacity
        self._free: set[int] = set(range(capacity))
        self._free_heap = list(range(capacity))
        heapq.heapify(self._free_heap)
        self._active: dict[int, PageLease] = {}
        self._transfers: dict[int, TransferKind] = {}
        self._next: int = 0
        self._lock: Lock = Lock()
        self._accepting: bool = True

    @property
    def capacity_pages(self) -> int:
        return self.capacity

    def try_acquire(self, count: int) -> PageLease | None:
        if type(count) is not int or count <= 0:
            raise ValueError("staging leases need a positive page count")
        with self._lock:
            if not self._accepting:
                raise RuntimeError("staging page admission is closed")
            if count > len(self._free):
                return None
            pages: list[int] = []
            while len(pages) < count:
                page = heapq.heappop(self._free_heap)
                if page in self._free:
                    self._free.remove(page)
                    pages.append(page)
            return self._reserve_locked(tuple(pages))

    def reserve(self, pages: Sequence[int]) -> PageLease:
        pages = tuple(pages)
        if not pages or any(type(page) is not int or page < 0 for page in pages):
            raise ValueError("staging leases need nonnegative page IDs")
        if len(set(pages)) != len(pages) or any(page >= self.capacity for page in pages):
            raise ValueError("staging lease pages must be unique and inside the pool")
        with self._lock:
            if not self._accepting:
                raise RuntimeError("staging page admission is closed")
            if not set(pages) <= self._free:
                raise ValueError("staging lease includes a page already in use")
            return self._reserve_locked(tuple(sorted(pages)))

    def release(self, lease: PageLease) -> None:
        with self._lock:
            pages = self._require_locked(lease)
            if lease.identifier in self._transfers:
                raise RuntimeError("cannot release staging pages while a transfer is active")
            del self._active[lease.identifier]
            self._free.update(pages)
            for page in pages:
                heapq.heappush(self._free_heap, page)
            if len(self._free_heap) > 2 * self.capacity:
                self._free_heap = list(self._free)
                heapq.heapify(self._free_heap)

    def begin(self, lease: PageLease, kind: TransferKind) -> tuple[int, ...]:
        with self._lock:
            pages = self._require_locked(lease)
            if lease.identifier in self._transfers:
                raise RuntimeError("staging lease already has an active transfer")
            self._transfers[lease.identifier] = kind
            return pages

    def finish(self, lease: PageLease, kind: TransferKind) -> None:
        with self._lock:
            self._require_locked(lease)
            if self._transfers.get(lease.identifier) is not kind:
                raise RuntimeError("staging lease has no matching active transfer")
            del self._transfers[lease.identifier]

    def idle(self) -> bool:
        with self._lock:
            return not self._active

    def pause_if_idle(self) -> bool:
        """Close admission atomically when no transfer owns staging pages."""
        with self._lock:
            if self._active:
                return False
            self._accepting = False
            return True

    def resume(self) -> None:
        """Reopen admission after the cache generation has a valid copy binding."""
        with self._lock:
            self._accepting = True

    def _reserve_locked(self, pages: tuple[int, ...]) -> PageLease:
        self._free.difference_update(pages)
        identifier = self._next
        self._next += 1
        lease = PageLease(identifier, pages)
        self._active[identifier] = lease
        return lease

    def _require_locked(self, lease: PageLease) -> tuple[int, ...]:
        if self._active.get(lease.identifier) is not lease:
            raise ValueError("staging lease is not active in this pool")
        return lease.pages


@final
class PageStaging:
    """A pinned host-page allocation and its local HBM-to-host page-copy bridge."""

    def __init__(
        self,
        caches: Iterable[decoder.Cache],
        device: Device,
        capacity_pages: int,
        *,
        host: PagePool | None = None,
        layout: PageLayout | None = None,
        copies: PageCopies | None = None,
    ) -> None:
        caches = tuple(caches)
        if not caches:
            raise ValueError("staging requires at least one cache")
        if type(capacity_pages) is not int or capacity_pages <= 0:
            raise ValueError("staging capacity must contain at least one page")
        self.device: Device = device
        allocated_layout = layout or PageLayout.of(caches, len(device.placement.chips))
        self.layout: PageLayout = PageLayout.from_specs(
            [cache.spec for cache in caches],
            [cache.count for cache in caches],
            len(device.placement.chips),
        )
        if self.layout.fingerprint != allocated_layout.fingerprint:
            raise ValueError("staging layout differs from its allocated cache pages")
        self.host: PagePool = host or PagePool(self.layout.buffer_bytes, capacity_pages)
        if len(self.host) != capacity_pages or self.host.buffer_bytes != self.layout.buffer_bytes:
            raise ValueError("host pool geometry differs from the cache page layout")
        self._region: tuple[ReferenceType[PagePool], tuple[int, int]] | None = None
        self._owns_copies: bool = copies is None
        self._binding: _CacheCopyBinding | None = _CacheCopyBinding(
            caches,
            copies or PageCopies(caches, device, layout=self.layout),
        )

    @property
    def caches(self) -> tuple[decoder.Cache, ...]:
        return self._binding.caches if self._binding is not None else ()

    @property
    def copies(self) -> PageCopies | None:
        return self._binding.copies if self._binding is not None else None

    @property
    def capacity_pages(self) -> int:
        return len(self.host)

    @property
    def page_bytes(self) -> int:
        return self.layout.buffer_bytes

    def regions(self) -> tuple[tuple[int, int], ...]:
        return tuple(self.host.regions())

    def region(self) -> tuple[int, int]:
        """Return the complete contiguous allocation described by native per-page regions."""
        host = self.host
        cached = self._region
        if cached is not None and cached[0]() is host:
            return cached[1]
        regions = tuple(host.regions())
        if len(regions) != self.capacity_pages:
            raise RuntimeError("native page pool did not expose every allocated page")
        base, first_size = regions[0]
        if first_size != self.page_bytes:
            raise RuntimeError("native page pool exposed an unexpected page size")
        for page, (address, size) in enumerate(regions):
            if size != self.page_bytes or address != base + page * self.page_bytes:
                raise RuntimeError("native page pool pages are not one adjacent allocation")
        region = (base, self.capacity_pages * self.page_bytes)
        self._region = (ref(host), region)
        return region

    def copy_pages(
        self,
        routes_by_layer: Mapping[int, LayerPageRoutes],
        *,
        to_host: bool,
    ) -> PageTransfer:
        binding = self._binding
        if binding is None:
            raise RuntimeError("cache staging is released")
        host_routes: dict[int, list[tuple[int, int]]] = {}
        for group, cache in enumerate(binding.caches):
            routes = [routes_by_layer.get(layer) for layer in cache.spec.layers]
            if all(route is None for route in routes):
                continue
            if any(route is None for route in routes):
                raise ValueError("staging routes must cover every layer in a cache group")
            first = routes[0]
            assert first is not None
            if any(route != first for route in routes[1:]):
                raise ValueError("layers in one cache group must use identical page routes")
            for device_page, host_page in zip(first.device_pages, first.host_pages, strict=True):
                if host_page >= self.capacity_pages:
                    raise ValueError("staging copy uses a page outside the pool")
                if device_page >= cache.count:
                    raise ValueError("staging copy names a page outside the cache")
                host_routes.setdefault(host_page, []).append((group, device_page))
        if not host_routes:
            raise ValueError("staging copy needs at least one cache page")
        pages: PageRoutes = [(page, entries) for page, entries in sorted(host_routes.items())]
        operation = binding.copies.copy_out if to_host else binding.copies.copy_in
        return operation(pages, self.host)

    def release_caches(self, caches: Iterable[decoder.Cache]) -> None:
        """Drop cache bindings while retaining the registered host page allocation."""
        if not self._owns_copies:
            raise RuntimeError("shared cache staging is released by its staging group")
        binding = self._binding
        caches = tuple(caches)
        if binding is None or tuple(map(id, caches)) != tuple(map(id, binding.caches)):
            raise ValueError("cache staging release names a different cache generation")
        binding.copies.shutdown()
        self._binding = None

    def restore_caches(self, caches: Iterable[decoder.Cache]) -> None:
        """Bind a newly allocated cache generation to the existing host pages."""
        caches = tuple(caches)
        if self._binding is not None:
            raise RuntimeError("cache staging is already attached")
        if not caches:
            raise ValueError("cache staging needs at least one cache")
        layout = PageLayout.of(caches, len(self.device.placement.chips))
        if layout.fingerprint != self.layout.fingerprint:
            raise ValueError("replacement cache differs from the registered page layout")
        self._binding = _CacheCopyBinding(
            caches, PageCopies(caches, self.device, layout=self.layout)
        )


@dataclass(frozen=True, slots=True)
class _CacheCopyBinding:
    caches: tuple[decoder.Cache, ...]
    copies: PageCopies


@final
class PageStagingGroup:
    """Share native cache-copy bindings across rings of the same cache generation."""

    def __init__(self, caches: Iterable[decoder.Cache], device: Device) -> None:
        self.caches: tuple[decoder.Cache, ...] = tuple(caches)
        if not self.caches:
            raise ValueError("staging group requires at least one cache")
        self.device: Device = device
        self.layout: PageLayout = PageLayout.of(self.caches, len(device.placement.chips))
        self.copies: PageCopies = PageCopies(self.caches, device, layout=self.layout)
        self.closed: bool = False

    def attach(
        self, existing: PageStaging | None, capacity_pages: int, host: PagePool | None = None
    ) -> PageStaging:
        if self.closed:
            raise RuntimeError("cache staging group is closed")
        if existing is not None:
            if existing.layout.fingerprint != self.layout.fingerprint:
                raise ValueError("replacement cache differs from the registered page layout")
            host = existing.host
        if host is not None and len(host) != capacity_pages:
            raise ValueError("host staging capacity differs from its page count")
        staging = PageStaging(
            self.caches,
            self.device,
            capacity_pages,
            host=host,
            layout=self.layout,
            copies=self.copies,
        )
        return staging

    def close(self) -> None:
        if self.closed:
            return
        self.copies.shutdown()
        self.closed = True
