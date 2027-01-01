"""Framework-owned page leases over native pinned storage and batched cache copies."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import final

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


@final
class PageLeasePool:
    """Track framework leases independently of local DMA and transport implementations."""

    def __init__(self, capacity: int) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("staging capacity must contain at least one page")
        self.capacity: int = capacity
        self._free: set[int] = set(range(capacity))
        self._active: dict[int, PageLease] = {}
        self._copying: set[int] = set()
        self._transport: set[int] = set()
        self._next: int = 0
        self._lock: Lock = Lock()

    @property
    def capacity_pages(self) -> int:
        return self.capacity

    def try_acquire(self, count: int) -> PageLease | None:
        if type(count) is not int or count <= 0:
            raise ValueError("staging leases need a positive page count")
        with self._lock:
            if count > len(self._free):
                return None
            return self._reserve_locked(tuple(sorted(self._free)[:count]))

    def reserve(self, pages: Sequence[int]) -> PageLease:
        pages = tuple(pages)
        if not pages or any(type(page) is not int or page < 0 for page in pages):
            raise ValueError("staging leases need nonnegative page IDs")
        if len(set(pages)) != len(pages) or any(page >= self.capacity for page in pages):
            raise ValueError("staging lease pages must be unique and inside the pool")
        with self._lock:
            if not set(pages) <= self._free:
                raise ValueError("staging lease includes a page already in use")
            return self._reserve_locked(tuple(sorted(pages)))

    def release(self, lease: PageLease) -> None:
        with self._lock:
            pages = self._require_locked(lease)
            if lease.identifier in self._copying or lease.identifier in self._transport:
                raise RuntimeError("cannot release staging pages while a transfer is active")
            del self._active[lease.identifier]
            self._free.update(pages)

    def begin(self, lease: PageLease, *, transport: bool) -> tuple[int, ...]:
        with self._lock:
            pages = self._require_locked(lease)
            current = self._transport if transport else self._copying
            other = self._copying if transport else self._transport
            if lease.identifier in current or lease.identifier in other:
                raise RuntimeError("staging lease already has an active transfer")
            current.add(lease.identifier)
            return pages

    def finish(self, lease: PageLease, *, transport: bool) -> None:
        with self._lock:
            self._require_locked(lease)
            active = self._transport if transport else self._copying
            if lease.identifier not in active:
                raise RuntimeError("staging lease has no matching active transfer")
            active.remove(lease.identifier)

    def idle(self) -> bool:
        with self._lock:
            return not self._active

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
        self.caches: tuple[decoder.Cache, ...] = tuple(caches)
        if not self.caches:
            raise ValueError("staging requires at least one cache")
        if type(capacity_pages) is not int or capacity_pages <= 0:
            raise ValueError("staging capacity must contain at least one page")
        self.device: Device = device
        allocated_layout = layout or PageLayout.of(self.caches, len(device.placement.chips))
        self.layout: PageLayout = PageLayout.from_specs(
            [cache.spec for cache in self.caches],
            [cache.count for cache in self.caches],
            len(device.placement.chips),
        )
        if self.layout.fingerprint != allocated_layout.fingerprint:
            raise ValueError("staging layout differs from its allocated cache pages")
        self.host: PagePool = host or PagePool(self.layout.buffer_bytes, capacity_pages)
        if len(self.host) != capacity_pages or self.host.buffer_bytes != self.layout.buffer_bytes:
            raise ValueError("host pool geometry differs from the cache page layout")
        self._owns_copies: bool = copies is None
        self.copies: PageCopies | None = copies or PageCopies(
            self.caches, device, layout=self.layout
        )

    @property
    def capacity_pages(self) -> int:
        return len(self.host)

    @property
    def page_bytes(self) -> int:
        return self.layout.buffer_bytes

    def regions(self) -> tuple[tuple[int, int], ...]:
        return tuple(self.host.regions())

    def copy_pages(
        self,
        routes_by_layer: dict[int, LayerPageRoutes],
        *,
        to_host: bool,
    ) -> PageTransfer:
        if not self.caches or self.copies is None:
            raise RuntimeError("cache staging is released")
        host_routes: dict[int, list[tuple[int, int]]] = {}
        for group, cache in enumerate(self.caches):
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
        operation = self.copies.copy_out if to_host else self.copies.copy_in
        return operation(pages, self.host)

    def release_caches(self, caches: Iterable[decoder.Cache]) -> None:
        """Drop cache bindings while retaining the registered host page allocation."""
        if not self._owns_copies:
            raise RuntimeError("shared cache staging is released by its staging group")
        caches = tuple(caches)
        if tuple(map(id, caches)) != tuple(map(id, self.caches)):
            raise ValueError("cache staging release names a different cache generation")
        if self.copies is not None:
            self.copies.shutdown()
            self.copies = None
        self.caches = ()

    def restore_caches(self, caches: Iterable[decoder.Cache]) -> None:
        """Bind a newly allocated cache generation to the existing host pages."""
        caches = tuple(caches)
        if self.caches or self.copies is not None:
            raise RuntimeError("cache staging is already attached")
        if not caches:
            raise ValueError("cache staging needs at least one cache")
        layout = PageLayout.of(caches, len(self.device.placement.chips))
        if layout.fingerprint != self.layout.fingerprint:
            raise ValueError("replacement cache differs from the registered page layout")
        copies = PageCopies(caches, self.device, layout=self.layout)
        self.caches = caches
        self.copies = copies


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
