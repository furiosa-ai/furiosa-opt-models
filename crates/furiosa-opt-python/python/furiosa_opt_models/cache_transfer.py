"""Completion and error handling for KV cache transfers submitted by serving adapters."""

from __future__ import annotations

import ctypes
import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Protocol, TypeAlias, TypeVar, cast

from typing_extensions import Buffer

import furiosa_opt_models as models


class PendingTransfer(Protocol):
    """The completion operations adapters need for a submitted host transfer."""

    def done(self) -> bool: ...

    def wait(self) -> None: ...


TransferT = TypeVar("TransferT", bound=PendingTransfer)
PageRoutes: TypeAlias = Sequence[tuple[int, Sequence[tuple[int, int]]]]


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


def _host_view(tensor: models.Tensor[models.host.Dram]) -> memoryview:
    # Native Tensor.__getbuffer__ is omitted from the generic generated stub. Restrict this
    # boundary to host tensors; memoryview still enforces the native export and ownership checks.
    return memoryview(cast(Buffer, tensor))


@dataclass(frozen=True)
class PageLayout:
    """Pack one entry of each selected cache, layer then chip, into a host page.

    A group is one of the model's cache specs. Byte offsets belong to this bridge; the model
    supplies the layer IDs and entry sizes, and the device supplies chip order.
    """

    caches: tuple[models.decoder.Cache, ...]
    layer_ranges: tuple[tuple[tuple[int, int], ...], ...]
    buffer_bytes: int
    chips: int

    @property
    def fingerprint(self) -> str:
        """Identify the byte meaning of this page independently of allocation addresses."""
        groups = []
        for cache, ranges in zip(self.caches, self.layer_ranges, strict=True):
            spec = cache.spec
            window = getattr(spec, "window", None)
            groups.append(
                {
                    "block_size": getattr(spec, "block_size", None),
                    "entry_bytes": spec.entry_bytes,
                    "window": type(window).__name__ if window is not None else None,
                    "window_width": getattr(window, "width", None),
                    "layers": list(zip(spec.layers, ranges, strict=True)),
                }
            )
        signature = {"format": 1, "chips": self.chips, "groups": groups}
        encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()[:24]

    @classmethod
    def of(cls, caches: Iterable[models.decoder.Cache], chips: int) -> PageLayout:
        caches = tuple(caches)
        if not caches or chips <= 0:
            raise ValueError("cache page transfers need caches and a positive chip count")
        if len({cache.count for cache in caches}) != 1:
            raise ValueError("cache page transfers need one entry count across groups")
        groups = []
        offset = 0
        for cache in caches:
            ranges = []
            seen: set[int] = set()
            for layer in cache.spec.layers:
                if layer in seen:
                    raise ValueError("one cache group repeats a model layer")
                seen.add(layer)
                size = cache.spec.entry_bytes * chips
                if size <= 0 or size % 8:
                    raise ValueError("cache pages need positive eight-byte-aligned entries")
                ranges.append((offset, size))
                offset += size
            if not ranges:
                raise ValueError("cache page groups cannot be empty")
            groups.append(tuple(ranges))
        return cls(caches, tuple(groups), offset, chips)


class PagePool:
    """A continuous host tensor, sliced into equal pages for framework storage I/O.

    Tensor exports and device copies use the native memory and transfer contracts. Storage
    operations serialize with new submissions because the native export guard covers the
    allocation, including slices. The pool does not create transfer workers or a runtime.
    """

    def __init__(self, buffer_bytes: int, buffer_count: int) -> None:
        if buffer_bytes <= 0 or buffer_count <= 0:
            raise ValueError("host pages need positive byte size and count")
        if buffer_bytes > 64 << 20:
            raise ValueError("each host page must be at most 64 MiB")
        self._buffer_bytes = buffer_bytes
        self._count = buffer_count
        self._guard = RLock()
        self._storage = models.Tensor.empty([buffer_bytes * buffer_count], "uint8")
        if not self._storage.is_pinned:
            raise RuntimeError("KV storage adapters require page-locked host memory")
        with _host_view(self._storage) as view:
            self._address = ctypes.addressof(ctypes.c_ubyte.from_buffer(view))
        self._regions: tuple[tuple[int, int], ...] | None = None

    @staticmethod
    def buffer_count_for_budget(buffer_bytes: int, budget_bytes: int) -> int:
        if buffer_bytes <= 0 or budget_bytes <= 0:
            raise ValueError("host page size and budget must be positive")
        return budget_bytes // buffer_bytes

    def __len__(self) -> int:
        return self._count

    @property
    def buffer_bytes(self) -> int:
        """The fixed byte size of every page in this allocation."""
        return self._buffer_bytes

    @staticmethod
    @contextmanager
    def access_pages(pages: Iterable[tuple[PagePool, int]]) -> Iterator[None]:
        """Acquire unique pages in allocation/page order, rolling back on failure."""
        selected = {(id(pool), page): (pool, page) for pool, page in pages}
        with ExitStack() as accesses:
            for pool, page in (selected[key] for key in sorted(selected)):
                accesses.enter_context(pool.buffer(page).access())
            yield

    def buffer(self, index: int) -> _Page:
        if not 0 <= index < self._count:
            raise ValueError("host page is outside the pool")
        start = index * self.buffer_bytes
        return _Page(self, self._storage[start : start + self.buffer_bytes])

    @contextmanager
    def storage_access(self) -> Iterator[None]:
        """Serialize native storage exports with new submissions across this allocation."""
        with self._guard:
            yield

    def regions(self) -> tuple[tuple[int, int], ...]:
        """Fixed page addresses, valid while this pool retains its allocation."""
        if self._regions is None:
            self._regions = tuple(
                (self._address + i * self.buffer_bytes, self.buffer_bytes)
                for i in range(self._count)
            )
        return self._regions


@dataclass(frozen=True)
class _Page:
    pool: PagePool
    tensor: models.Tensor[models.host.Dram]

    @contextmanager
    def access(self) -> Iterator[memoryview]:
        """Export page bytes only for the duration of a storage operation."""
        with self.pool.storage_access(), _host_view(self.tensor) as view:
            yield view


class PageTransfer:
    """Keep the native submitted transfer and its tensor owners until completion."""

    def __init__(self, copy: models.Submitted, owners: object) -> None:
        self._copy = copy
        self._owners: object | None = owners

    def done(self) -> bool:
        if self._copy.done():
            self._finish()
            return True
        return False

    def wait(self) -> None:
        try:
            self._copy.wait()
        finally:
            self._finish()

    def _finish(self) -> None:
        self._owners = None


class PageCopies:
    """Translate framework page routes into the native device's batched tensor copies.

    Routes are ``(host_page, [(group, device_entry), ...])``. A group indexes ``layout.caches``;
    ``layer_id`` selects a model layer. Native transfers order accesses to device and host
    memory. This bridge additionally refuses reuse of a page still owned by an earlier call.
    Native tensor copies already batch all routes. ``coalesce`` is accepted for adapter
    compatibility; vLLM groups step jobs before this call, while SGLang's submission is unchanged.
    """

    def __init__(
        self,
        caches: Iterable[models.decoder.Cache],
        device: models.Device,
        *,
        layout: PageLayout | None = None,
    ) -> None:
        caches = tuple(caches)
        chips = len(device.placement.chips)
        self.layout = layout or PageLayout.of(caches, chips)
        if any(cache not in caches for cache in self.layout.caches):
            raise ValueError("page layout names a cache outside this device cache set")
        expected = PageLayout.of(self.layout.caches, chips)
        if self.layout != expected:
            raise ValueError("page layout differs from cache geometry and device placement")
        self._counts = tuple(cache.count for cache in self.layout.caches)
        self._layers = tuple(
            {
                layer: (storage, offset, size)
                for layer, storage, (offset, size) in zip(
                    cache.spec.layers, cache.layers, ranges, strict=True
                )
            }
            for cache, ranges in zip(self.layout.caches, self.layout.layer_ranges, strict=True)
        )
        self.device = device
        self._pending: dict[tuple[int, int, int], PageTransfer] = {}
        self._guard = RLock()
        self._closed = False

    def copy_in(
        self,
        pages: PageRoutes,
        host: PagePool,
        *,
        coalesce: bool = False,
        layer_id: int | None = None,
    ) -> PageTransfer:
        return self._submit(pages, host, loading=True, coalesce=coalesce, layer_id=layer_id)

    def copy_out(
        self,
        pages: PageRoutes,
        host: PagePool,
        *,
        coalesce: bool = False,
        layer_id: int | None = None,
    ) -> PageTransfer:
        return self._submit(pages, host, loading=False, coalesce=coalesce, layer_id=layer_id)

    def _submit(
        self,
        pages: PageRoutes,
        host: PagePool,
        *,
        loading: bool,
        coalesce: bool,
        layer_id: int | None,
    ) -> PageTransfer:
        if type(coalesce) is not bool:
            raise ValueError("coalescing must be a boolean")
        if host.buffer_bytes != self.layout.buffer_bytes:
            raise ValueError("host page size differs from the cache page layout")
        uploads: list[
            tuple[models.Tensor[models.host.Dram], models.Tensor[models.device.Dram]]
        ] = []
        downloads: list[
            tuple[models.Tensor[models.device.Dram], models.Tensor[models.host.Dram]]
        ] = []
        selected: list[tuple[int, int, int]] = []
        host_ranges: set[tuple[int, int]] = set()
        device_ranges: set[tuple[int, int, int]] = set()
        for index, routes in pages:
            page = host.buffer(index).tensor
            if not routes:
                raise ValueError("a host page needs at least one cache route")
            groups: set[int] = set()
            for group, entry in routes:
                if group in groups:
                    raise ValueError("a host page route repeats a cache group")
                groups.add(group)
                if not 0 <= group < len(self.layout.caches):
                    raise ValueError("page route names an unknown cache group")
                if not 0 <= entry < self._counts[group]:
                    raise ValueError("page route names an entry outside the cache")
                layers = self._layers[group]
                selected_layers = (
                    layers.items()
                    if layer_id is None
                    else ([(layer_id, layers[layer_id])] if layer_id in layers else [])
                )
                for layer, (storage, offset, size) in selected_layers:
                    key = (group, layer, entry)
                    if loading and key in device_ranges:
                        raise ValueError("a cache load writes the same layer entry twice")
                    if not loading and (index, offset) in host_ranges:
                        raise ValueError("a cache store writes the same host layer twice")
                    device_ranges.add(key)
                    host_ranges.add((index, offset))
                    selected.append(key)
                    placed, held = storage[entry : entry + 1], page[offset : offset + size]
                    if loading:
                        uploads.append((held, placed))
                    else:
                        downloads.append((placed, held))
        if layer_id is not None and not selected:
            raise ValueError("cache page routes do not contain the selected layer")
        with self._guard, host.storage_access():
            if self._closed:
                raise RuntimeError("cache page transfers are shut down")
            for key in selected:
                previous = self._pending.get(key)
                if previous is not None and not previous.done():
                    raise BlockingIOError("cache transfer overlaps an in-flight layer entry")
            copy = self.device.to_device(uploads) if loading else self.device.to_host(downloads)
            transfer = PageTransfer(copy, (host, uploads, downloads))
            for key in selected:
                self._pending[key] = transfer
            return transfer

    def shutdown(self) -> None:
        with self._guard:
            self._closed = True
            copies = tuple({id(copy): copy for copy in self._pending.values()}.values())
        failure = settle(copies)
        self._pending.clear()
        if failure is not None:
            raise failure
