"""Pinned host-page views and registration lifetime for external pointer APIs."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast, final

from typing_extensions import Buffer


@final
class HostRegionView:
    """A borrowed host byte view that keeps its allocation owner alive."""

    __slots__ = ("_address", "_size", "_view", "_keepalive", "_retained", "_released")

    def __init__(self, view: memoryview, *, keepalive: object) -> None:
        if keepalive is None:
            raise ValueError("registered host regions require an allocation owner")
        if view.readonly:
            raise ValueError("registered host regions require writable memory")
        if not view.c_contiguous:
            raise ValueError("registered host regions require contiguous memory")
        if view.nbytes == 0:
            raise ValueError("registered host regions must contain bytes")
        address = ctypes.addressof(ctypes.c_ubyte.from_buffer(view))
        self._address = address
        self._size = view.nbytes
        self._view = view
        self._keepalive = keepalive
        self._retained = False
        self._released = False

    @property
    def address(self) -> int:
        return self._address

    @property
    def size(self) -> int:
        return self._size

    def _retain(self) -> None:
        """Keep the view alive when an external operation's completion is unknown."""
        if self._released:
            raise RuntimeError("cannot retain a released host region")
        self._retained = True

    def release(self) -> None:
        if not self._retained and not self._released:
            self._view.release()
            self._keepalive = None
            self._released = True


@dataclass(frozen=True, slots=True)
class _RegisteredHostRegion:
    size: int
    keepalive: object


@final
class HostRegionGroup:
    """Register stable host allocations; unregister them before releasing owners."""

    def __init__(
        self,
        register: Callable[[int, int], None],
        unregister: Callable[[int], None],
    ) -> None:
        self._register: Callable[[int, int], None] | None = register
        self._unregister: Callable[[int], None] | None = unregister
        self._retained_until_exit = False
        self._registered: dict[int, _RegisteredHostRegion] = {}
        self._lock = threading.Lock()
        self._closed = False

    def register(self, regions: Iterable[tuple[int, int]], owner: object) -> None:
        """Register allocation ranges and retain their owner until unregister."""
        if owner is None:
            raise ValueError("registered host allocations require an owner")
        with self._lock:
            if self._closed:
                raise RuntimeError("host region group is closed")
            register = self._register
            if register is None:
                raise RuntimeError("host region group callbacks were released")
            for region in regions:
                if (
                    type(region) is not tuple
                    or len(region) != 2
                    or type(region[0]) is not int
                    or type(region[1]) is not int
                    or region[0] <= 0
                    or region[1] <= 0
                    or region[0] + region[1] > (1 << 64) - 1
                ):
                    raise ValueError("registered host allocation needs a valid address and size")
                address, size = region
                registered = self._registered.get(address)
                if registered is not None:
                    if registered.size != size:
                        raise RuntimeError(
                            "registered host address was reused with a different size"
                        )
                    continue
                register(address, size)
                self._registered[address] = _RegisteredHostRegion(size, owner)

    def close(self) -> None:
        """Unregister all regions, trying every address before reporting failures."""
        with self._lock:
            self._closed = True
            region_count = len(self._registered)
            failures: list[BaseException] = []
            failed_regions: list[tuple[int, _RegisteredHostRegion]] = []
            unregister = self._unregister
            if self._registered and unregister is None:
                self._retain_until_exit()
                raise RuntimeError("host region group lost unregister callback")
            while self._registered:
                address, registered = self._registered.popitem()
                try:
                    assert unregister is not None
                    unregister(address)
                except BaseException as error:
                    failures.append(error)
                    failed_regions.append((address, registered))
            for address, registered in reversed(failed_regions):
                self._registered[address] = registered
            if failures:
                self._retain_until_exit()
                cleanup_error = RuntimeError(
                    f"failed to unregister {len(failures)} of {region_count} host regions"
                )
                for failure in failures:
                    cleanup_error.add_note(repr(failure))
                failures.clear()
                del failure
                # The traceback of this error keeps this frame alive. Do not let its locals keep
                # allocations registered above alive after a later close successfully unregisters
                # them.
                failed_regions.clear()
                registered = None
                # The raised traceback keeps this frame alive; drop the bound callback so a later
                # successful close can release its owner even while the first error is retained.
                unregister = None
                raise cleanup_error
            self._register = None
            self._unregister = None

    def _retain_until_exit(self) -> None:
        if not self._retained_until_exit:
            retain_until_exit(self)
            self._retained_until_exit = True


def host_buffer_region(buffer: Buffer, *, keepalive: object | None = None) -> HostRegionView:
    """Borrow a stable host allocation for a foreign pointer API."""
    view = _byte_view(buffer)
    try:
        return HostRegionView(view, keepalive=buffer if keepalive is None else keepalive)
    except BaseException:
        view.release()
        raise


def _byte_view(buffer: Buffer) -> memoryview:
    """Export a byte view over a buffer-protocol object."""
    return memoryview(cast(Buffer, buffer)).cast("B")


# Intentional roots for foreign registrations or I/O with uncertain lifetimes.
_UNSAFE_POINTER_OWNERS: list[tuple[object, tuple[HostRegionView, ...]]] = []
_UNSAFE_POINTER_OWNERS_LOCK = threading.Lock()


def retain_until_exit(owner: object, regions: Iterable[HostRegionView] = ()) -> None:
    """Keep an owner and optional host regions alive while foreign access is unsafe."""
    retained_regions = tuple(regions)
    for region in retained_regions:
        region._retain()
    with _UNSAFE_POINTER_OWNERS_LOCK:
        _UNSAFE_POINTER_OWNERS.append((owner, retained_regions))
