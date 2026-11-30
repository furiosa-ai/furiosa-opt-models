"""Pinned host-page views and registration lifetime for external pointer APIs."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import cast, final

from typing_extensions import Buffer


@final
@dataclass(frozen=True, slots=True)
class HostRegion:
    """Address and length passed to a foreign memory-registration API."""

    address: int
    size: int

    def __post_init__(self) -> None:
        if type(self.address) is not int or self.address <= 0:
            raise ValueError("registered host address must be a positive integer")
        if type(self.size) is not int or self.size <= 0:
            raise ValueError("registered host region size must be a positive integer")


@final
@dataclass(slots=True, init=False)
class HostRegionView:
    """A borrowed host byte view that keeps its allocation owner alive."""

    _address: int
    _size: int
    _view: memoryview = field(repr=False)
    _keepalive: object | None = field(default=None, repr=False)
    _retained: bool = field(default=False, init=False, repr=False)
    _released: bool = field(default=False, init=False, repr=False)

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

    @property
    def view(self) -> memoryview:
        """Export the borrowed bytes for an API that accepts a Python buffer object."""
        if self._released:
            raise RuntimeError("cannot view a released host region")
        return self._view[:]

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


def host_buffer_region(buffer: Buffer) -> HostRegionView:
    """Borrow a stable host allocation for a foreign pointer API."""
    view = _byte_view(buffer)
    try:
        return HostRegionView(view, keepalive=buffer)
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
