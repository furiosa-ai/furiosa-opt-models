"""Filesystem bridge for vLLM cache bytes backed by segmented pinned pages."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import mmap
import os
import struct
import sys
from collections.abc import Iterable
from threading import Lock

from typing_extensions import Buffer

_AT_FDCWD = -100
_STATX_DIOALIGN = 0x00002000
_STATX_SIZE = 256
_STATX_DIO_ALIGNMENT_OFFSET = 152
_DIRECT_FALLBACK_ERRNOS = {
    errno.EFAULT,
    errno.EINVAL,
    errno.ENOSYS,
    errno.EOPNOTSUPP,
    errno.ENOTSUP,
}


class CacheFileIO:
    """Read and write vLLM cache pages through aligned, zero-copy file operations."""

    def __init__(self, *, use_direct: bool = False) -> None:
        self._use_direct = use_direct
        self._alignment_lock = Lock()
        self._alignments: dict[int, tuple[int, int]] = {}

    def write(self, path: str, source: Buffer) -> None:
        view = _byte_view(source)
        try:
            self.prepare(path, len(view), 1)
            try:
                self.writev_at(path, 0, (view,))
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(path)
                raise
        finally:
            view.release()

    def read(self, path: str, destination: Buffer) -> None:
        view = _byte_view(destination)
        try:
            self.readv_at(path, 0, (view,))
        finally:
            view.release()

    def prepare(
        self, path: str, page_bytes: int, pages: int, *, file_bytes: int | None = None
    ) -> None:
        """Create an empty file sized for cache pages and optional framework padding."""
        if pages <= 0 or page_bytes <= 0:
            raise ValueError("file transfers need positive page size and count")
        payload_bytes = page_bytes * pages
        size = payload_bytes if file_bytes is None else file_bytes
        if size < payload_bytes:
            raise ValueError("file size cannot be smaller than its cache pages")
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.ftruncate(descriptor, size)
        except BaseException:
            os.close(descriptor)
            with contextlib.suppress(OSError):
                os.remove(path)
            raise
        os.close(descriptor)

    def writev_at(self, path: str, offset: int, sources: Iterable[Buffer]) -> None:
        self._transfer_many(path, ((offset, sources),), writing=True)

    def readv_at(self, path: str, offset: int, destinations: Iterable[Buffer]) -> None:
        self._transfer_many(path, ((offset, destinations),), writing=False)

    def writev_at_many(self, path: str, writes: Iterable[tuple[int, Iterable[Buffer]]]) -> None:
        self._transfer_many(path, writes, writing=True)

    def readv_at_many(self, path: str, reads: Iterable[tuple[int, Iterable[Buffer]]]) -> None:
        self._transfer_many(path, reads, writing=False)

    def _transfer_many(
        self,
        path: str,
        transfers: Iterable[tuple[int, Iterable[Buffer]]],
        *,
        writing: bool,
    ) -> None:
        transfer_iter = iter(transfers)
        close_transfers = getattr(transfer_iter, "close", None)
        descriptors: dict[bool, int] = {}
        processed = False

        def descriptor(direct: bool) -> int:
            if direct not in descriptors:
                flags = os.O_WRONLY if writing else os.O_RDONLY
                if direct:
                    flags |= getattr(os, "O_DIRECT", 0)
                fd = os.open(path, flags)
                descriptors[direct] = fd
                cleanup.callback(os.close, fd)
            return descriptors[direct]

        with contextlib.ExitStack() as cleanup:
            if close_transfers is not None:
                cleanup.callback(close_transfers)
            for offset, buffers in transfer_iter:
                processed = True
                if offset < 0:
                    raise ValueError("file offsets cannot be negative")
                views: list[memoryview] = []
                try:
                    for buffer in buffers:
                        views.append(_byte_view(buffer))
                    if not views or any(not view for view in views):
                        raise ValueError("vectored file transfers require nonempty buffers")

                    direct = self._direct_compatible(path, offset, views)
                    if direct:
                        try:
                            moved = _transfer_once(descriptor(True), offset, views, writing=writing)
                        except OSError as error:
                            if error.errno not in _DIRECT_FALLBACK_ERRNOS:
                                raise
                            direct = False
                        else:
                            if moved == sum(map(len, views)):
                                continue
                            if moved < 0 or moved > sum(map(len, views)):
                                raise OSError("invalid direct-I/O length")
                            direct = False

                    if not direct:
                        _transfer_all(descriptor(False), path, offset, views, writing=writing)
                finally:
                    for view in views:
                        view.release()
            if not processed:
                raise ValueError("vectored file transfers require at least one range")

    def _direct_compatible(self, path: str, offset: int, views: list[memoryview]) -> bool:
        direct_flag = getattr(os, "O_DIRECT", 0)
        if not self._use_direct or not direct_flag or not sys.platform.startswith("linux"):
            return False
        if offset < 0:
            return False
        try:
            memory_alignment, offset_alignment = self._direct_alignment(path)
            vector_limit = max(int(os.sysconf("SC_IOV_MAX")), 1)
        except (AttributeError, OSError, ValueError):
            return False
        if len(views) > vector_limit or offset % offset_alignment:
            return False
        for view in views:
            if not view or len(view) % memory_alignment or len(view) % offset_alignment:
                return False
            try:
                address = ctypes.addressof(ctypes.c_ubyte.from_buffer(view))
            except (BufferError, TypeError, ValueError):
                return False
            if address % memory_alignment:
                return False
        return bool(views)

    def _direct_alignment(self, path: str) -> tuple[int, int]:
        info = os.stat(path)
        with self._alignment_lock:
            alignment = self._alignments.get(info.st_dev)
            if alignment is None:
                alignment = _statx_dio_alignment(path)
                if alignment is None:
                    # Conservative fallback; syscall errors still fall back to buffered I/O.
                    block_size = getattr(info, "st_blksize", mmap.PAGESIZE)
                    page_alignment = max(mmap.PAGESIZE, block_size)
                    alignment = (page_alignment, page_alignment)
                self._alignments[info.st_dev] = alignment
        return alignment


def _transfer_once(
    descriptor: int,
    offset: int,
    views: list[memoryview],
    *,
    writing: bool,
) -> int:
    if writing:
        return os.pwritev(descriptor, views, offset)
    return os.preadv(descriptor, views, offset)


def _statx_dio_alignment(path: str) -> tuple[int, int] | None:
    """Read the filesystem's direct-I/O alignments when statx exposes them."""
    try:
        statx = ctypes.CDLL(None, use_errno=True).statx
    except (AttributeError, OSError):
        return None
    statx.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    statx.restype = ctypes.c_int
    result = ctypes.create_string_buffer(_STATX_SIZE)
    if statx(_AT_FDCWD, os.fsencode(path), 0, _STATX_DIOALIGN, ctypes.byref(result)) != 0:
        return None
    values = result.raw
    mask = struct.unpack_from("=I", values)[0]
    if mask & _STATX_DIOALIGN == 0:
        return None
    memory_alignment, offset_alignment = struct.unpack_from(
        "=II", values, _STATX_DIO_ALIGNMENT_OFFSET
    )
    if memory_alignment <= 0 or offset_alignment <= 0:
        return None
    return memory_alignment, offset_alignment


def _transfer_all(
    descriptor: int,
    path: str,
    offset: int,
    views: list[memoryview],
    *,
    writing: bool,
) -> None:
    """Finish short vectored syscalls by advancing views and file offset without copying."""
    try:
        vector_limit = max(int(os.sysconf("SC_IOV_MAX")), 1)
    except (AttributeError, OSError, ValueError):
        vector_limit = 1024

    total = sum(map(len, views))
    completed = 0
    vector = 0
    within_vector = 0
    operation = "write" if writing else "read"
    while vector < len(views):
        batch: list[memoryview] = []
        temporary: list[memoryview] = []
        for index in range(vector, min(vector + vector_limit, len(views))):
            view = views[index]
            if index == vector and within_vector:
                part = view[within_vector:]
                temporary.append(part)
                batch.append(part)
            else:
                batch.append(view)
        try:
            moved = (
                os.pwritev(descriptor, batch, offset + completed)
                if writing
                else os.preadv(descriptor, batch, offset + completed)
            )
        finally:
            for view in temporary:
                view.release()
        if moved <= 0:
            raise OSError(f"short {operation} of {path}: {completed} of {total} bytes")
        if moved > total - completed:
            raise OSError(f"invalid {operation} length from {path}: {moved} bytes")

        completed += moved
        remaining = moved
        while vector < len(views):
            available = len(views[vector]) - within_vector
            if remaining < available:
                within_vector += remaining
                break
            remaining -= available
            vector += 1
            within_vector = 0


def _byte_view(buffer: Buffer) -> memoryview:
    """Normalize buffers to byte offsets while retaining their original backing object."""
    return memoryview(buffer).cast("B")
