"""Buffered file I/O for framework-native KV cache bytes."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable

from typing_extensions import Buffer


class CacheFileIO:
    """Read and write cache pages through buffered vectored file operations."""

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
        descriptor: int | None = None
        processed = False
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
                    if descriptor is None:
                        flags = os.O_WRONLY if writing else os.O_RDONLY
                        descriptor = os.open(path, flags)
                        cleanup.callback(os.close, descriptor)
                    _transfer_all(descriptor, path, offset, views, writing=writing)
                finally:
                    for view in views:
                        view.release()
            if not processed:
                raise ValueError("vectored file transfers require at least one range")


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
