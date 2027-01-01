"""Storage I/O orchestration: native page batches, cached regions and scoped exports."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Protocol, TypeAlias, TypeVar, cast, final

from typing_extensions import Buffer

import furiosa_opt_models as models
from furiosa_opt_models.decoder.cache import PagePool as _NativePagePool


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
    return memoryview(cast(Buffer, cast(object, tensor)))


@final
class PagePool:
    """Python storage orchestration over native host-page geometry and slices.

    Tensor exports and device copies use the native memory and transfer contracts. Storage
    operations serialize with new submissions because the native export guard covers the
    allocation, including slices. The pool does not create transfer workers or a runtime.
    """

    def __init__(self, buffer_bytes: int, buffer_count: int) -> None:
        self._allocation: _NativePagePool = _NativePagePool(buffer_bytes, buffer_count)
        self._buffer_bytes: int = buffer_bytes
        self._count: int = buffer_count
        self._guard: RLock = RLock()
        self._storage: models.Tensor[models.host.Dram] = self._allocation.tensor
        self._regions: tuple[tuple[int, int], ...] | None = None

    @staticmethod
    def buffer_count_for_budget(buffer_bytes: int, budget_bytes: int) -> int:
        return _NativePagePool.buffer_count_for_budget(buffer_bytes, budget_bytes)

    def __len__(self) -> int:
        return self._count

    @property
    def buffer_bytes(self) -> int:
        """The fixed byte size of every page in this allocation."""
        return self._buffer_bytes

    @staticmethod
    def access_pages(pages: Iterable[tuple[PagePool, int]]) -> AbstractContextManager[None]:
        """Acquire unique pages in allocation/page order, rolling back on failure."""
        # Keep generator decoration off the staticmethod so stubtest preserves its descriptor.
        return _access_pages(pages)

    def buffer(self, index: int) -> _Page:
        return _Page(self, self._allocation.buffer(index))

    def page_buffers(self, indices: Sequence[int]) -> list[_Page]:
        """Create several native page slices with one binding call."""
        return [_Page(self, tensor) for tensor in self._allocation.buffers(list(indices))]

    def region(self, index: int) -> tuple[int, int]:
        """Return one page's stable address and byte size without listing the whole pool."""
        return self._allocation.region(index)

    @contextmanager
    def storage_access(self) -> Generator[models.Tensor[models.host.Dram], None, None]:
        """Yield the allocation during a scoped operation, serialized with new submissions."""
        with self._guard:
            yield self._storage

    def regions(self) -> tuple[tuple[int, int], ...]:
        """Fixed page addresses, valid while this pool retains its allocation."""
        if self._regions is None:
            self._regions = tuple(self._allocation.regions())
        return self._regions


@dataclass(frozen=True)
class _Page:
    pool: PagePool
    tensor: models.Tensor[models.host.Dram]

    @contextmanager
    def access(self) -> Generator[memoryview, None, None]:
        """Export page bytes only for the duration of a storage operation."""
        with self.pool.storage_access(), _host_view(self.tensor) as view:
            yield view


@contextmanager
def _access_pages(pages: Iterable[tuple[PagePool, int]]) -> Generator[None, None, None]:
    selected: dict[int, tuple[PagePool, set[int]]] = {}
    for pool, page in pages:
        selected.setdefault(id(pool), (pool, set()))[1].add(page)
    with ExitStack() as accesses:
        for _, (pool, indices) in sorted(selected.items()):
            ordered = sorted(indices)
            held = pool.page_buffers(ordered)
            for buffer in held:
                accesses.enter_context(buffer.access())
        yield
