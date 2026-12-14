"""The offloading worker: vLLM owns the jobs and their eviction; the host cache moves their bytes.

- `Handler` holds a step's jobs of each kind and moves them as one copy when the connector flushes:
  stores, then the loads, after the step's launches. Each kind starts on a thread of its own
  (`Copies`), apart from the engine thread; a step's stores start before the next step's launches.
- `HostCache` keeps pinned host slots of `factor` rows; a row holds one block of one offloaded vLLM
  group: each engine layer vLLM pages in the group, one after another, each layer's page on every
  chip, chip after chip, or on the chip that holds the block of a cache that keeps each block on
  one chip; of a cache of lanes, the block's pages as the cache lays them (`Cache.pages`). A slot
  spans the largest group's row, as vLLM sizes a chunk by its page.
- A disk tier moves whole slots to and from files (`HostCache.files`). A store of a slot the step
  fills waits for its device-to-host copy (`HostCache.expect`) and starts the moment that copy ends.
- Every role moves files by one rule (`Files`): loads and stores on threads of their own, a store
  written in pieces and its cached pages dropped once written back, a load read from the pages the
  cache holds and past the cache for the rest.
"""

from __future__ import annotations

import collections
import ctypes
import errno
import fcntl
import hashlib
import inspect
import mmap
import os
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby, islice
from operator import itemgetter
from pathlib import Path
from typing import Final, NamedTuple, Protocol, final

from typing_extensions import override
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

import furiosa_opt_engine as engine
from furiosa_opt_vllm.offload.trace import Trace

logger = init_logger(__name__)

# Threads that move a disk tier's files, loads and stores apart: eight loaders sustain cold-file
# burst ingestion while four writers avoid over-queuing writes.
LOAD_THREADS: Final = 8
STORE_THREADS: Final = 4
# Bytes of one write of a store: larger writes cut GIL transitions per stored chunk.
PIECE: Final = 256 << 10
# Seconds from a store's end to the start of its file's writeback, and to the drop of its cached
# pages.
WRITEBACK: Final = 2.0
DROP: Final = 4.0
# The alignment of a direct read's offset, length and buffer.
ALIGNMENT: Final = 4096
# The C library's sync_file_range, which the standard library lacks, and its flag that starts a
# writeback without waiting for it.
LIBC: Final = ctypes.CDLL(None, use_errno=True)
START: Final = 2


@final
class Iovec(ctypes.Structure):
    """A `struct iovec`: one buffer of a vectored read."""

    _fields_ = (("base", ctypes.c_void_p), ("len", ctypes.c_size_t))


# The C library's preadv2 and its flag that reads only the pages the cache holds: the os module of
# a Python built against an older C library lacks preadv2's flags.
PREADV2: Final = ctypes.CFUNCTYPE(
    ctypes.c_ssize_t,
    ctypes.c_int,
    ctypes.POINTER(Iovec),
    ctypes.c_int,
    ctypes.c_longlong,
    ctypes.c_int,
)(("preadv2", LIBC))
NOWAIT: Final = 8
# Releases the GIL during multi-MB bounce-to-slot copies; memoryview slice assignment holds it.
MEMMOVE: Final = ctypes.CFUNCTYPE(
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
)(("memmove", LIBC))
# Bytes of one pinned allocation of slots: the driver's copy of a piece takes time in proportion to
# the allocation it lies in, 2.8 us at 64 MiB and 1.8 ms at 64 GiB.
ARENA: Final = 64 << 20
# Whole-arena bulk `to_hbm` batch target in driver pieces: bounds per-call lock hold to ~2-3 ms
# without splitting arenas or multiplying lock re-acquisitions on scattered host caches.
PACK_TARGET_PIECES: Final = 6144
# Approximate bytes per driver piece when `engine.Pages` exposes only total block bytes.
ESTIMATED_PIECE_BYTES: Final = 8192

# Each offloaded group's (device block, host row) pairs, in the spec's group order.
Pairs = list[list[tuple[int, int]]]
UNCOVERED: Final = "GPU blocks must cover their CPU chunks, stores cover whole chunks"


class Copy(Protocol):
    """A submitted copy in parts: `done` tells whether every part ended, waiting for them with
    `wait`, and raises `OSError` once they all ended if one failed; `failed` names those parts."""

    def done(self, wait: bool = False) -> bool: ...
    @property
    def failed(self) -> list[int]: ...


class Host(Protocol):
    @property
    def block(self) -> int: ...
    def __len__(self) -> int: ...
    def transfer(self, pairs: Pairs, store: bool) -> Copy: ...
    def files(
        self,
        slots: list[int],
        paths: list[str],
        store: bool,
        names: list[str] | None = None,
        landings: list[Landing] | None = None,
        *,
        direct: bool = True,
    ) -> Copy: ...
    def expect(self, slots: list[int]) -> list[Landing]: ...
    def cancel(self, slots: list[int]) -> None: ...
    def check(self, job: int, pairs: Pairs) -> None: ...


@dataclass(frozen=True, slots=True)
class Job:
    copy: Copy
    started: float
    size: int
    # A load's pairs, which `furiosa.check` reads back once it ends.
    pairs: Pairs | None = None


@final
class Handler(OffloadingWorker):
    def __init__(
        self,
        host: Host,
        groups: int,
        blocks_per_chunk: int,
        trace: Path | None = None,
        check: bool = False,
    ) -> None:
        self.host = host
        self.groups = groups
        self.factor = blocks_per_chunk
        self.pending: dict[int, Job] = {}
        # Each copy takes the device for its transfers, so a step's jobs of one kind wait for
        # `flush` and move as one copy.
        self.held: dict[bool, list[tuple[int, Pairs]]] = {True: [], False: []}
        self.loads = Copies(host, store=False)
        self.stores = Copies(host, store=True)
        self.trace = Trace.open(trace)
        # With `check`, each load's blocks are logged in the trace directory as the device holds
        # them once it ends.
        self.checks = check and trace is not None

    @override
    def submit_store(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        return self.transfer(job_id, src_spec, dst_spec, store=True)

    @override
    def submit_load(self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec) -> bool:
        return self.transfer(job_id, dst_spec, src_spec, store=False)

    def transfer(
        self, job_id: int, gpu: GPULoadStoreSpec, cpu: LoadStoreSpec, *, store: bool
    ) -> bool:
        """Hold job `job_id` until `flush`: each group's blocks of `gpu` beside the rows of its
        chunks in `cpu`, from the row of the group's first block's index in the request on."""
        match cpu:
            case CPULoadStoreSpec():
                given: list[int] = cpu.chunk_ids.tolist()
            case _:
                raise TypeError(f"expected CPU chunk spec, got {cpu!r}")
        if job_id in self.pending:
            raise ValueError(f"job {job_id} is already pending")
        if len(gpu.group_sizes) != self.groups:
            raise ValueError("a job names the blocks of every offloaded group")
        named: list[int] = gpu.block_ids.tolist()
        slots, blocks = iter(given), iter(named)
        pairs: Pairs = []
        for count, index in zip(gpu.group_sizes, gpu.block_indices, strict=True):
            offset = index % self.factor
            chunks = islice(slots, cdiv(offset + count, self.factor))
            rows = [chunk * self.factor + at for chunk in chunks for at in range(self.factor)]
            group = list(islice(blocks, count))
            if (
                len(group) < count
                or len(rows) < offset + count
                or (store and (offset or count % self.factor))
            ):
                raise ValueError(UNCOVERED)
            pairs.append(list(zip(group, rows[offset : offset + count], strict=True)))
        if next(blocks, None) is not None or next(slots, None) is not None:
            raise ValueError(UNCOVERED)
        self.held[store].append((job_id, pairs))
        return True

    def flush(self, *, store: bool | None = None) -> None:
        """Starts the held jobs of each kind, or only those of `store`, as one copy per kind that
        each of their jobs waits for."""
        for kind in (True, False) if store is None else (store,):
            held, self.held[kind] = self.held[kind], []
            if not held:
                continue
            started = time.monotonic()
            pairs = [
                [pair for _, job in held for pair in job[group]] for group in range(self.groups)
            ]
            copy = (self.stores if kind else self.loads).submit(pairs)
            for job_id, job in held:
                size = sum(map(len, job)) * self.host.block // self.factor
                checked = job if self.checks and not kind else None
                self.pending[job_id] = Job(copy, started, size, checked)
                if self.trace is not None:
                    self.trace("copy", job_id, int(kind))

    @override
    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        for number, job in self.pending.items():
            try:
                if not job.copy.done():
                    continue
                success = True
            except OSError:
                success = False
            results.append(
                TransferResult(number, success, job.size, time.monotonic() - job.started)
            )
        for result in results:
            job = self.pending.pop(result.job_id)
            if self.trace is not None:
                self.trace("copied", result.job_id)
            if result.success and job.pairs is not None:
                self.host.check(result.job_id, job.pairs)
        return results

    @override
    def wait(self, job_ids: set[int]) -> None:
        self.flush()
        for number in job_ids:
            if (job := self.pending.get(number)) is not None:
                try:
                    _ = job.copy.done(True)
                except OSError:
                    # vLLM receives the retained failure through get_finished.
                    continue

    @override
    def shutdown(self) -> None:
        self.flush()
        self.wait(set(self.pending))
        self.loads.close()
        self.stores.close()
        if self.trace is not None:
            self.trace.close()


@final
class Copies:
    """Starts each flushed copy of one kind (`store`: device to host) on one thread, in flush
    order."""

    def __init__(self, host: Host, *, store: bool) -> None:
        self.host = host
        self.store = store
        self.queue: queue.SimpleQueue[Deferred | None] = queue.SimpleQueue()
        self.last: Deferred | None = None
        name = "offload-stores" if store else "offload-loads"
        self.thread = threading.Thread(target=self.work, name=name, daemon=True)
        self.thread.start()

    def submit(self, pairs: Pairs) -> Deferred:
        """The copy of `pairs`, started on the thread."""
        deferred = Deferred(pairs)
        self.last = deferred
        self.queue.put(deferred)
        return deferred

    def started(self) -> None:
        """Waits until every copy submitted so far is started."""
        if self.last is not None:
            _ = self.last.started.wait()

    def work(self) -> None:
        while (deferred := self.queue.get()) is not None:
            deferred.start(self.host, self.store)

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()


@final
class Deferred:
    """A copy that `Copies` starts: not done before its submit returned and its copy ended, and
    failing as an `OSError` when its submit raised."""

    def __init__(self, pairs: Pairs) -> None:
        self.pairs: Pairs | None = pairs
        self.copy: Copy | None = None
        self.error: Exception | None = None
        self.started = threading.Event()

    def start(self, host: Host, store: bool) -> None:
        assert self.pairs is not None, "a copy starts once"
        try:
            self.copy = host.transfer(self.pairs, store)
        except Exception as error:
            self.error = error
        finally:
            self.pairs = None
            self.started.set()

    def done(self, wait: bool = False) -> bool:
        if not self.started.is_set():
            if not wait:
                return False
            _ = self.started.wait()
        if self.error is not None:
            raise OSError(str(self.error)) from self.error
        assert self.copy is not None, "a started copy holds its copy or its error"
        return self.copy.done(wait)

    @property
    def failed(self) -> list[int]:
        return [] if self.copy is None else self.copy.failed


class Spread(NamedTuple):
    """A layer of a cache that keeps each block on the chip of its run of `run` blocks, at its place
    in the run."""

    run: int


def _accepts_bulk(method: object) -> bool:
    try:
        return "bulk" in inspect.signature(method).parameters  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


@final
class HostCache:
    """`slots` pinned host slots of `block` bytes, each `factor` rows of the blocks of `groups`, the
    offloaded groups' engine layers on `device` with the bytes a block of each takes on a chip; the
    slots lie in allocations of `ARENA` bytes."""

    def __init__(
        self,
        groups: Sequence[Sequence[tuple[engine.HbmBuffer, int, Spread | None]] | engine.Pages],
        device: engine.Device,
        slots: int,
        factor: int,
        block: int,
        trace: Path | None = None,
        *,
        chunk_loads: bool = True,
    ) -> None:
        self.device = device
        self._bulk_hbm = _accepts_bulk(device.to_hbm)
        self._bulk_host = _accepts_bulk(device.to_host)
        self._chunk_loads = chunk_loads
        self.directory = trace
        self.factor = factor
        # Each group's block as its row holds it, and the row's bytes; none of a group of no layer.
        self.pages: list[tuple[engine.Pages, int] | None] = []
        self.pieces: list[int] = []
        for layers in groups:
            if isinstance(layers, engine.Pages):
                size = len(layers)
                self.pages.append((layers, size))
                self.pieces.append(max(1, size // ESTIMATED_PIECE_BYTES))
                continue
            if not layers:
                self.pages.append(None)
                self.pieces.append(0)
                continue
            spreads = {spread for *_, spread in layers}
            if len(spreads) != 1:
                raise ValueError(
                    "all layers of an offloaded group must use the same block table layout"
                )
            (spread,) = spreads
            pages = engine.Pages(
                [(storage, page) for storage, page, _ in layers],
                *(() if spread is None else (spread.run,)),
            )
            self.pages.append((pages, len(pages)))
            self.pieces.append(len(layers))
        # Bytes a row spans: the largest group's block on every chip, or on its own.
        self.row = max((size for _, size in filter(None, self.pages)), default=0)
        if not 0 < self.row * factor <= block:
            raise ValueError("a host slot must hold one block of every offloaded group")
        self.block = block
        self.slots = slots
        # Slots an allocation holds.
        self.per = max(1, ARENA // block)
        self.arenas = [
            engine.HostBuffer(min(self.per, slots - first) * block)
            for first in range(0, slots, self.per)
        ]
        self.queue = Files(trace)
        # Each slot a store fills this step: its landing until the step's device-to-host copy
        # of it is submitted.
        self.expected: dict[int, Landing] = {}
        self.lock = threading.Lock()
        # Submitted device-to-host copies and the landings they fill, for the thread that waits
        # for each to end and then starts its slots' file stores.
        self.arrivals: queue.SimpleQueue[tuple[list[engine.Transfer], list[Landing]]] = (
            queue.SimpleQueue()
        )
        threading.Thread(target=self.land, name="kv-landing", daemon=True).start()

    def __len__(self) -> int:
        return self.slots

    def expect(self, slots: list[int]) -> list[Landing]:
        """A landing of each slot of `slots`, which a store fills this step: file stores given
        one start once the copy that fills its slot ends."""
        landings = [Landing() for _ in slots]
        with self.lock:
            for slot, landing in zip(slots, landings, strict=True):
                if (stale := self.expected.pop(slot, None)) is not None:
                    stale.fail("a later store took its slot")
                self.expected[slot] = landing
        return landings

    def cancel(self, slots: list[int]) -> None:
        """Fails the file stores of each slot of `slots` whose copy was never submitted."""
        with self.lock:
            landings = [landing for slot in slots if (landing := self.expected.pop(slot, None))]
        for landing in landings:
            landing.fail("its store failed")

    def land(self) -> None:
        while True:
            transfers, landings = self.arrivals.get()
            try:
                for transfer in transfers:
                    transfer.wait()
            except RuntimeError as error:
                for landing in landings:
                    landing.fail(str(error))
                continue
            for landing in landings:
                self.queue.submit(landing.take())

    def at(self, row: int) -> tuple[int, int]:
        """The allocation row `row` lies in, by its index, and where the row starts in it."""
        arena, slot = divmod(row // self.factor, self.per)
        return arena, slot * self.block + row % self.factor * self.row

    def transfer(self, pairs: Pairs, store: bool) -> Copy:
        """Starts one copy of each pair's block of its group between the device and its row,
        device-to-host for `store`, and returns once submitted. A store reads the pages as the
        work submitted before it left them; a load's pages are valid once it is done."""
        group_pieces = getattr(self, "pieces", None)
        placed = sorted(
            (
                (
                    self.at(row),
                    block,
                    held,
                    1 if group_pieces is None else group_pieces[group_idx],
                )
                for group_idx, (held, group) in enumerate(zip(self.pages, pairs, strict=True))
                if held is not None
                for block, row in group
            ),
            key=itemgetter(0),
        )
        if store:
            # Rows of one allocation in turn, so a chip moves their pieces in one driver request.
            rows = [
                ((pages, block), self.arenas[arena].slice(start, size))
                for (arena, start), block, (pages, size), _ in placed
            ]
            transfers = (
                [
                    self.device.to_host(rows, bulk=True)
                    if self._bulk_host
                    else self.device.to_host(rows)
                ]
                if rows
                else []
            )
            filled = {row // self.factor for group in pairs for _, row in group}
            with self.lock:
                landings = [
                    landing for slot in filled if (landing := self.expected.pop(slot, None))
                ]
            if landings:
                self.arrivals.put((transfers, landings))
            return Transfers(transfers)
        if not placed:
            return Transfers([])
        if not self._bulk_hbm or not getattr(self, "_chunk_loads", True):
            load_pairs = [
                (self.arenas[arena].slice(start, size), (pages, block))
                for (arena, start), block, (pages, size), _ in placed
            ]
            return Transfers(
                [
                    self.device.to_hbm(load_pairs, bulk=True)
                    if self._bulk_hbm
                    else self.device.to_hbm(load_pairs)
                ]
            )
        chunks: list[list[tuple[engine.HostBuffer, tuple[engine.Pages, int]]]] = []
        chunk: list[tuple[engine.HostBuffer, tuple[engine.Pages, int]]] = []
        chunk_pieces = 0
        for _, arena_items in groupby(placed, key=lambda item: item[0][0]):
            for (arena, start), block, (pages, size), pieces in arena_items:
                chunk.append((self.arenas[arena].slice(start, size), (pages, block)))
                chunk_pieces += pieces
            if chunk_pieces >= PACK_TARGET_PIECES:
                chunks.append(chunk)
                chunk = []
                chunk_pieces = 0
        if chunk:
            chunks.append(chunk)
        return Transfers([self.device.to_hbm(batch, bulk=True) for batch in chunks])

    def check(self, job: int, pairs: Pairs) -> None:
        """Logs each block load `job` wrote by its place in the job, its bytes and their SHA-256 as
        the device holds them, to `check-<pid>.log` in the trace directory."""
        blocks = [
            (held, block)
            for held, group in zip(self.pages, pairs, strict=True)
            if held is not None
            for block, _ in group
        ]
        buffers = [engine.HostBuffer(size) for (_, size), _ in blocks]
        self.device.to_host(
            [
                ((pages, block), buffer)
                for ((pages, _), block), buffer in zip(blocks, buffers, strict=True)
            ]
        ).wait()
        lines = []
        for place, buffer in enumerate(buffers):
            # The engine's stub leaves out the buffer protocol that `HostBuffer` exports.
            with memoryview(buffer) as view:  # pyright: ignore[reportArgumentType]
                lines.append(
                    f"loaded {job} {place} {len(view)} {hashlib.sha256(view).hexdigest()}\n"
                )
        assert self.directory is not None
        with (self.directory / f"check-{os.getpid()}.log").open("a") as log:
            log.writelines(lines)

    def files(
        self,
        slots: list[int],
        paths: list[str],
        store: bool,
        names: list[str] | None = None,
        landings: list[Landing] | None = None,
        *,
        direct: bool = True,
    ) -> Copy:
        """Queues a copy of each slot of `slots` into a new file at the path beside it in `paths`
        (`store`), published at its name in `names` once written, or of that file into the slot, and
        returns at once: a part a file. A store with its slot's landing waits for that landing."""
        if len(slots) != len(paths) or len(paths) != len(names or paths):
            raise ValueError("file copies take one path a slot")
        if landings is not None and (not store or len(landings) != len(slots)):
            raise ValueError("only stores wait for a landing, one a slot")
        parts = [
            Part(
                self.arenas[slot // self.per].slice(slot % self.per * self.block, self.block),
                path,
                store,
                None if names is None else names[at],
                direct=direct,
            )
            for at, (slot, path) in enumerate(zip(slots, paths, strict=True))
        ]
        if landings is None:
            self.queue.submit(parts)
        else:
            for part, landing in zip(parts, landings, strict=True):
                landing.hold(part)
        return Parts(parts)


@final
class Transfers:
    """The device copy of one `HostCache.transfer`, none when it had no piece to move."""

    def __init__(self, transfers: list[engine.Transfer]) -> None:
        self.transfers = transfers
        # The copies before `ended` have ended.
        self.ended = 0

    def done(self, wait: bool = False) -> bool:
        try:
            for transfer in islice(self.transfers, self.ended, None):
                if wait:
                    transfer.wait()
                elif not transfer.done():
                    return False
                self.ended += 1
        except RuntimeError as error:
            raise OSError(str(error)) from error
        return True

    @property
    def failed(self) -> list[int]:
        return []


def cached(fd: int, view: memoryview) -> int:
    """Reads into `view` the start of the file at `fd` that the page cache holds, waiting for no
    device; the bytes it read."""
    if hasattr(os, "RWF_NOWAIT"):
        try:
            return os.preadv(fd, [view], 0, os.RWF_NOWAIT)
        except OSError:
            return 0
    iovec = Iovec(ctypes.addressof(ctypes.c_char.from_buffer(view)), len(view))
    return max(0, PREADV2(fd, ctypes.byref(iovec), 1, 0, NOWAIT))


def settle(path: str, act: Callable[[int], object]) -> None:
    """Applies `act` to a descriptor of the file at `path`, unless the file is gone."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return
    try:
        _ = act(fd)
    finally:
        os.close(fd)


def publish(path: str, name: str) -> bool:
    """Links `name` to the file at `path` unless a file holds `name` already; whether it did. The
    first file to take a name keeps it."""
    try:
        os.link(path, name)
    except FileExistsError:
        return False
    return True


@final
class Part:
    """One file copy of a host slot, `store` into a new file at `path` or back, and its outcome
    once a file thread moved it."""

    def __init__(
        self,
        slot: engine.HostBuffer,
        path: str,
        store: bool,
        name: str | None = None,
        *,
        direct: bool = True,
    ) -> None:
        self.slot = slot
        if hasattr(slot, "read_from_file"):
            self.size = len(slot)
        else:
            # The engine's stub leaves out the buffer protocol that `HostBuffer` exports.
            with memoryview(slot) as view:  # pyright: ignore[reportArgumentType]
                self.size = view.nbytes
        self.path = path
        self.store = store
        self.direct = direct
        # A store's published path, which the file at `path` takes once written, and when it did.
        self.name = name
        self.renamed: float | None = None
        # Whether another file held `name` first, so this store published nothing.
        self.taken = False
        # The published file's inode and modification time, which no later file of `name` shares.
        self.identity: tuple[int, int] | None = None
        self.ended = threading.Event()
        self.failure: OSError | None = None
        # When the part joined its file threads' queue.
        self.queued = time.monotonic()

    @property
    def kept(self) -> str | None:
        """The file a finished store left its bytes in, `None` when another file held its name."""
        if not self.store or self.failure is not None or self.taken:
            return None
        return self.path if self.name is None or self.renamed is None else self.name

    def move(self, trace: Timings | None = None, bounce: mmap.mmap | None = None) -> None:
        """Moves the part: a store writes its file in `PIECE` writes and publishes it, a load reads
        the file into the slot (`read`)."""
        try:
            if not self.store and hasattr(self.slot, "read_from_file"):
                self.slot.read_from_file(self.path, 0, self.size)
                return
            # The engine's stub leaves out the buffer protocol that `HostBuffer` exports.
            with memoryview(self.slot) as view:  # pyright: ignore[reportArgumentType]
                if self.store:
                    began = time.monotonic()
                    fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                    try:
                        opened = time.monotonic()
                        for at in range(0, len(view), PIECE):
                            piece = view[at : at + PIECE]
                            while piece:
                                piece = piece[os.write(fd, piece) :]
                        made = os.fstat(fd)
                    finally:
                        os.close(fd)
                    written = time.monotonic()
                    if self.name is not None and self.name != self.path:
                        if publish(self.path, self.name):
                            self.renamed = time.time()
                            self.identity = (made.st_ino, made.st_mtime_ns)
                        else:
                            self.taken = True
                        os.unlink(self.path)
                    if trace is not None:
                        trace.write(self.queued, began, opened, written, time.monotonic())
                    return
                self.read(view, bounce)
        except OSError as error:
            self.failure = error
        except RuntimeError as error:
            self.failure = OSError(str(error))
        finally:
            self.ended.set()

    def read(self, view: memoryview, bounce: mmap.mmap | None) -> None:
        """Reads the load's file into `view`: the start the page cache holds, then the rest
        directly into `bounce` and on into the slot, or through the page cache where the filesystem
        or the length refuses a direct read."""
        fd = os.open(self.path, os.O_RDONLY)
        try:
            if os.fstat(fd).st_size != len(view):
                raise OSError(f"{self.path} holds an incomplete host chunk")
            direct = self.direct and bounce is not None and len(bounce) >= len(view)
            if direct and len(view) % ALIGNMENT:
                logger.warning_once(
                    "Disk tier reads use the page cache: %d B slots are no multiple of %d B",
                    len(view),
                    ALIGNMENT,
                )
                direct = False
            if direct:
                done = cached(fd, view)
                if done == len(view):
                    return
                start = done - done % ALIGNMENT
                try:
                    _ = fcntl.fcntl(fd, fcntl.F_SETFL, os.O_DIRECT)
                except OSError as error:
                    if error.errno != errno.EINVAL:
                        raise
                    logger.warning_once(
                        "Disk tier reads use the page cache: direct reads fail (%s)",
                        error,
                    )
                    direct = False
            else:
                start = 0
            # A direct read into the slot fails: the kernel cannot pin its mapping.
            rest = memoryview(bounce)[start : len(view)] if direct and bounce is not None else None
            target = view[start:] if rest is None else rest
            if os.preadv(fd, [target], start) != len(target):
                raise OSError(f"short read of {self.path}")
            if rest is not None and len(rest):
                MEMMOVE(
                    ctypes.addressof(ctypes.c_char.from_buffer(view, start)),
                    ctypes.addressof(ctypes.c_char.from_buffer(rest)),
                    len(rest),
                )
        finally:
            os.close(fd)

    def fail(self, reason: str) -> None:
        """Ends this part unmoved."""
        self.failure = OSError(reason)
        self.ended.set()


@final
class Landing:
    """The device-to-host copy a slot's file stores wait for: they start once it ends, or fail
    with it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.parts: list[Part] = []
        self.failure: str | None = None

    def hold(self, part: Part) -> None:
        with self.lock:
            if self.failure is None:
                self.parts.append(part)
                return
        part.fail(self.failure)

    def take(self) -> list[Part]:
        """The held stores, now free to move."""
        with self.lock:
            parts, self.parts = self.parts, []
        return parts

    def fail(self, reason: str) -> None:
        with self.lock:
            self.failure = reason
            parts, self.parts = self.parts, []
        for part in parts:
            part.fail(reason)


@final
class Parts:
    """The file copies of one `HostCache.files` call, in submission order."""

    def __init__(self, parts: list[Part]) -> None:
        self.parts = parts
        # The parts that ended, a prefix in submission order: each check resumes after it.
        self.ended = 0

    def done(self, wait: bool = False) -> bool:
        parts = self.parts
        while self.ended < len(parts) and (parts[self.ended].ended.is_set() or wait):
            if wait:
                _ = parts[self.ended].ended.wait()
            self.ended += 1
        if self.ended < len(parts):
            return False
        failure = next((part.failure for part in self.parts if part.failure is not None), None)
        if failure is not None:
            raise OSError(str(failure)) from failure
        return True

    @property
    def failed(self) -> list[int]:
        return [at for at, part in enumerate(self.parts) if part.failure is not None]


@final
class Timings:
    """The trace of file stores: one line a store, its wall time at the end, then its queue wait,
    open, write and publish in microseconds."""

    def __init__(self, path: Path) -> None:
        self.lock = threading.Lock()
        self.log = path.open("a", buffering=1)

    def write(
        self, queued: float, began: float, opened: float, written: float, ended: float
    ) -> None:
        steps = (began - queued, opened - began, written - opened, ended - written)
        line = f"store {time.time():.3f} " + " ".join(f"{1e6 * step:.0f}" for step in steps) + "\n"
        with self.lock:
            _ = self.log.write(line)


@final
class Files:
    """A cache's file copies and the threads that move them, loads and stores on threads of their
    own: a request waits for its loads, and nothing waits for a store but its slot's next use. A
    dropper thread starts each stored file's writeback `WRITEBACK` seconds after its store and drops
    its cached pages `DROP` seconds after it, waiting for no device. Each store's timings go to
    `parts-<pid>.log` in the `trace` directory."""

    def __init__(self, trace: Path | None = None) -> None:
        self.lock = threading.Lock()
        self.loads: queue.SimpleQueue[Part] = queue.SimpleQueue()
        self.stores: queue.SimpleQueue[Part] = queue.SimpleQueue()
        # Each kind's threads, stores' by `True`, started as parts of that kind arrive.
        self.threads = {False: 0, True: 0}
        # Each finished store's file and when its store ended, for the dropper thread.
        self.written: queue.SimpleQueue[tuple[float, str]] = queue.SimpleQueue()
        self.trace = None if trace is None else Timings(trace / f"parts-{os.getpid()}.log")

    def submit(self, parts: list[Part]) -> None:
        for part in parts:
            (self.stores if part.store else self.loads).put(part)
        with self.lock:
            for store, limit in ((False, LOAD_THREADS), (True, STORE_THREADS)):
                arrived = sum(part.store == store for part in parts)
                wanted = min(limit, self.threads[store] + arrived)
                if store and self.threads[store] == 0 < wanted:
                    threading.Thread(target=self.drop, name="kv-drop", daemon=True).start()
                while self.threads[store] < wanted:
                    work = self.store if store else self.load
                    threading.Thread(target=work, name="kv-file", daemon=True).start()
                    self.threads[store] += 1

    def store(self) -> None:
        while True:
            part = self.stores.get()
            part.move(self.trace)
            if part.kept is not None:
                self.written.put((time.monotonic(), part.kept))

    def load(self) -> None:
        # The thread's page-aligned buffer of direct reads.
        bounce: mmap.mmap | None = None
        while True:
            part = self.loads.get()
            if part.direct and not hasattr(part.slot, "read_from_file"):
                size = part.size
                if bounce is None or len(bounce) < size:
                    bounce = mmap.mmap(-1, max(size, ALIGNMENT))
                part.move(self.trace, bounce)
            else:
                part.move(self.trace, None)

    def drop(self) -> None:
        # Stored files whose writeback started, in store order, with when their store ended.
        started: collections.deque[tuple[float, str]] = collections.deque()
        while True:
            due = started[0][0] + DROP if started else None
            try:
                ended, path = self.written.get(
                    timeout=None if due is None else max(0.0, due - time.monotonic())
                )
            except queue.Empty:
                settle(started.popleft()[1], evict)
                continue
            # The drops due before this file's writeback starts.
            while started and started[0][0] + DROP <= ended + WRITEBACK:
                time.sleep(max(0.0, started[0][0] + DROP - time.monotonic()))
                settle(started.popleft()[1], evict)
            time.sleep(max(0.0, ended + WRITEBACK - time.monotonic()))
            settle(path, writeback)
            started.append((ended, path))


def writeback(fd: int) -> None:
    """Starts writing back the dirty pages of the file at `fd`."""
    _ = LIBC.sync_file_range(fd, ctypes.c_longlong(0), ctypes.c_longlong(0), START)


def evict(fd: int) -> None:
    """Drops the written-back pages of the file at `fd` from the page cache."""
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
