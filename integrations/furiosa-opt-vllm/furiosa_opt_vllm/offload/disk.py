"""Filesystem chunks published only after successful engine-owned I/O.

A private tier keeps its chunks in its own directory. A shared tier (`shared=True`) keeps them in
`root_dir` itself, a file a key named by the key, so instances that read the same root find each
other's chunks: a store lands under a temporary name and takes its key's name once its copy ends,
unless a file holds that name already, and an instance evicts only the files it holds as its own.

- The instance that `owns` a shared tier adopts each file another instance writes by a link of its
  own, as its name appears, its engine idle too, or when it finds it: the file counts against the
  owner's capacity and keeps its name for every instance, and its writer hands it over when it
  evicts. An instance removes only a file no other link holds.
- The owner's eviction passes over the chunks its host tier holds; another instance's goes oldest
  first.
- A `whole` tier evicts its windowed groups' states below each request's `End` first, least recent
  first, and the other chunks after them.
- Unless `max_bytes` caps a tier, it takes its server preset's share of its filesystem's free bytes
  and the bytes the tier already holds, less `KEPT`, as the server starts.
- The instance that `owns` a shared tier empties it at its start and at its end, its death too.
"""

from __future__ import annotations

import contextlib
import errno
import itertools
import os
import queue
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, final

from typing_extensions import override
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LookupResult,
    Medium,
    OffloadingSpec,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    SecondaryTierManager,
    SecondaryTierRequestContext,
    TransferJob,
)

from furiosa_opt_vllm.admission import Preset
from furiosa_opt_vllm.offload.watch import Published
from furiosa_opt_vllm.offload.worker import Copy, Landing

logger = init_logger(__name__)

# The share of its filesystem's room an fs tier takes on each preset's server, and the bytes an
# uncapped tier leaves its filesystem's other writers.
SHARES: Final[dict[Preset | None, float]] = {Preset.PREFILL: 0.94, Preset.DECODE: 0.06, None: 1.0}
KEPT: Final = 75 * 10**9
# The directory under a shared tier's root that holds its owner's links to the files it adopted.
ADOPTED: Final = ".adopted"


class Host(Protocol):
    @property
    def block(self) -> int: ...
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


@final
@dataclass(frozen=True, slots=True)
class End:
    """Where a resume reads a request's prompt back: `at`, the last multiple of `alignment` below
    its last token. The `windowed` groups' states there and at each multiple of vLLM's
    `retention` interval (none at 0, every state at `None`) are the ones later requests resume
    from."""

    at: int
    windowed: frozenset[int]
    alignment: int
    retention: int | None

    def below(self, key: OffloadKey, position: int) -> bool:
        """Whether the chunk of `key`, which ends at `position`, holds a windowed group's state
        below `at` at no retention point."""
        if self.retention is None or get_offload_group_idx(key) not in self.windowed:
            return False
        point = -(-position // self.alignment) * self.alignment
        return point < self.at and not (self.retention and point % self.retention == 0)


@dataclass(frozen=True, slots=True)
class Early:
    """A store whose file write started before its job: part `at` of `copy` writes `path` from host
    slot `slot` and publishes it at `name`."""

    copy: Copy
    at: int
    path: str
    name: str
    slot: int
    context: ReqContext | None


@final
class Batches:
    """Parts of other copies, one a key: done once each of those copies is, raising then if one of
    these parts failed."""

    def __init__(self, sources: list[tuple[Copy, int]]) -> None:
        self.sources = sources
        # The copies not yet done, each once, in their first part's order.
        self.pending = list(dict.fromkeys(copy for copy, _ in sources))

    def done(self, wait: bool = False) -> bool:
        for at, copy in enumerate(self.pending):
            try:
                if not copy.done(wait):
                    del self.pending[:at]
                    return False
            except OSError:
                continue
        self.pending.clear()
        if self.failed:
            raise OSError("a file copy failed")
        return True

    @property
    def failed(self) -> list[int]:
        failures = {id(copy): set(copy.failed) for copy, _ in self.sources}
        return [at for at, (copy, part) in enumerate(self.sources) if part in failures[id(copy)]]


def renamed(copy: Copy, part: int) -> float | None:
    """When part `part` of a host's file copy took its name, if the copy records it."""
    parts = getattr(copy, "parts", None)
    return getattr(parts[part], "renamed", None) if parts is not None else None


def taken(copy: Copy, part: int) -> bool:
    """Whether another file held the name of part `part` of a host's file copy first."""
    parts = getattr(copy, "parts", None)
    return parts is not None and getattr(parts[part], "taken", False)


def identity(copy: Copy, part: int) -> tuple[int, int] | None:
    """The inode and modification time of the file part `part` of a host's file copy published."""
    parts = getattr(copy, "parts", None)
    return getattr(parts[part], "identity", None) if parts is not None else None


def failure(copy: Copy, part: int) -> OSError | None:
    """The error part `part` of a host's file copy failed with, if the copy records it."""
    parts = getattr(copy, "parts", None)
    return getattr(parts[part], "failure", None) if parts is not None else None


def still(path: str, made: tuple[int, int] | None) -> os.stat_result | None:
    """The file at `path` while it is the file whose inode and modification time `made` names,
    `None` once it went or another file took its name."""
    try:
        found = os.stat(path)
    except FileNotFoundError:
        return None
    return found if made is None or (found.st_ino, found.st_mtime_ns) == made else None


def named(name: str) -> OffloadKey | None:
    """The key whose published file a shared tier's `name` is, `None` for a temporary or other
    file."""
    if "." in name:
        return None
    try:
        return OffloadKey(bytes.fromhex(name))
    except ValueError:
        return None


@dataclass(slots=True)
class Admission:
    """Host residency and outstanding reads stay fixed while one store offers its keys."""

    below_protected: bool = False


@dataclass(frozen=True, slots=True)
class Job:
    """A job's file copies: the part of `copy` at a key's index moves its file at that path."""

    store: bool
    keys: list[OffloadKey]
    paths: list[str]
    copy: Copy
    skipped: bool
    # Each store's published path, which its temporary file at `paths` takes once its copy ends.
    names: list[str]
    # The request a store job came from, for the tier log.
    context: ReqContext | None = None


def budget(root: Path, held: int) -> int:
    """The bytes the tiers on `root`'s filesystem may take: the bytes it gives an unprivileged
    writer and the `held` bytes a tier there already holds, less `KEPT`."""
    stat = os.statvfs(root)
    return stat.f_bavail * stat.f_frsize + held - KEPT


def size(root: Path) -> int:
    """The bytes of the files under `root`, a file of several links once."""
    total = 0
    counted: set[int] = set()
    for directory, _, names in os.walk(root):
        for name in names:
            try:
                held = os.stat(os.path.join(directory, name))
            except FileNotFoundError:
                continue
            if held.st_ino not in counted:
                counted.add(held.st_ino)
                total += held.st_size
    return total


def clear(root: Path) -> None:
    """Removes every file and directory under `root`."""
    for entry in os.scandir(root):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path, ignore_errors=True)
        else:
            Path(entry.path).unlink(missing_ok=True)


def detach(script: str, directory: Path) -> int:
    """A pipe end whose close runs the shell `script` over `directory` (`$0`) in a detached process:
    on the holder's close or its death."""
    reader, lease = os.pipe()
    try:
        _ = subprocess.run(
            ["setsid", "--fork", "sh", "-c", f"cat; exec {script}", directory],
            stdin=reader,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    finally:
        os.close(reader)
    return lease


@final
class Disk(SecondaryTierManager):
    medium = Medium.STORAGE

    def __init__(
        self,
        spec: OffloadingSpec,
        host: Host,
        holds: Callable[[OffloadKey], bool],
        *,
        root_dir: str,
        max_bytes: int | None = None,
        shared: bool = False,
        whole: bool = False,
        preset: Preset | None = None,
        owns: bool = False,
        checkpoint_windows: bool = False,
        direct_read: bool = True,
        trace: Path | None = None,
    ) -> None:
        super().__init__(spec, memoryview(b""), "fs")
        root = Path(root_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"disk root is not an existing directory: {root}")
        self.shared = shared
        self.direct_read = direct_read
        self.capacity_probe = None
        # The part of this tier's temporary file names that no other tier's share.
        self.tag = f"{os.getpid()}-{secrets.token_hex(4)}"
        self.owns = owns
        # A tier keeping each request's whole prefix refreshes held chunks with no host copy
        # (`Tiering.prepare_store`), and stores missing ones again.
        self.whole = whole
        self.checkpoint_windows = checkpoint_windows and shared and owns and whole
        # Keys whose files another instance wrote: this one reads them and never removes them.
        self.foreign: set[OffloadKey] = set()
        # A shared tier's own files, least recently stored or read first: its eviction candidates.
        # Each is the inode and modification time of its file, unique across names.
        self.own: OrderedDict[OffloadKey, tuple[int, int] | None] = OrderedDict()
        # Shared-tier misses, publishes, removals and foreign hits (`take`), one line each.
        logs = trace / f"tier-{os.getpid()}.log" if shared and trace is not None else None
        self.log = None if logs is None else logs.open("a", buffering=1)
        # Keys the tier has held, distinguishing a re-store of a removed chunk from a first write.
        self.seen: set[OffloadKey] = set()
        # This minute's refreshed, restored and newly written chunk counts; logged once a minute.
        self.counts: Counter[str] = Counter()
        self.minute = int(time.time() // 60)
        self.host = host
        self.holds = holds
        if max_bytes is None:
            room = budget(root, size(root) if shared else 0)
            share = SHARES[preset]
            self.capacity = int(share * room)
            logger.info(
                "%s fs tier at %s holds at most %.1f GB, %.2f of %.1f GB",
                "Shared" if shared else "Private",
                root,
                self.capacity / 1e9,
                share,
                room / 1e9,
            )
        else:
            self.capacity = max_bytes
            logger.info(
                "%s fs tier at %s holds at most %.1f GB, its max_bytes",
                "Shared" if shared else "Private",
                root,
                self.capacity / 1e9,
            )
        if self.capacity <= 0:
            raise ValueError(f"the fs tier at {root} has no room: free its disk or set max_bytes")
        self.index: OrderedDict[OffloadKey, str] = OrderedDict()
        # A whole tier's own chunks of a windowed state below their request's `End`, least recent
        # first: its first eviction candidates.
        self.below: OrderedDict[OffloadKey, None] = OrderedDict()
        self.jobs: dict[int, Job] = {}
        self.writing: set[OffloadKey] = set()
        # Stores whose file writes started before their job (`early`), by key.
        self.started: dict[OffloadKey, Early] = {}
        self.reading: Counter[OffloadKey] = Counter()
        self.sequence = 0
        # Files to test, in recency order within each priority class. Protected files can
        # leave these queues only when the host reports its removals to this owner.
        self.candidates: (
            tuple[OrderedDict[OffloadKey, None], OrderedDict[OffloadKey, None]] | None
        ) = None
        # vLLM SIGKILLs the engine at shutdown unless given a timeout, so a detached process removes
        # the tier's files once this pipe end closes: on shutdown or when the engine dies.
        self.lease: int | None = None
        # The watch of a shared tier's directory, which names its files without a stat.
        self.watch: Published | None = None
        if shared:
            if owns:
                clear(root)
                self.lease = detach('find "$0" -mindepth 1 -delete', root)
            self.directory = root
            self.prefix = f"{root}{os.sep}"
            self.adopted = f"{root}{os.sep}{ADOPTED}{os.sep}"
            # The evicted names the deleter thread has yet to remove, with the owner's links to
            # their files: each is gone to this tier.
            self.evicting: set[str] = set()
            self.doomed: queue.SimpleQueue[tuple[str, tuple[int, int] | None, str | None]] = (
                queue.SimpleQueue()
            )
            threading.Thread(target=self.delete, name="kv-deleter", daemon=True).start()
            if owns:
                (root / ADOPTED).mkdir()
                # The owner's watch also names the files other instances publish, and links each as
                # it appears: the engine loop may idle.
                self.watch = Published(root, self.link)
                _ = self.watch.fresh()
            return
        self.directory = Path(tempfile.mkdtemp(prefix="kv-", dir=root))
        self.lease = detach('rm -rf -- "$0"', self.directory)
        # A new chunk's file is the next sequence number in the directory.
        self.prefix = f"{self.directory}{os.sep}"

    def delete(self) -> None:
        while True:
            path, made, kept = self.doomed.get()
            if self.remove(path, made, kept) and self.watch is not None:
                self.watch.keep(path.removeprefix(self.prefix))
            self.evicting.discard(path)

    def remove(self, path: str, made: tuple[int, int] | None, kept: str | None) -> bool:
        """Removes the evicted name `path` while it names this tier's file `made`, the owner's file
        or one no other link holds, then the owner's link `kept` to it; whether a file still holds
        the name."""
        found = still(path, made)
        if found is not None and (self.owns or found.st_nlink == 1):
            Path(path).unlink(missing_ok=True)
            left = False
        else:
            left = os.path.exists(path)
        if kept is not None:
            Path(kept).unlink(missing_ok=True)
        return left

    def discard(
        self, path: str, made: tuple[int, int] | None = None, held: str | None = None
    ) -> None:
        """Takes the file at `path` out of the tier: a private tier removes it at once, a shared
        tier's deleter thread removes the name `path` and the owner's link `held` to it."""
        if not self.shared:
            Path(path).unlink(missing_ok=True)
            return
        self.evicting.add(path)
        if self.watch is not None:
            self.watch.drop(path.removeprefix(self.prefix))
        self.doomed.put((path, made, None if held in (None, path) else held))

    def name(self, key: OffloadKey) -> str:
        """A shared tier's published path of `key`."""
        return f"{self.prefix}{bytes(key).hex()}"

    def note(
        self,
        event: str,
        key: OffloadKey,
        context: ReqContext | None = None,
        at: float | None = None,
    ) -> None:
        if self.log is not None:
            where = (
                ""
                if context is None
                else (
                    f" {context.req_id} {context._offload_key_positions.get(key, -1)}"  # pyright: ignore[reportPrivateUsage]
                )
            )
            _ = self.log.write(
                f"{event} {time.time() if at is None else at:.3f} {bytes(key).hex()}{where}\n"
            )

    def found(self, key: OffloadKey, *, strict: bool = False) -> bool:
        """Whether a shared tier's file of `key` exists, taking a new one from another instance; a
        file that left, its writer's own too, leaves the index. The watch's listing answers while
        it stands; with `strict`, a name it lacks is looked up on disk while it lags the
        directory."""
        if not self.shared:
            return False
        path = self.name(key)
        hex_key = path.removeprefix(self.prefix)
        if path in self.evicting:
            return False
        held = None if self.watch is None else self.watch.holds(hex_key)
        if held is None or strict and not held and self.watch is not None and self.watch.behind():
            held = os.path.exists(path)
        if not held:
            if key in self.foreign or key in self.own and not self.owns:
                _ = self.forget(key)
                self.note("gone", key)
            return False
        if key not in self.index:
            if self.owns:
                return self.adopt(key, path)
            self.take(key, path)
            self.seen.add(key)
        return True

    def adopt(self, key: OffloadKey, path: str) -> bool:
        """Holds another instance's file of `key` at `path` as the owner's, by its link in the
        owner's directory, unless it is evicting the file; whether it took it."""
        if path in self.evicting:
            return False
        kept = f"{self.adopted}{bytes(key).hex()}"
        # The watch's thread may have linked it first, its name gone since.
        with contextlib.suppress(FileExistsError, FileNotFoundError):
            os.link(path, kept)
        found = still(kept, None)
        if found is None:
            return False
        self.hold(key, kept, own=True, made=(found.st_ino, found.st_mtime_ns))
        self.seen.add(key)
        self.note("adopt", key)
        return True

    def start_candidates(self) -> None:
        self.candidates = (
            OrderedDict.fromkeys(self.below),
            OrderedDict.fromkeys(key for key in self.own if key not in self.below),
        )

    def revisit(self, key: OffloadKey) -> None:
        """Offer a newly owned file or one released by a reader or the host."""
        if self.candidates is not None and key in self.own:
            self.candidates[0 if key in self.below else 1][key] = None

    def hold(
        self, key: OffloadKey, path: str, *, own: bool, made: tuple[int, int] | None = None
    ) -> None:
        """Indexes the file of `key` at `path`, one of the tier's own when `own`, published as
        `made`."""
        self.index[key] = path
        if own:
            self.own[key] = made
            self.revisit(key)
            if self.capacity_probe is not None:
                self.capacity_probe.held(key)

    def take(self, key: OffloadKey, path: str) -> None:
        """Indexes another instance's file of `key` at `path`."""
        self.index[key] = path
        self.foreign.add(key)

    def hand(self, key: OffloadKey) -> None:
        """Hands the tier's own file of `key` to the owner that adopted it."""
        del self.own[key]
        _ = self.below.pop(key, None)
        self.foreign.add(key)
        self.note("hand", key)

    def forget(self, key: OffloadKey) -> str | None:
        """Takes `key` out of the tier; the path its file had."""
        if self.candidates is not None:
            self.candidates[0 if key in self.below else 1].pop(key, None)
        _ = self.own.pop(key, None)
        _ = self.below.pop(key, None)
        self.foreign.discard(key)
        return self.index.pop(key, None)

    def use(self, key: OffloadKey) -> None:
        """Marks `key`, which the tier holds, as just used."""
        self.index.move_to_end(key)
        if self.capacity_probe is not None:
            self.capacity_probe.touch(key)
        if self.candidates is not None:
            order = self.candidates[0 if key in self.below else 1]
            if key in order:
                order.move_to_end(key)
        if key in self.own:
            self.own.move_to_end(key)
        if key in self.below:
            self.below.move_to_end(key)

    def rank(self, key: OffloadKey, context: ReqContext | None) -> None:
        """Puts the tier's new file of `key` among its first eviction candidates when it holds a
        windowed state below its request's `End`."""
        if not self.whole or context is None:
            return
        end = context.get_state(End)
        position = context.get_offload_key_position(key)
        if end is not None and position is not None and end.below(key, position):
            self.below[key] = None
            if self.capacity_probe is not None:
                self.capacity_probe.rank(key)
            if self.candidates is not None:
                self.candidates[1].pop(key, None)
                self.revisit(key)

    def land(
        self,
        key: OffloadKey,
        path: str,
        name: str,
        context: ReqContext | None,
        copy: tuple[Copy, int],
    ) -> None:
        """Indexes a finished store of `key` that part `copy` of a host's file copy wrote at `path`:
        a private tier's file, the file it published at `name`, or the file another instance
        published there first."""
        if path == name:
            self.hold(key, name, own=False)
            self.rank(key, context)
        elif taken(*copy):
            if self.owns:
                _ = self.adopt(key, name)
            else:
                self.take(key, name)
        else:
            self.note("publish", key, context, renamed(*copy))
            self.hold(key, name, own=True, made=identity(*copy))
            self.rank(key, context)
        self.seen.add(key)

    def link(self, name: str) -> None:
        """Links the file another instance published as `name` into the owner's directory, on the
        watch's thread; the next `landed` holds the link."""
        key = named(name)
        path = f"{self.prefix}{name}"
        if key is None or key in self.writing or key in self.index or path in self.evicting:
            return
        try:
            os.link(path, f"{self.adopted}{name}")
        except OSError:
            return

    def landed(self) -> None:
        """Adopts the files other instances published into the tier since the last call."""
        if not self.owns or self.watch is None:
            return
        for name in self.watch.fresh():
            key = named(name)
            if key is None or key in self.index or key in self.writing or key in self.started:
                continue
            _ = self.adopt(key, f"{self.prefix}{name}")

    def alone(self, key: OffloadKey) -> bool:
        """Whether this tier's own file of `key` is still its alone: no owner's link holds it, and
        no other file took its name."""
        found = still(self.index[key], self.own[key])
        return found is not None and found.st_nlink == 1

    def has(self, key: OffloadKey) -> bool:
        """Whether a shared tier holds a file of `key` or is writing one."""
        return (
            key in self.writing
            or (key in self.index and key not in self.foreign)
            or self.found(key)
        )

    def refresh(self, keys: list[OffloadKey]) -> None:
        """Marks `keys`, which the tier holds, as just used: a store of them copies nothing."""
        for key in keys:
            if key in self.own:
                self.use(key)
        self.tally("touched", len(keys))

    def tally(self, kind: str, count: int) -> None:
        """Adds `count` to this minute's `kind`, logging the last minute's counts once it ends."""
        minute = int(time.time() // 60)
        if minute != self.minute:
            if self.log is not None and self.counts:
                counts = self.counts
                _ = self.log.write(
                    f"count {60 * self.minute} touched {counts['touched']}"
                    f" restored {counts['restored']} written {counts['written']}\n"
                )
            self.counts.clear()
            self.minute = minute
        self.counts[kind] += count

    @override
    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        return SecondaryTierRequestContext(
            OffloadPolicy.REQUEST_LEVEL if self.whole else OffloadPolicy.CHUNK_LEVEL
        )

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        # A shared tier's writer checks its own files too: the owner may have evicted them.
        trusted = key not in self.foreign and (self.owns or not self.shared)
        if (
            key in self.index
            and (trusted or self.found(key))
            or (key not in self.writing and self.found(key))
        ):
            if key in self.foreign:
                self.note("take", key, req_context)
            return LookupResult.HIT
        if key in self.writing:
            return LookupResult.RETRY
        self.note("miss", key, req_context)
        return LookupResult.MISS

    def admit(
        self, key: OffloadKey, batch: Admission | None = None, context: ReqContext | None = None
    ) -> tuple[str, str] | str | None:
        """The path a new file of `key` takes and its published name, with room made for it; `None`
        when the tier holds or is writing `key`, else why it takes no file: `"full"` or
        `"evicting"`. Its caller calls `landed` first, once for all its keys."""
        index, writing = self.index, self.writing
        if key in self.own:
            # A store of a chunk the tier already holds refreshes its file's recency.
            self.use(key)
            return None
        # Admission asks the directory: a name the watch has not applied may already hold a file.
        if key in index or key in writing or self.found(key, strict=True):
            return None
        if self.shared and self.name(key) in self.evicting:
            # A new file of `key` waits until the deleter removes the evicted one.
            if self.capacity_probe is not None:
                self.capacity_probe.counters["unpublished_evicting_offers"] += 1
            return "evicting"
        if self.checkpoint_windows and context is not None:
            end = context.get_state(End)
            position = context.get_offload_key_position(key)
            if end is not None and position is not None and end.below(key, position):
                return "interior"
        # The chunks the tier holds within its capacity.
        room = self.capacity // self.host.block
        # A full tier's evicted file takes the new chunk in place: removing it here would wait for
        # the filesystem journal, on the scheduler's thread.
        reused: str | None = None
        while len(index) - len(self.foreign) + len(writing) >= room:
            victim = self._victim(batch)
            if victim is None:
                break
            made = self.own.get(victim)
            path = self.forget(victim)
            self.note("evict", victim)
            if self.shared and path is not None:
                self.discard(self.name(victim), made, path)
                continue
            if reused is not None:
                self.discard(reused)
            reused = path
        if len(index) - len(self.foreign) + len(writing) >= room:
            if reused is not None:
                Path(reused).unlink(missing_ok=True)
            if self.capacity_probe is not None:
                self.capacity_probe.counters["unpublished_full_offers"] += 1
            return "full"
        if self.shared:
            name = self.name(key)
            path = f"{name}.{self.tag}.tmp"
        else:
            if reused is None:
                self.sequence += 1
                reused = f"{self.prefix}{self.sequence}"
            name = path = reused
        writing.add(key)
        if self.capacity_probe is not None:
            self.capacity_probe.offer(key)
        self.tally("restored" if key in self.seen else "written", 1)
        return path, name

    def files(
        self,
        slots: list[int],
        paths: list[str],
        names: list[str],
        landings: list[Landing] | None = None,
    ) -> Copy:
        """Host file stores of `slots`; a shared tier's files take their names once written."""
        if not self.shared:
            return self.host.files(slots, paths, True)
        return self.host.files(slots, paths, True, names, landings)

    def early(self, keys: list[OffloadKey], slots: list[int], context: ReqContext | None) -> None:
        """Start file stores of `keys` from host `slots` filled by this step's device-to-host copy;
        each file is written once that copy ends and `submit_store` takes it."""
        if not self.shared:
            return
        chosen: list[tuple[OffloadKey, int, str, str]] = []
        self.landed()
        batch = Admission()
        for key, slot in zip(keys, slots, strict=True):
            admitted = self.admit(key, batch, context)
            if isinstance(admitted, tuple):
                chosen.append((key, slot, *admitted))
        if not chosen:
            return
        taken = [slot for _, slot, _, _ in chosen]
        copy = self.files(
            taken,
            [path for *_, path, _ in chosen],
            [name for *_, name in chosen],
            self.host.expect(taken),
        )
        for at, (key, slot, path, name) in enumerate(chosen):
            self.started[key] = Early(copy, at, path, name, slot, context)

    def settle(self, keys: Iterable[OffloadKey], success: bool) -> None:
        """Ends the early stores of `keys` that no store job took: published once written when their
        host store succeeded, else cancelled and removed."""
        left = [(key, self.started.pop(key)) for key in keys if key in self.started]
        if not left:
            return
        # A slot whose device-to-host copy was never submitted writes nothing.
        self.host.cancel([early.slot for _, early in left])
        for key, early in left:
            try:
                _ = early.copy.done(True)
            except OSError:
                pass
            copy = (early.copy, early.at)
            if early.at in early.copy.failed:
                self.lose(key, early.path, True, failure(*copy), early.context)
            elif success:
                self.land(key, early.path, early.name, early.context, copy)
            elif renamed(*copy) is not None:
                # The store published its file, which goes as an evicted one.
                self.discard(early.name, identity(*copy))
            self.writing.discard(key)
            if self.capacity_probe is not None:
                self.capacity_probe.dropped(key)

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        keys: list[OffloadKey] = []
        paths: list[str] = []
        names: list[str] = []
        sources: list[tuple[Copy, int] | None] = []
        fresh: list[tuple[int, int]] = []
        skipped = False
        given: list[int] = job_metadata.chunk_ids.tolist()
        self.landed()
        batch = Admission()
        for key, slot in zip(job_metadata.keys, given, strict=True):
            early = self.started.pop(key, None)
            if early is not None:
                keys.append(key)
                paths.append(early.path)
                names.append(early.name)
                sources.append((early.copy, early.at))
                continue
            admitted = self.admit(key, batch, job_metadata.req_context)
            if isinstance(admitted, str):
                skipped = True
                self.note(f"skip-{admitted}", key, job_metadata.req_context)
            if not isinstance(admitted, tuple):
                continue
            fresh.append((len(keys), slot))
            keys.append(key)
            paths.append(admitted[0])
            names.append(admitted[1])
            sources.append(None)
        copy = self.files(
            [slot for _, slot in fresh],
            [paths[at] for at, _ in fresh],
            [names[at] for at, _ in fresh],
        )
        for part, (at, _) in enumerate(fresh):
            sources[at] = (copy, part)
        batches = Batches([source for source in sources if source is not None])
        self.jobs[job_metadata.job_id] = Job(
            True, keys, paths, batches, skipped, names, job_metadata.req_context
        )

    def _victim(self, batch: Admission | None = None) -> OffloadKey | None:
        """The least recent chunk no load reads and the primary tier does not hold, of the chunks
        `below` first. The chunks it passes are in use and move to the recent end, so the next
        eviction does not walk past them again: a disk entry moves only when a load reads it, so the
        host tier's long-lived chunks would otherwise gather at the least recent end.

        A shared tier's owner passes over the chunks its host tier holds too. Another instance goes
        oldest first and hands each file the owner adopted to the owner as it meets it."""
        if self.candidates is not None:
            for order in self.candidates:
                while order:
                    key = next(iter(order))
                    if not self.reading.get(key) and not self.holds(key):
                        return key
                    del order[key]
            return None
        if self.shared:
            # The chunks over the room that handing adopted files over must take.
            held = len(self.index) - len(self.foreign) + len(self.writing)
            left = held - self.capacity // self.host.block
            passed: list[OffloadKey] = []
            handed: list[OffloadKey] = []
            victim = None
            later = (key for key in self.own if key not in self.below)
            # Once every priority key is protected, the rest of this offer can start at
            # ordinary keys. A later offer rechecks after any host eviction or read completion.
            below = () if batch is not None and batch.below_protected else self.below
            for key in itertools.chain(below, later):
                if self.reading.get(key) or self.owns and self.holds(key):
                    passed.append(key)
                elif not self.owns and not self.alone(key):
                    handed.append(key)
                    if len(handed) > left:
                        break
                else:
                    victim = key
                    break
            if self.owns and batch is not None and victim not in self.below:
                batch.below_protected = True
            for key in handed:
                self.hand(key)
            for key in passed:
                self.own.move_to_end(key)
                if key in self.below:
                    self.below.move_to_end(key)
            return victim
        passed = []
        victim = None
        later = (key for key in self.index if key not in self.below)
        for key in itertools.chain(self.below, later):
            if key not in self.foreign and not self.reading.get(key) and not self.holds(key):
                victim = key
                break
            passed.append(key)
        for key in passed:
            self.index.move_to_end(key)
            if key in self.below:
                self.below.move_to_end(key)
        return victim

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        index = self.index
        keys: list[OffloadKey] = []
        paths: list[str] = []
        slots: list[int] = []
        given: list[int] = job_metadata.chunk_ids.tolist()
        for key, slot in zip(job_metadata.keys, given, strict=True):
            path = index.get(key)
            if path is None:
                continue
            keys.append(key)
            paths.append(path)
            slots.append(slot)
            self.use(key)
        self.reading.update(keys)
        copy = (
            self.host.files(slots, paths, False)
            if self.direct_read
            else self.host.files(slots, paths, False, direct=False)
        )
        self.jobs[job_metadata.job_id] = Job(
            False, keys, paths, copy, len(keys) < len(given), paths
        )

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        results: list[JobResult] = []
        writing = self.writing
        for number, job in self.jobs.items():
            try:
                if not job.copy.done():
                    continue
            except OSError:
                successful, success = self._settle_each(job, set(job.copy.failed)), False
            else:
                # A store job holds each key once, so all of them leave `writing` together.
                if job.store:
                    for at, (key, path, name) in enumerate(
                        zip(job.keys, job.paths, job.names, strict=True)
                    ):
                        self.land(key, path, name, job.context, job.copy.sources[at])
                    writing.difference_update(job.keys)
                else:
                    self.reading.subtract(job.keys)
                    if self.candidates is not None:
                        for key in job.keys:
                            if not self.reading[key]:
                                self.revisit(key)
                                if self.capacity_probe is not None:
                                    self.capacity_probe.revisit(key)
                successful, success = job.keys, not job.skipped
            results.append(JobResult(number, success, None if job.store else successful))
        for result in results:
            del self.jobs[result.job_id]
        return results

    def _settle_each(self, job: Job, failed: set[int]) -> list[OffloadKey]:
        """Publishes or releases each copy of a finished job that has failed copies, and removes
        the file of each failed one; returns the keys whose copies succeeded."""
        successful: list[OffloadKey] = []
        for at, (key, path, name) in enumerate(zip(job.keys, job.paths, job.names, strict=True)):
            source = job.copy.sources[at] if job.store else (job.copy, at)
            if at in failed:
                self.lose(key, path, job.store, failure(*source), job.context)
            else:
                if job.store:
                    self.land(key, path, name, job.context, source)
                successful.append(key)
            if job.store:
                self.writing.remove(key)
            else:
                self.reading[key] -= 1
                if not self.reading[key]:
                    self.revisit(key)
                    if self.capacity_probe is not None:
                        self.capacity_probe.revisit(key)
        return successful

    def lose(
        self,
        key: OffloadKey,
        path: str,
        store: bool,
        error: OSError | None,
        context: ReqContext | None,
    ) -> None:
        """Ends a failed copy of `key` at `path`, a store's or a load's, logging its error: a store
        published nothing and its file goes, a load's key leaves the tier and its file goes as an
        evicted one unless it is gone."""
        if self.capacity_probe is not None:
            self.capacity_probe.failure(key, store)
        number = None if error is None else error.errno
        code = "unknown" if number is None else errno.errorcode.get(number, str(number))
        kind = "store" if store else "load"
        self.note(f"fail-{kind}-{code}", key, context)
        logger.warning_once("A file %s of the fs tier failed with %s", kind, code)
        if store:
            Path(path).unlink(missing_ok=True)
            return
        made, foreign = self.own.get(key), key in self.foreign
        held = self.forget(key)
        if held is not None and not foreign and not isinstance(error, FileNotFoundError):
            self.discard(self.name(key) if self.shared else held, made, held)

    @override
    def has_pending_work(self) -> bool:
        return bool(self.jobs)

    @override
    def drain_jobs(self) -> None:
        for job in self.jobs.values():
            try:
                _ = job.copy.done(True)
            except OSError:
                continue

    @override
    def shutdown(self) -> None:
        self.drain_jobs()
        if self.owns and self.watch is not None:
            self.watch.close()
        if self.log is not None:
            self.log.close()
        if self.lease is not None:
            os.close(self.lease)
            self.lease = None
