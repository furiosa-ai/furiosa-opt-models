"""The names created or renamed in a directory, and the names it holds, as inotify reports them.

A process holds one watch: a shared tier owner's, or else the connector scheduler's. Without an
inotify instance (the host's per-user limit), the watch answers from the directory itself and
reports no new names. The names the directory holds start from one listing and follow each new name
and removal; after an overflow of the event queue the watch lists the directory again, and asks the
directory itself until then.
"""

from __future__ import annotations

import array
import ctypes
import fcntl
import os
import select
import struct
import termios
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Final, final

from vllm.logger import logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

IN_MOVED_FROM: Final = 0x40
IN_MOVED_TO: Final = 0x80
IN_CREATE: Final = 0x100
IN_DELETE: Final = 0x200
IN_Q_OVERFLOW: Final = 0x4000
IN_CLOEXEC: Final = 0o2000000
# The names a watch keeps, the newest last.
KEPT: Final = 1 << 18
EVENT: Final = struct.Struct("iIII")


@final
class Published:
    """The names created or renamed in `directory` since the watch began, the last `KEPT` of them;
    with no inotify instance, the names the directory holds. The watch's thread passes each new name
    to `notify`."""

    def __init__(self, directory: Path, notify: Callable[[str], None] | None = None) -> None:
        self.directory = directory
        self.notify = notify
        self.names: OrderedDict[str, None] = OrderedDict()
        # The names the directory holds, once a listing of it stands.
        self.present: set[str] = set()
        self.listed = False
        # Batches of events the watch's thread took from inotify and has yet to apply.
        self.reading = 0
        # The new names since the last `fresh`, once a reader asks for them.
        self.pending: list[str] | None = None
        self.lock = threading.Lock()
        self.fd: int | None = None
        libc = ctypes.CDLL(None, use_errno=True)
        fd = libc.inotify_init1(IN_CLOEXEC)
        mask = IN_CREATE | IN_MOVED_TO | IN_MOVED_FROM | IN_DELETE
        if fd >= 0 and libc.inotify_add_watch(fd, os.fsencode(directory), mask) < 0:
            os.close(fd)
            fd = -1
        if fd < 0:
            logger.warning(
                "no inotify watch of %s (%s): hand-offs look for their records in the directory",
                directory,
                os.strerror(ctypes.get_errno()),
            )
            return
        self.fd = fd
        self.woken, self.wake = os.pipe2(os.O_CLOEXEC)
        self.thread = threading.Thread(target=self.read, name="kv-published", daemon=True)
        self.thread.start()

    def read(self) -> None:
        assert self.fd is not None
        poller = select.poll()
        poller.register(self.fd, select.POLLIN)
        poller.register(self.woken, select.POLLIN)
        # Events after the watch begins follow the listing, so its names end as the directory's.
        self.scan()
        while True:
            if any(fd == self.woken for fd, _ in poller.poll()):
                return
            with self.lock:
                self.reading += 1
            try:
                data = os.read(self.fd, 1 << 16)
                events: list[tuple[int, str]] = []
                at = 0
                while at < len(data):
                    _, mask, _, size = EVENT.unpack_from(data, at)
                    at += EVENT.size
                    events.append((mask, data[at : at + size].rstrip(b"\0").decode()))
                    at += size
                self.apply(events)
            finally:
                with self.lock:
                    self.reading -= 1

    def apply(self, events: list[tuple[int, str]]) -> None:
        """Takes inotify `events`, each a mask and a name: an overflow lists the directory again."""
        new: list[str] = []
        overflow = False
        with self.lock:
            for mask, name in events:
                if mask & IN_Q_OVERFLOW:
                    overflow = True
                elif name.endswith(".tmp"):
                    continue
                elif mask & (IN_CREATE | IN_MOVED_TO):
                    self.names[name] = None
                    self.present.add(name)
                    new.append(name)
                    if self.pending is not None:
                        self.pending.append(name)
                elif mask & (IN_MOVED_FROM | IN_DELETE):
                    self.present.discard(name)
            while len(self.names) > KEPT:
                _ = self.names.popitem(last=False)
            listed = self.listed
        if overflow or not listed:
            self.scan()
        if self.notify is not None:
            for name in new:
                self.notify(name)

    def scan(self) -> None:
        """Lists the directory: the names it holds from now on."""
        with os.scandir(self.directory) as entries:
            present = {entry.name for entry in entries if not entry.name.endswith(".tmp")}
        with self.lock:
            self.present = present
            self.listed = True

    def drop(self, name: str) -> None:
        """Takes out `name` ahead of its removal by this process."""
        with self.lock:
            self.present.discard(name)

    def keep(self, name: str) -> None:
        """Takes back `name`, which a removal of this process left in the directory."""
        with self.lock:
            self.present.add(name)

    def behind(self) -> bool:
        """Whether the directory may hold names the watch has not applied: events wait in inotify's
        queue or on the watch's thread, or no listing stands."""
        if self.fd is None:
            return True
        queued = array.array("i", [0])
        try:
            _ = fcntl.ioctl(self.fd, termios.FIONREAD, queued)
        except OSError:
            return True
        with self.lock:
            return queued[0] > 0 or self.reading > 0 or not self.listed

    def holds(self, name: str) -> bool | None:
        """Whether the directory holds `name`, `None` while no listing of it stands."""
        with self.lock:
            return name in self.present if self.listed else None

    def seen(self, names: Iterable[str]) -> bool:
        """Whether any of `names` was created or renamed in the directory."""
        if self.fd is None:
            return any(os.path.exists(self.directory / name) for name in names)
        with self.lock:
            return any(name in self.names for name in names)

    def fresh(self) -> list[str]:
        """The new names in the directory since the last call; the first call starts."""
        with self.lock:
            names, self.pending = self.pending or [], []
        return names

    def close(self) -> None:
        """Ends the watch and releases its inotify instance."""
        if self.fd is None:
            return
        _ = os.write(self.wake, b"\0")
        self.thread.join()
        for fd in (self.fd, self.woken, self.wake):
            os.close(fd)
        self.fd = None
