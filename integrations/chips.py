"""Dynamic RNGD chip leasing backed by kernel-managed `flock` lock files."""

from __future__ import annotations

import os
import re
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final

if sys.platform == "win32":
    raise OSError("RNGD chip leasing requires POSIX flock")

import fcntl

_NODE: Final = re.compile(r"^npu([0-9]+)mgmt$")
_DEFAULT_DEVICES: Final = Path("/dev/rngd")
_DEFAULT_POOL: Final = Path("/tmp/furiosa-rngd-pool")
_DEFAULT_GATE: Final = Path("/tmp/furiosa-rngd-gate.lock")
_POLL_SECONDS: Final = 0.05


def installed(devices: Path = _DEFAULT_DEVICES) -> tuple[int, ...]:
    """Numerically sorted chip indices exposed under `devices` (default `/dev/rngd`)."""
    if not devices.is_dir():
        return ()
    return tuple(
        sorted(
            int(match.group(1)) for entry in devices.iterdir() if (match := _NODE.match(entry.name))
        )
    )


def visible(chips: Sequence[int]) -> str:
    """Format leased chip indices for `FURIOSA_VISIBLE_CHIPS`."""
    return ",".join(map(str, chips))


def _acquire(
    available: tuple[int, ...], count: int, pool: Path, deadline: float
) -> list[tuple[int, int]]:
    held: list[tuple[int, int]] = []
    try:
        while True:
            for chip in available:
                fd = os.open(pool / f"chip-{chip}.lock", os.O_CREAT | os.O_RDWR, 0o666)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    continue
                held.append((chip, fd))
                if len(held) == count:
                    return held
            for _, fd in held:
                os.close(fd)
            held.clear()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for {count} free RNGD chips")
            time.sleep(_POLL_SECONDS)
    except BaseException:
        for _, fd in held:
            os.close(fd)
        raise


@contextmanager
def open(
    count: int,
    *,
    devices: Path = _DEFAULT_DEVICES,
    pool: Path = _DEFAULT_POOL,
    gate: Path | None = None,
    timeout: float = 600.0,
) -> Generator[tuple[int, ...], None, None]:
    """Open `count` exclusive RNGD chips via FIFO gate + per-chip `flock` locks."""
    if count < 1:
        raise ValueError(f"chip count must be at least 1, got {count}")
    available = installed(devices)
    if len(available) < count:
        raise RuntimeError(f"need {count} RNGD chips, found {len(available)} in {devices}")
    gate_path = (
        gate
        if gate is not None
        else (_DEFAULT_GATE if pool == _DEFAULT_POOL else pool / "gate.lock")
    )
    pool.mkdir(parents=True, exist_ok=True)
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_fd = os.open(gate_path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(gate_fd, fcntl.LOCK_EX)
        held = _acquire(available, count, pool, time.monotonic() + timeout)
    finally:
        os.close(gate_fd)
    try:
        yield tuple(chip for chip, _ in held)
    finally:
        for _, fd in held:
            os.close(fd)
