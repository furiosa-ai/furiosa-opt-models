"""Lease RNGD chips to one test process at a time."""

from __future__ import annotations

import gc
import os
import re
import sys
import time
import traceback
from collections.abc import Generator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass(frozen=True)
class Device:
    """Exclusive RNGD chip allocation coordinated through a host FIFO gate and `flock` pool."""

    DEVICES: ClassVar[Path] = Path("/dev/rngd")
    POOL: ClassVar[Path] = Path("/tmp/furiosa-rngd-pool")
    GATE: ClassVar[Path] = Path("/tmp/furiosa-device.lock")
    POLL: ClassVar[float] = 0.05
    NODE: ClassVar[re.Pattern[str]] = re.compile(r"^npu([0-9]+)mgmt$")

    chips: tuple[int, ...]

    @classmethod
    def installed(cls, devices: Path = DEVICES) -> tuple[int, ...]:
        """Numerically sorted chip indices exposed under `devices`."""
        if not devices.is_dir():
            return ()
        return tuple(
            sorted(
                int(match.group(1))
                for entry in devices.iterdir()
                if (match := cls.NODE.match(entry.name))
            )
        )

    @classmethod
    @contextmanager
    def open(
        cls,
        count: int,
        *,
        devices: Path = DEVICES,
        pool: Path = POOL,
        gate: Path | None = None,
        timeout: float = 600.0,
    ) -> Generator[Device]:
        """Open `count` exclusive RNGD chips via FIFO gate + per-chip `flock` locks."""
        if sys.platform == "win32":
            raise OSError("RNGD chip leasing requires POSIX flock")
        import fcntl

        if count < 1:
            raise ValueError(f"chip count must be at least 1, got {count}")

        available = cls.installed(devices)
        if len(available) < count:
            raise RuntimeError(f"need {count} RNGD chips, found {len(available)} in {devices}")

        gate_path = (
            gate if gate is not None else (cls.GATE if pool == cls.POOL else pool / "gate.lock")
        )
        pool.mkdir(parents=True, exist_ok=True)
        gate_path.parent.mkdir(parents=True, exist_ok=True)

        def try_lock(stack: ExitStack, path: Path) -> bool:
            with ExitStack() as probe:
                lock = probe.enter_context(path.open("a+b"))
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                _ = stack.enter_context(probe.pop_all())
                return True

        def acquire(deadline: float) -> tuple[tuple[int, ...], ExitStack]:
            while True:
                with ExitStack() as attempt:
                    held: list[int] = []
                    for chip in available:
                        if try_lock(attempt, pool / f"chip-{chip}.lock"):
                            held.append(chip)
                            if len(held) == count:
                                return tuple(held), attempt.pop_all()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for {count} free RNGD chips")
                time.sleep(cls.POLL)

        with ExitStack() as lease:
            with gate_path.open("a+b") as gate_file:
                fcntl.flock(gate_file.fileno(), fcntl.LOCK_EX)
                held, locks = acquire(time.monotonic() + timeout)
                _ = lease.enter_context(locks)
            try:
                yield cls(held)
            except BaseException as error:
                # Drop frames holding engine devices before releasing the chip lock.
                traceback.clear_frames(error.__traceback__)
                _ = gc.collect()
                raise

    @property
    def visible(self) -> str:
        """Format leased chip indices for `FURIOSA_VISIBLE_CHIPS`."""
        return ",".join(map(str, self.chips))

    def env(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        """Environment mapping binding `FURIOSA_VISIBLE_CHIPS` to this device."""
        return dict(os.environ if base is None else base) | {"FURIOSA_VISIBLE_CHIPS": self.visible}

    @contextmanager
    def bind(self) -> Generator[None]:
        """Bind `FURIOSA_VISIBLE_CHIPS` for the scope and restore the prior value."""
        previous = os.environ.get("FURIOSA_VISIBLE_CHIPS")
        os.environ["FURIOSA_VISIBLE_CHIPS"] = self.visible
        try:
            yield
        finally:
            if previous is None:
                _ = os.environ.pop("FURIOSA_VISIBLE_CHIPS", None)
            else:
                os.environ["FURIOSA_VISIBLE_CHIPS"] = previous
