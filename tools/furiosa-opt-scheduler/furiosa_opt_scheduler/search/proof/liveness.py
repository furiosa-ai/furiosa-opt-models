"""Static TCB compilability checker for liveness, SRAM pages, scatter alignment, and DMN."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ...ir.program import StrEnum
from ...machine.kernel_laws import DMN_SLICES, TDMA_SCATTER_ALIGN_BYTES as SCATTER_ALIGN
from ...machine.spec import Machine


class Rule(StrEnum):
    REUSE = "reuse"
    SRAM = "sram"
    SCATTER = "scatter"
    DMN = "dmn"


@dataclass(frozen=True, slots=True)
class Violation:
    """One static compilability rule failure detected prior to compilation."""

    rule: Rule
    subject: str
    step: int | None
    reason: str


@dataclass(frozen=True, slots=True)
class Slot:
    """One resident DM tensor interval with optional loop-carried predecessor slot."""

    name: str
    bytes: int
    born: int
    last: int
    prev: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip() or self.bytes < 0:
            raise ValueError("slot requires non-empty name and nonnegative bytes")
        if self.born < 0 or self.last < self.born:
            raise ValueError("slot requires 0 <= born <= last")

    def pages(self, page_bytes: int) -> int:
        """Every distinct live DmTensor reserves at least one full SRAM page."""
        if page_bytes <= 0:
            raise ValueError("page_bytes must be positive")
        return max(1, math.ceil(self.bytes / page_bytes))


@dataclass(frozen=True, slots=True)
class Scatter:
    """One TDMA scatter operation checked for 256-B per-slice alignment."""

    name: str
    bytes: int

    def __post_init__(self) -> None:
        if not self.name.strip() or self.bytes < 0:
            raise ValueError("scatter requires non-empty name and nonnegative bytes")


@dataclass(frozen=True, slots=True)
class Broadcast:
    """One switch broadcast operation checked against the 128-slice intra-DMN ring limit."""

    name: str
    slice1: int
    slice0: int
    intra: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip() or self.slice1 <= 0 or self.slice0 <= 0:
            raise ValueError("broadcast requires non-empty name and positive slice1, slice0")


@dataclass(frozen=True, slots=True)
class Check:
    """TCB verdict combining all static compilability checks."""

    passed: bool
    peak: int
    limit: int
    violations: Sequence[Violation]

    @classmethod
    def verify(
        cls,
        slots: Sequence[Slot] = (),
        scatters: Sequence[Scatter] = (),
        broadcasts: Sequence[Broadcast] = (),
        *,
        machine: Machine | None = None,
        page_bytes: int | None = None,
        limit: int | None = None,
    ) -> Check:
        """Compose all four static compilability checks into one TCB verdict."""
        m = machine or Machine()
        pbytes = m.sram_page_bytes if page_bytes is None else page_bytes
        plimit = m.sram_pages if limit is None else limit
        violations = (
            *cls.reuse(slots),
            *cls.sram(slots, page_bytes=pbytes, limit=plimit),
            *cls.scatter(scatters),
            *cls.dmn(broadcasts),
        )
        return cls(not violations, cls.peak_pages(slots, pbytes), plimit, violations)

    @classmethod
    def peak_pages(cls, slots: Sequence[Slot], page_bytes: int = 32_768) -> int:
        """Compute peak distinct-slot SRAM page pressure across all live intervals."""
        if not slots:
            return 0
        deltas = cls.sweep(slots, page_bytes)
        live, peak = 0, 0
        for step in sorted(deltas):
            live += deltas[step]
            peak = max(peak, live)
        return peak

    @classmethod
    def reuse(cls, slots: Sequence[Slot]) -> Sequence[Violation]:
        """Ensure every loop-carried predecessor dies strictly before its replacement is born."""
        by_name: dict[str, Slot] = {}
        for slot in slots:
            if slot.name in by_name:
                raise ValueError(f"duplicate Slot name: {slot.name!r}")
            by_name[slot.name] = slot
        viols: list[Violation] = []
        for slot in slots:
            if slot.prev is None:
                continue
            prev = by_name.get(slot.prev)
            if prev is None:
                msg = f"unknown prev slot {slot.prev!r}"
                viols.append(Violation(Rule.REUSE, slot.name, slot.born, msg))
            elif not (prev.last < slot.born):
                msg = (
                    f"predecessor {prev.name!r} still live until step {prev.last} "
                    f"when {slot.name!r} is born at step {slot.born}"
                )
                viols.append(Violation(Rule.REUSE, slot.name, slot.born, msg))
        return tuple(viols)

    @classmethod
    def sram(
        cls, slots: Sequence[Slot], *, page_bytes: int = 32_768, limit: int = 16
    ) -> Sequence[Violation]:
        """Ensure live distinct DmTensor page reservations never exceed limit."""
        if page_bytes <= 0 or limit <= 0:
            raise ValueError("page_bytes and limit must be positive")
        if not slots:
            return ()
        deltas = cls.sweep(slots, page_bytes)
        live, viols = 0, []
        for step in sorted(deltas):
            live += deltas[step]
            if live > limit:
                active = ", ".join(s.name for s in slots if s.born <= step <= s.last)
                msg = f"step {step} requires {live} SRAM pages > limit {limit}"
                viols.append(Violation(Rule.SRAM, active, step, msg))
        return tuple(viols)

    @classmethod
    def scatter(cls, ops: Sequence[Scatter], *, align: int = SCATTER_ALIGN) -> Sequence[Violation]:
        """Ensure every scatter op has positive aligned per-slice byte width."""
        if align <= 0:
            raise ValueError("align must be positive")
        return tuple(
            Violation(
                Rule.SCATTER,
                op.name,
                None,
                f"bytes={op.bytes} must be positive and divisible by {align}",
            )
            for op in ops
            if op.bytes <= 0 or op.bytes % align != 0
        )

    @classmethod
    def dmn(cls, ops: Sequence[Broadcast], *, slices: int = DMN_SLICES) -> Sequence[Violation]:
        """Ensure every intra-DMN broadcast stays within the ring slice limit."""
        if slices <= 0:
            raise ValueError("slices must be positive")
        return tuple(
            Violation(
                Rule.DMN,
                op.name,
                None,
                f"intra-DMN broadcast span {op.slice1} * {op.slice0} = {op.slice1 * op.slice0} "
                f"exceeds {slices}",
            )
            for op in ops
            if op.intra and op.slice1 * op.slice0 > slices
        )

    @staticmethod
    def sweep(slots: Sequence[Slot], page_bytes: int) -> dict[int, int]:
        deltas: dict[int, int] = {}
        for slot in slots:
            pages = slot.pages(page_bytes)
            deltas[slot.born] = deltas.get(slot.born, 0) + pages
            end = slot.last + 1
            deltas[end] = deltas.get(end, 0) - pages
        return deltas
