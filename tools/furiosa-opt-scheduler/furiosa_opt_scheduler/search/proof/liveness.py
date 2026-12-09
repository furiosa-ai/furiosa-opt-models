"""Static TCB compilability checker for liveness, SRAM page slots, scatter alignment, and DMN."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ...ir.program import StrEnum
from ...machine.kernel_laws import DMN_SLICES, TDMA_SCATTER_ALIGN_BYTES
from ...machine.spec import Machine


class CompilabilityRule(StrEnum):
    KILL_BEFORE_REUSE = "kill_before_reuse"
    SRAM_DISTINCT_SLOTS = "sram_distinct_slots"
    SCATTER_ALIGNMENT = "scatter_alignment"
    DMN_RING_LIMIT = "dmn_ring_limit"


@dataclass(frozen=True, slots=True)
class CompilabilityViolation:
    """One static compilability rule failure detected prior to compilation."""

    rule: CompilabilityRule
    subject: str
    step: int | None
    reason: str


@dataclass(frozen=True, slots=True)
class LiveTensorSlot:
    """One resident DM tensor interval with optional loop-carried predecessor slot."""

    name: str
    per_slice_bytes: int
    born_step: int
    last_read_step: int
    loop_carried_prev: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip() or self.per_slice_bytes < 0:
            raise ValueError("slot requires non-empty name and nonnegative per_slice_bytes")
        if self.born_step < 0 or self.last_read_step < self.born_step:
            raise ValueError("slot requires 0 <= born_step <= last_read_step")


@dataclass(frozen=True, slots=True)
class ScatterOpSpec:
    """One TDMA scatter operation checked for 256-B per-slice alignment."""

    name: str
    per_slice_bytes: int

    def __post_init__(self) -> None:
        if not self.name.strip() or self.per_slice_bytes < 0:
            raise ValueError("scatter op requires non-empty name and nonnegative per_slice_bytes")


@dataclass(frozen=True, slots=True)
class BroadcastOpSpec:
    """One switch broadcast operation checked against the 128-slice intra-DMN ring limit."""

    name: str
    slice1: int
    slice0: int
    intra_dmn: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip() or self.slice1 <= 0 or self.slice0 <= 0:
            raise ValueError("broadcast op requires non-empty name and positive slice1, slice0")


@dataclass(frozen=True, slots=True)
class CompilabilityVerdict:
    """TCB verdict combining all static compilability checks."""

    passed: bool
    peak_sram_pages: int
    max_sram_pages: int
    violations: Sequence[CompilabilityViolation]


def slot_sram_pages(slot: LiveTensorSlot, sram_page_bytes: int) -> int:
    """Every distinct live DmTensor reserves at least one full SRAM page."""
    if sram_page_bytes <= 0:
        raise ValueError("sram_page_bytes must be positive")
    return max(1, math.ceil(slot.per_slice_bytes / sram_page_bytes))


def sram_step_deltas(slots: Sequence[LiveTensorSlot], sram_page_bytes: int) -> dict[int, int]:
    """Build sweep-line SRAM page deltas across live slot intervals."""
    deltas: dict[int, int] = {}
    for slot in slots:
        pages = slot_sram_pages(slot, sram_page_bytes)
        deltas[slot.born_step] = deltas.get(slot.born_step, 0) + pages
        end = slot.last_read_step + 1
        deltas[end] = deltas.get(end, 0) - pages
    return deltas


def peak_distinct_sram_pages(slots: Sequence[LiveTensorSlot], sram_page_bytes: int = 32_768) -> int:
    """Compute peak distinct-slot SRAM page pressure across all live intervals."""
    if not slots:
        return 0
    deltas = sram_step_deltas(slots, sram_page_bytes)
    live, peak = 0, 0
    for step in sorted(deltas):
        live += deltas[step]
        peak = max(peak, live)
    return peak


def check_kill_before_reuse(slots: Sequence[LiveTensorSlot]) -> Sequence[CompilabilityViolation]:
    """Ensure every loop-carried predecessor dies strictly before its replacement is born."""
    by_name: dict[str, LiveTensorSlot] = {}
    for slot in slots:
        if slot.name in by_name:
            raise ValueError(f"duplicate LiveTensorSlot name: {slot.name!r}")
        by_name[slot.name] = slot
    rule = CompilabilityRule.KILL_BEFORE_REUSE
    viols: list[CompilabilityViolation] = []
    for slot in slots:
        if slot.loop_carried_prev is None:
            continue
        prev = by_name.get(slot.loop_carried_prev)
        if prev is None:
            msg = f"unknown loop_carried_prev slot {slot.loop_carried_prev!r}"
            viols.append(CompilabilityViolation(rule, slot.name, slot.born_step, msg))
        elif not (prev.last_read_step < slot.born_step):
            msg = (
                f"predecessor {prev.name!r} still live until step {prev.last_read_step} "
                f"when {slot.name!r} is born at step {slot.born_step}"
            )
            viols.append(CompilabilityViolation(rule, slot.name, slot.born_step, msg))
    return tuple(viols)


def check_distinct_sram_slots(
    slots: Sequence[LiveTensorSlot], *, sram_page_bytes: int = 32_768, max_sram_pages: int = 16
) -> Sequence[CompilabilityViolation]:
    """Ensure live distinct DmTensor page reservations never exceed max_sram_pages."""
    if sram_page_bytes <= 0 or max_sram_pages <= 0:
        raise ValueError("sram_page_bytes and max_sram_pages must be positive")
    if not slots:
        return ()
    deltas = sram_step_deltas(slots, sram_page_bytes)
    rule = CompilabilityRule.SRAM_DISTINCT_SLOTS
    live, viols = 0, []
    for step in sorted(deltas):
        live += deltas[step]
        if live > max_sram_pages:
            active = ", ".join(s.name for s in slots if s.born_step <= step <= s.last_read_step)
            msg = f"step {step} requires {live} SRAM pages > limit {max_sram_pages}"
            viols.append(CompilabilityViolation(rule, active, step, msg))
    return tuple(viols)


def check_scatter_alignment(
    scatters: Sequence[ScatterOpSpec], *, align_bytes: int = TDMA_SCATTER_ALIGN_BYTES
) -> Sequence[CompilabilityViolation]:
    """Ensure every scatter op has positive 256-B aligned per-slice byte width."""
    if align_bytes <= 0:
        raise ValueError("align_bytes must be positive")
    rule = CompilabilityRule.SCATTER_ALIGNMENT
    return tuple(
        CompilabilityViolation(
            rule,
            op.name,
            None,
            f"per_slice_bytes={op.per_slice_bytes} must be positive and divisible by {align_bytes}",
        )
        for op in scatters
        if op.per_slice_bytes <= 0 or op.per_slice_bytes % align_bytes != 0
    )


def check_dmn_ring_limit(
    broadcasts: Sequence[BroadcastOpSpec], *, dmn_slices: int = DMN_SLICES
) -> Sequence[CompilabilityViolation]:
    """Ensure every intra-DMN broadcast stays within the 128-slice ring limit."""
    if dmn_slices <= 0:
        raise ValueError("dmn_slices must be positive")
    rule = CompilabilityRule.DMN_RING_LIMIT
    return tuple(
        CompilabilityViolation(
            rule,
            op.name,
            None,
            f"intra-DMN broadcast span {op.slice1} * {op.slice0} = {op.slice1 * op.slice0} "
            f"exceeds {dmn_slices}",
        )
        for op in broadcasts
        if op.intra_dmn and op.slice1 * op.slice0 > dmn_slices
    )


def verify_compilability(
    slots: Sequence[LiveTensorSlot] = (),
    scatters: Sequence[ScatterOpSpec] = (),
    broadcasts: Sequence[BroadcastOpSpec] = (),
    *,
    machine: Machine | None = None,
    sram_page_bytes: int | None = None,
    max_sram_pages: int | None = None,
) -> CompilabilityVerdict:
    """Compose all four static compilability checks into one TCB verdict."""
    m = machine or Machine()
    page_bytes = m.sram_page_bytes if sram_page_bytes is None else sram_page_bytes
    max_pages = m.sram_pages if max_sram_pages is None else max_sram_pages
    violations = (
        *check_kill_before_reuse(slots),
        *check_distinct_sram_slots(slots, sram_page_bytes=page_bytes, max_sram_pages=max_pages),
        *check_scatter_alignment(scatters),
        *check_dmn_ring_limit(broadcasts),
    )
    return CompilabilityVerdict(
        not violations, peak_distinct_sram_pages(slots, page_bytes), max_pages, violations
    )
