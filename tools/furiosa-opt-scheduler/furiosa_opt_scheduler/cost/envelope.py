"""Static row-envelope contract detecting unfilled-chunk and commit-only fetch taxes."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..ir.program import StrEnum
from .interval import validate_finite_number

COMMIT_FETCH_SHARE = 0.2


class GateMode(StrEnum):
    FULL = "full"
    COMMIT_ONLY = "commit_only"
    UNGATED = "ungated"


@dataclass(frozen=True, slots=True)
class Envelope:
    """Static row-envelope contract detecting unfilled-chunk and commit-only fetch tax."""

    rows: int
    live: int
    chunk: int
    chunk_us: float
    host_us: float = 0.0
    fetch_us: float | None = None
    mode: GateMode = GateMode.FULL

    def __post_init__(self) -> None:
        if self.rows < 1 or self.chunk < 1 or not (1 <= self.live <= self.rows):
            raise ValueError("envelope requires 1 <= live <= rows and chunk >= 1")
        for label, val in (("chunk_us", self.chunk_us), ("host_us", self.host_us)):
            validate_finite_number(val, label)
            if val < 0.0:
                raise ValueError(f"{label} must be nonnegative")
        if self.fetch_us is not None:
            validate_finite_number(self.fetch_us, "fetch_us")
            if self.fetch_us < 0.0:
                raise ValueError("fetch_us must be nonnegative")

    @property
    def active_chunks(self) -> int:
        return math.ceil(self.live / self.chunk)

    @property
    def total_chunks(self) -> int:
        return math.ceil(self.rows / self.chunk)

    @property
    def wasted_chunks(self) -> int:
        if self.mode == GateMode.FULL:
            return 0
        return max(0, self.total_chunks - self.active_chunks)

    @property
    def violates(self) -> bool:
        return self.tax_us() > 0.0

    def tax_us(self) -> float:
        """Unfilled static-envelope tax (microseconds); zero when full-gated."""
        wasted = self.wasted_chunks
        if wasted == 0:
            return 0.0
        if self.mode == GateMode.COMMIT_ONLY:
            per_chunk = (
                COMMIT_FETCH_SHARE * self.chunk_us if self.fetch_us is None else self.fetch_us
            )
            return wasted * per_chunk
        return wasted * (self.chunk_us + self.host_us)

    def total_us(self, base_us: float = 0.0) -> float:
        """Total step latency (microseconds) including base work and unfilled-envelope tax."""
        validate_finite_number(base_us, "base_us")
        if base_us < 0.0:
            raise ValueError("base_us must be nonnegative")
        return base_us + self.active_chunks * self.chunk_us + self.tax_us()
