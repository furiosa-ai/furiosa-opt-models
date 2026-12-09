"""Empirical ranking ratchet, campaign completeness grader, and corpus verifier."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..ir.program import StrEnum
from .interval import validate_finite_number
from .refute import SpanCheck, WindowCheck, WindowSample


class RankStatus(StrEnum):
    OK = "ok"
    FLIPPED = "flipped"
    TIED = "tied"


class GridStatus(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    MISMATCH = "mismatch"


@dataclass(frozen=True, slots=True)
class Arm:
    """One arm of an empirical pair with measured silicon and predicted latency (microseconds)."""

    tag: str
    silicon: float
    pred: float

    def __post_init__(self) -> None:
        if not self.tag.strip():
            raise ValueError("arm tag must be non-empty")
        for label, val in (("silicon", self.silicon), ("pred", self.pred)):
            validate_finite_number(val, label)
            if val < 0.0:
                raise ValueError(f"{label} must be nonnegative")


@dataclass(frozen=True, slots=True)
class Pair:
    """Silicon-verified faster/slower pair with ABBA noise bound (microseconds)."""

    id: str
    win: Arm
    lose: Arm
    noise: float = 0.0

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("pair id must be non-empty")
        validate_finite_number(self.noise, "noise")
        if self.noise < 0.0:
            raise ValueError("noise must be nonnegative")

    @property
    def separated(self) -> bool:
        return self.win.silicon + self.noise < self.lose.silicon - self.noise

    def status(self) -> RankStatus:
        if not self.separated:
            return RankStatus.TIED
        return RankStatus.OK if self.win.pred < self.lose.pred else RankStatus.FLIPPED


@dataclass(frozen=True, slots=True)
class Flip:
    """One separated silicon pair whose predicted ordering flipped."""

    pair: Pair
    reason: str

    @property
    def id(self) -> str:
        return self.pair.id


@dataclass(frozen=True, slots=True)
class Ranking:
    """Aggregated empirical ranking ratchet across a sequence of silicon pairs."""

    status: RankStatus
    pairs: Sequence[Pair]
    flips: Sequence[Flip]
    tied: Sequence[str]

    @property
    def passed(self) -> bool:
        return self.status != RankStatus.FLIPPED

    @classmethod
    def check(cls, pairs: Sequence[Pair]) -> Ranking:
        items = tuple(pairs)
        if not items:
            raise ValueError("Ranking.check requires at least one Pair")
        flips: list[Flip] = []
        tied: list[str] = []
        for pair in items:
            st = pair.status()
            if st == RankStatus.TIED:
                tied.append(pair.id)
            elif st == RankStatus.FLIPPED:
                msg = (
                    f"predicted winner {pair.win.tag} ({pair.win.pred:.3f} us) "
                    f"not faster than loser {pair.lose.tag} ({pair.lose.pred:.3f} us)"
                )
                flips.append(Flip(pair, msg))
        overall = (
            RankStatus.FLIPPED
            if flips
            else (RankStatus.TIED if len(tied) == len(items) else RankStatus.OK)
        )
        return cls(overall, items, tuple(flips), tuple(tied))


@dataclass(frozen=True, slots=True)
class Target:
    """One required campaign workload cell with hardware-scaled reference latency (milliseconds)."""

    cell: str
    ref: float
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.cell.strip():
            raise ValueError("cell name must be non-empty")
        for label, val in (("ref", self.ref), ("scale", self.scale)):
            validate_finite_number(val, label)
            if val <= 0.0:
                raise ValueError(f"{label} must be positive")


@dataclass(frozen=True, slots=True)
class Sample:
    """Measured latency (milliseconds) and artifact digest for one campaign cell."""

    cell: str
    value: float
    digest: str

    def __post_init__(self) -> None:
        if not (self.cell.strip() and self.digest.strip()):
            raise ValueError("cell and digest must be non-empty")
        validate_finite_number(self.value, "value")
        if self.value <= 0.0:
            raise ValueError("value must be positive")


@dataclass(frozen=True, slots=True)
class Grade:
    """Hardware-normalized parity ratio and gap (milliseconds) for one campaign cell."""

    cell: str
    ref: float
    value: float
    scale: float
    ratio: float
    gap: float


@dataclass(frozen=True, slots=True)
class Campaign:
    """Completeness and single-image integrity verdict over all target cells."""

    status: GridStatus
    digest: str | None
    missing: Sequence[str]
    mismatched: Sequence[str]
    grades: Sequence[Grade]

    @property
    def complete(self) -> bool:
        return self.status == GridStatus.COMPLETE

    @classmethod
    def grade(
        cls,
        targets: Sequence[Target],
        samples: Sequence[Sample],
        *,
        digest: str | None = None,
    ) -> Campaign:
        """Grade measured samples against targets, enforcing completeness and image identity."""
        if not targets or len({t.cell for t in targets}) != len(targets):
            raise ValueError("Campaign.grade requires non-empty unique Target entries")
        by_cell: dict[str, Sample] = {}
        for sample in samples:
            if sample.cell in by_cell:
                raise ValueError(f"duplicate Sample cell: {sample.cell!r}")
            by_cell[sample.cell] = sample
        missing: list[str] = []
        mismatched: list[str] = []
        grades: list[Grade] = []
        ref_digest = digest
        for target in targets:
            sample = by_cell.get(target.cell)
            if sample is None:
                missing.append(target.cell)
                continue
            ref_digest = sample.digest if ref_digest is None else ref_digest
            if sample.digest != ref_digest:
                mismatched.append(target.cell)
            scaled = target.ref / target.scale
            grades.append(
                Grade(
                    target.cell,
                    target.ref,
                    sample.value,
                    target.scale,
                    scaled / sample.value,
                    sample.value - scaled,
                )
            )
        if mismatched:
            status = GridStatus.MISMATCH
        elif missing:
            status = GridStatus.INCOMPLETE
        else:
            status = GridStatus.COMPLETE
        return cls(status, ref_digest, tuple(missing), tuple(mismatched), tuple(grades))


@dataclass(frozen=True, slots=True)
class Corpus:
    """Combined calibration ratchet across spans, windows, and empirical ranking pairs."""

    passed: bool
    spans: Sequence[SpanCheck]
    windows: WindowCheck | None
    ranking: Ranking | None

    @classmethod
    def verify(
        cls,
        spans: Sequence[SpanCheck] = (),
        windows: Sequence[WindowSample] = (),
        pairs: Sequence[Pair] = (),
    ) -> Corpus:
        """Compose SpanCheck, WindowCheck, and Ranking into a single corpus verdict."""
        if not (spans or windows or pairs):
            raise ValueError("Corpus.verify requires at least one span, window, or pair")
        viols = tuple(s for s in spans if not s.passed)
        win = WindowCheck.evaluate(windows) if windows else None
        rank = Ranking.check(pairs) if pairs else None
        ok = not viols and (win is None or win.passed) and (rank is None or rank.passed)
        return cls(ok, viols, win, rank)


@dataclass(frozen=True, slots=True)
class Envelope:
    """Static row-envelope contract detecting unfilled-chunk tax when live-gating is omitted."""

    rows: int
    live: int
    chunk: int
    chunk_us: float
    host_us: float = 0.0
    gated: bool = True

    def __post_init__(self) -> None:
        if self.rows < 1 or self.chunk < 1 or not (1 <= self.live <= self.rows):
            raise ValueError("envelope requires 1 <= live <= rows and chunk >= 1")
        for label, val in (("chunk_us", self.chunk_us), ("host_us", self.host_us)):
            validate_finite_number(val, label)
            if val < 0.0:
                raise ValueError(f"{label} must be nonnegative")

    @property
    def active_chunks(self) -> int:
        return math.ceil(self.live / self.chunk)

    @property
    def total_chunks(self) -> int:
        return math.ceil(self.rows / self.chunk)

    @property
    def wasted_chunks(self) -> int:
        return 0 if self.gated else max(0, self.total_chunks - self.active_chunks)

    @property
    def violates(self) -> bool:
        return self.tax_us() > 0.0

    def tax_us(self) -> float:
        """Unfilled static-envelope tax (microseconds); zero when runtime-live gated."""
        return self.wasted_chunks * (self.chunk_us + self.host_us)

    def total_us(self, base_us: float = 0.0) -> float:
        """Total step latency (microseconds) including base work and unfilled-envelope tax."""
        validate_finite_number(base_us, "base_us")
        if base_us < 0.0:
            raise ValueError("base_us must be nonnegative")
        return base_us + self.active_chunks * self.chunk_us + self.tax_us()
