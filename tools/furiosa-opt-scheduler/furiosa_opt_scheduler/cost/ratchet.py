"""Monotonic empirical ranking ratchet, campaign completeness grader, and corpus verifier."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..ir.program import StrEnum
from .interval import validate_finite_number
from .refute import SpanCheck, WindowCheck, WindowSample


class RankingStatus(StrEnum):
    CONSISTENT = "consistent"
    RANK_FLIPPED = "rank_flipped"
    INDISTINGUISHABLE = "indistinguishable"


class CampaignStatus(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    IMAGE_MISMATCH = "image_mismatch"


def require_nonneg_finite(values: Mapping[str, float]) -> None:
    """Validate that every labeled float is finite and nonnegative."""
    for label, val in values.items():
        validate_finite_number(val, label)
        if val < 0.0:
            raise ValueError(f"{label} must be nonnegative")


def require_positive_finite(values: Mapping[str, float]) -> None:
    """Validate that every labeled float is finite and strictly positive."""
    for label, val in values.items():
        validate_finite_number(val, label)
        if val <= 0.0:
            raise ValueError(f"{label} must be positive")


@dataclass(frozen=True, slots=True)
class RankingPair:
    """Silicon-verified faster/slower pair alongside scheduler predictions."""

    pair_id: str
    winner_tag: str
    loser_tag: str
    winner_silicon_us: float
    loser_silicon_us: float
    abba_noise_us: float
    winner_pred_us: float
    loser_pred_us: float

    def __post_init__(self) -> None:
        if not (self.pair_id.strip() and self.winner_tag.strip() and self.loser_tag.strip()):
            raise ValueError("pair_id, winner_tag, and loser_tag must be non-empty")
        require_nonneg_finite(
            {
                "winner_silicon_us": self.winner_silicon_us,
                "loser_silicon_us": self.loser_silicon_us,
                "abba_noise_us": self.abba_noise_us,
                "winner_pred_us": self.winner_pred_us,
                "loser_pred_us": self.loser_pred_us,
            }
        )

    @property
    def silicon_separated(self) -> bool:
        return self.winner_silicon_us + self.abba_noise_us < (
            self.loser_silicon_us - self.abba_noise_us
        )


@dataclass(frozen=True, slots=True)
class RankingViolation:
    """One separated silicon pair whose predicted ordering flipped."""

    pair: RankingPair
    reason: str

    @property
    def pair_id(self) -> str:
        return self.pair.pair_id


@dataclass(frozen=True, slots=True)
class RankingCheck:
    """Aggregated empirical ranking ratchet across a sequence of silicon pairs."""

    status: RankingStatus
    pairs: Sequence[RankingPair]
    violations: Sequence[RankingViolation]
    indistinguishable_ids: Sequence[str]

    @property
    def passed(self) -> bool:
        return self.status != RankingStatus.RANK_FLIPPED

    @classmethod
    def evaluate(cls, pairs: Sequence[RankingPair]) -> RankingCheck:
        items = tuple(pairs)
        if not items:
            raise ValueError("RankingCheck requires at least one RankingPair")
        viols: list[RankingViolation] = []
        indist: list[str] = []
        for p in items:
            if not p.silicon_separated:
                indist.append(p.pair_id)
            elif not (p.winner_pred_us < p.loser_pred_us):
                msg = (
                    f"predicted winner {p.winner_tag} ({p.winner_pred_us:.3f} us) "
                    f"not faster than loser {p.loser_tag} ({p.loser_pred_us:.3f} us)"
                )
                viols.append(RankingViolation(p, msg))
        st = (
            RankingStatus.RANK_FLIPPED
            if viols
            else (
                RankingStatus.INDISTINGUISHABLE
                if len(indist) == len(items)
                else RankingStatus.CONSISTENT
            )
        )
        return cls(st, items, tuple(viols), tuple(indist))


@dataclass(frozen=True, slots=True)
class TargetCellSpec:
    """One required campaign workload cell with hardware-scaled reference latency."""

    cell: str
    reference_ms: float
    hardware_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.cell.strip():
            raise ValueError("cell name must be non-empty")
        require_positive_finite(
            {"reference_ms": self.reference_ms, "hardware_scale": self.hardware_scale}
        )


@dataclass(frozen=True, slots=True)
class MeasuredCell:
    """Measured latency and artifact digest for one campaign cell."""

    cell: str
    measured_ms: float
    image_sha256: str

    def __post_init__(self) -> None:
        if not (self.cell.strip() and self.image_sha256.strip()):
            raise ValueError("cell and image_sha256 must be non-empty")
        require_positive_finite({"measured_ms": self.measured_ms})


@dataclass(frozen=True, slots=True)
class CellGrade:
    """Quantitative hardware-normalized parity ratio for one campaign cell."""

    cell: str
    reference_ms: float
    measured_ms: float
    hardware_scale: float
    parity_ratio: float
    gap_ms: float


@dataclass(frozen=True, slots=True)
class CampaignGrade:
    """Completeness and single-image integrity verdict over all target cells."""

    status: CampaignStatus
    image_sha256: str | None
    missing_cells: Sequence[str]
    mismatched_cells: Sequence[str]
    grades: Sequence[CellGrade]

    @property
    def complete(self) -> bool:
        return self.status == CampaignStatus.COMPLETE


@dataclass(frozen=True, slots=True)
class CorpusVerdict:
    """Combined calibration ratchet across spans, windows, and empirical ranking pairs."""

    passed: bool
    span_violations: Sequence[SpanCheck]
    window_check: WindowCheck | None
    ranking_check: RankingCheck | None


def classify_ranking_pair(pair: RankingPair) -> RankingStatus:
    """Classify one silicon ranking pair as consistent, flipped, or indistinguishable."""
    if not pair.silicon_separated:
        return RankingStatus.INDISTINGUISHABLE
    return (
        RankingStatus.CONSISTENT
        if pair.winner_pred_us < pair.loser_pred_us
        else RankingStatus.RANK_FLIPPED
    )


def grade_campaign(
    specs: Sequence[TargetCellSpec],
    measured: Sequence[MeasuredCell],
    *,
    expected_image_sha256: str | None = None,
) -> CampaignGrade:
    """Grade measured cells against target specs, enforcing completeness and image identity."""
    if not specs or len({sp.cell for sp in specs}) != len(specs):
        raise ValueError("grade_campaign requires non-empty unique TargetCellSpec entries")
    meas_map: dict[str, MeasuredCell] = {}
    for mc in measured:
        if mc.cell in meas_map:
            raise ValueError(f"duplicate MeasuredCell cell: {mc.cell!r}")
        meas_map[mc.cell] = mc

    missing, mismatched, grades = [], [], []
    ref_sha = expected_image_sha256
    for sp in specs:
        mc = meas_map.get(sp.cell)
        if mc is None:
            missing.append(sp.cell)
            continue
        ref_sha = mc.image_sha256 if ref_sha is None else ref_sha
        if mc.image_sha256 != ref_sha:
            mismatched.append(sp.cell)
        ref, sc, ms = sp.reference_ms, sp.hardware_scale, mc.measured_ms
        scaled = ref / sc
        grades.append(CellGrade(sp.cell, ref, ms, sc, scaled / ms, ms - scaled))
    if mismatched:
        status = CampaignStatus.IMAGE_MISMATCH
    elif missing:
        status = CampaignStatus.INCOMPLETE
    else:
        status = CampaignStatus.COMPLETE
    return CampaignGrade(status, ref_sha, tuple(missing), tuple(mismatched), tuple(grades))


def verify_corpus(
    spans: Sequence[SpanCheck] = (),
    windows: Sequence[WindowSample] = (),
    ranking_pairs: Sequence[RankingPair] = (),
) -> CorpusVerdict:
    """Compose SpanCheck, WindowCheck, and RankingCheck into a single corpus verdict."""
    if not (spans or windows or ranking_pairs):
        raise ValueError("verify_corpus requires at least one span, window, or ranking pair")
    viols = tuple(s for s in spans if not s.passed)
    win = WindowCheck.evaluate(windows) if windows else None
    rank = RankingCheck.evaluate(ranking_pairs) if ranking_pairs else None
    ok = not viols and (win is None or win.passed) and (rank is None or rank.passed)
    return CorpusVerdict(ok, viols, win, rank)
