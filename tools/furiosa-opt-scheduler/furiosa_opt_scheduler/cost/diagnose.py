"""Four-term exact phase telescoping diagnosis and Amdahl conservation gate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..ir.program import StrEnum
from .interval import validate_finite_number


class ActionKind(StrEnum):
    PATCH_KERNEL = "patch_kernel"
    FILE_COMPILER_MRE = "file_compiler_mre"
    CALIBRATE_SCHEDULER = "calibrate_scheduler"
    STOP_NO_HEADROOM = "stop_no_headroom"
    FLOOR_CONTRADICTED = "floor_contradicted"
    UNTRUSTED_TRACE = "untrusted_trace"


class AdmissionStatus(StrEnum):
    ADMITTED = "admitted"
    REJECTED_AMDAHL = "rejected_amdahl"
    REJECTED_UNTRUSTED = "rejected_untrusted"
    REJECTED_UNKNOWN_PHASE = "rejected_unknown_phase"


@dataclass(frozen=True, slots=True)
class PhaseEvidence:
    """Measured and modeled latency boundaries for one execution phase."""

    phase: str
    floor_l_us: float
    u_opt_us: float
    u_cur_us: float
    t_rlir_us: float
    t_silicon_us: float
    noise_us: float = 0.0
    trusted: bool = True

    def __post_init__(self) -> None:
        if not self.phase.strip():
            raise ValueError("phase name must be non-empty")
        vals = (
            ("floor_l_us", self.floor_l_us),
            ("u_opt_us", self.u_opt_us),
            ("u_cur_us", self.u_cur_us),
            ("t_rlir_us", self.t_rlir_us),
            ("t_silicon_us", self.t_silicon_us),
            ("noise_us", self.noise_us),
        )
        for label, val in vals:
            validate_finite_number(val, label)
            if val < 0.0:
                raise ValueError(f"{label} must be nonnegative")


@dataclass(frozen=True, slots=True)
class PhaseDecomposition:
    """Exact four-term telescoping decomposition from floor_l_us to t_silicon_us."""

    solver_gap_us: float
    kernel_headroom_us: float
    compiler_leak_us: float
    law_miss_us: float

    @classmethod
    def from_evidence(cls, ev: PhaseEvidence) -> PhaseDecomposition:
        return cls(
            ev.u_opt_us - ev.floor_l_us,
            ev.u_cur_us - ev.u_opt_us,
            ev.t_rlir_us - ev.u_cur_us,
            ev.t_silicon_us - ev.t_rlir_us,
        )

    def telescoping_residual_us(self, ev: PhaseEvidence) -> float:
        reconstructed = (
            ev.floor_l_us
            + self.solver_gap_us
            + self.kernel_headroom_us
            + self.compiler_leak_us
            + self.law_miss_us
        )
        return abs(reconstructed - ev.t_silicon_us)


@dataclass(frozen=True, slots=True)
class PhaseDiagnosis:
    """Deterministic action routing and recoverable budget for one phase."""

    phase: str
    evidence: PhaseEvidence
    decomp: PhaseDecomposition
    action: ActionKind
    recoverable_us: float
    reason: str


@dataclass(frozen=True, slots=True)
class StepDiagnosis:
    """Step-wide aggregation of phase diagnoses ranked by recoverable latency."""

    phases: Sequence[PhaseDiagnosis]
    ranked_targets: Sequence[PhaseDiagnosis]
    total_silicon_us: float
    total_floor_us: float
    total_kernel_headroom_us: float
    total_compiler_leak_us: float
    total_law_miss_us: float

    @property
    def has_contradiction(self) -> bool:
        bad = (ActionKind.FLOOR_CONTRADICTED, ActionKind.UNTRUSTED_TRACE)
        return any(p.action in bad for p in self.phases)

    def by_phase(self) -> Mapping[str, PhaseDiagnosis]:
        return {p.phase: p for p in self.phases}


@dataclass(frozen=True, slots=True)
class ProposalVerdict:
    """Amdahl conservation verdict admitting or rejecting a proposed optimization."""

    status: AdmissionStatus
    target_phases: Sequence[str]
    claimed_saving_us: float
    max_physical_saving_us: float
    reason: str

    @property
    def admitted(self) -> bool:
        return self.status == AdmissionStatus.ADMITTED


def diagnose_phase(evidence: PhaseEvidence, *, law_rel_tol: float = 0.10) -> PhaseDiagnosis:
    """Route a single phase deterministically using its four-term decomposition."""
    validate_finite_number(law_rel_tol, "law_rel_tol")
    if law_rel_tol < 0.0:
        raise ValueError("law_rel_tol must be nonnegative")
    d = PhaseDecomposition.from_evidence(evidence)
    if not evidence.trusted:
        msg = "trace marked untrusted; collect clean telemetry before acting"
        return PhaseDiagnosis(evidence.phase, evidence, d, ActionKind.UNTRUSTED_TRACE, 0.0, msg)
    if evidence.t_silicon_us + evidence.noise_us < evidence.floor_l_us:
        shortfall = evidence.floor_l_us - evidence.t_silicon_us
        msg = (
            f"silicon {evidence.t_silicon_us:.3f} us + noise {evidence.noise_us:.3f} us "
            f"< floor {evidence.floor_l_us:.3f} us"
        )
        return PhaseDiagnosis(
            evidence.phase, evidence, d, ActionKind.FLOOR_CONTRADICTED, shortfall, msg
        )
    law_limit = max(evidence.noise_us, law_rel_tol * evidence.t_silicon_us)
    if abs(d.law_miss_us) > law_limit:
        msg = f"|law_miss| {abs(d.law_miss_us):.3f} us exceeds tolerance {law_limit:.3f} us"
        return PhaseDiagnosis(
            evidence.phase, evidence, d, ActionKind.CALIBRATE_SCHEDULER, abs(d.law_miss_us), msg
        )
    if d.compiler_leak_us > max(evidence.noise_us, d.kernel_headroom_us) and (
        d.compiler_leak_us > evidence.noise_us
    ):
        msg = (
            f"compiler leak {d.compiler_leak_us:.3f} us dominates "
            f"kernel headroom {d.kernel_headroom_us:.3f} us"
        )
        return PhaseDiagnosis(
            evidence.phase, evidence, d, ActionKind.FILE_COMPILER_MRE, d.compiler_leak_us, msg
        )
    if d.kernel_headroom_us > evidence.noise_us:
        msg = f"kernel headroom {d.kernel_headroom_us:.3f} us > noise {evidence.noise_us:.3f} us"
        return PhaseDiagnosis(
            evidence.phase, evidence, d, ActionKind.PATCH_KERNEL, d.kernel_headroom_us, msg
        )
    msg = "no recoverable gap above measurement noise"
    return PhaseDiagnosis(evidence.phase, evidence, d, ActionKind.STOP_NO_HEADROOM, 0.0, msg)


def diagnose_step(
    evidences: Sequence[PhaseEvidence], *, law_rel_tol: float = 0.10
) -> StepDiagnosis:
    """Diagnose every phase in a step and rank actionable targets by recoverable latency."""
    if not evidences:
        raise ValueError("diagnose_step requires at least one PhaseEvidence")
    seen: set[str] = set()
    for ev in evidences:
        if ev.phase in seen:
            raise ValueError(f"duplicate phase name: {ev.phase!r}")
        seen.add(ev.phase)
    diagnosed = tuple(diagnose_phase(ev, law_rel_tol=law_rel_tol) for ev in evidences)
    actionable = [p for p in diagnosed if p.action != ActionKind.STOP_NO_HEADROOM]
    ranked = tuple(sorted(actionable, key=lambda p: p.recoverable_us, reverse=True))
    return StepDiagnosis(
        phases=diagnosed,
        ranked_targets=ranked,
        total_silicon_us=sum(p.evidence.t_silicon_us for p in diagnosed),
        total_floor_us=sum(p.evidence.floor_l_us for p in diagnosed),
        total_kernel_headroom_us=sum(p.decomp.kernel_headroom_us for p in diagnosed),
        total_compiler_leak_us=sum(p.decomp.compiler_leak_us for p in diagnosed),
        total_law_miss_us=sum(p.decomp.law_miss_us for p in diagnosed),
    )


def admit_proposal(
    step: StepDiagnosis, target_phases: Sequence[str], claimed_saving_us: float
) -> ProposalVerdict:
    """Gate a proposed saving against the physical Amdahl ceiling of its target phases."""
    validate_finite_number(claimed_saving_us, "claimed_saving_us")
    if claimed_saving_us < 0.0:
        raise ValueError("claimed_saving_us must be nonnegative")
    targets = tuple(dict.fromkeys(target_phases))
    if not targets:
        raise ValueError("admit_proposal requires at least one target phase")
    lookup = step.by_phase()
    missing = [name for name in targets if name not in lookup]
    if missing:
        msg = f"unknown target phases: {', '.join(missing)}"
        return ProposalVerdict(
            AdmissionStatus.REJECTED_UNKNOWN_PHASE, targets, claimed_saving_us, 0.0, msg
        )
    selected = [lookup[name] for name in targets]
    untrusted = [p.phase for p in selected if not p.evidence.trusted]
    if untrusted:
        msg = f"untrusted telemetry on target phases: {', '.join(untrusted)}"
        return ProposalVerdict(
            AdmissionStatus.REJECTED_UNTRUSTED, targets, claimed_saving_us, 0.0, msg
        )
    max_saving = sum(max(0.0, p.evidence.t_silicon_us - p.evidence.floor_l_us) for p in selected)
    noise = sum(p.evidence.noise_us for p in selected)
    if claimed_saving_us > max_saving + noise:
        msg = (
            f"claimed saving {claimed_saving_us:.3f} us exceeds physical ceiling "
            f"{max_saving:.3f} us (+ {noise:.3f} us noise)"
        )
        return ProposalVerdict(
            AdmissionStatus.REJECTED_AMDAHL, targets, claimed_saving_us, max_saving, msg
        )
    msg = f"claimed saving {claimed_saving_us:.3f} us within physical ceiling {max_saving:.3f} us"
    return ProposalVerdict(AdmissionStatus.ADMITTED, targets, claimed_saving_us, max_saving, msg)
