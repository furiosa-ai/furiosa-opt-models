"""Four-term phase telescoping diagnosis and Amdahl conservation gate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..ir.program import StrEnum
from .coverage import ScopedBound, ScopeVerdict, SearchAxis, StepCoverage
from .interval import validate_finite_number


class Action(StrEnum):
    PATCH = "patch"
    MRE = "mre"
    CALIBRATE = "calibrate"
    STOP = "stop"
    CONTRADICTED = "contradicted"
    UNTRUSTED = "untrusted"


class Admission(StrEnum):
    OK = "ok"
    AMDAHL = "amdahl"
    UNTRUSTED = "untrusted"
    UNKNOWN = "unknown"


class ScopeBlock(StrEnum):
    NONE = "none"
    PARTIAL_SCOPE = "partial_step_scope"
    OPEN_GRAPH_AXIS = "open_graph_axis_first"


@dataclass(frozen=True, slots=True)
class Gap:
    """Exact four-term telescoping gap from floor to silicon."""

    solver: float
    kernel: float
    compiler: float
    law: float

    def residual(self, phase: Phase) -> float:
        reconstructed = phase.floor + self.solver + self.kernel + self.compiler + self.law
        return abs(reconstructed - phase.silicon)


@dataclass(frozen=True, slots=True)
class Phase:
    """Measured and modeled latency boundaries (microseconds) for one execution phase."""

    name: str
    floor: float
    opt: float
    cur: float
    rlir: float
    silicon: float
    noise: float = 0.0
    trusted: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("phase name must be non-empty")
        vals = (
            ("floor", self.floor),
            ("opt", self.opt),
            ("cur", self.cur),
            ("rlir", self.rlir),
            ("silicon", self.silicon),
            ("noise", self.noise),
        )
        for label, val in vals:
            validate_finite_number(val, label)
            if val < 0.0:
                raise ValueError(f"{label} must be nonnegative")

    def gap(self) -> Gap:
        return Gap(
            self.opt - self.floor,
            self.cur - self.opt,
            self.rlir - self.cur,
            self.silicon - self.rlir,
        )

    def diagnose(self, *, tol: float = 0.10) -> Finding:
        """Route this phase deterministically using its four-term gap."""
        validate_finite_number(tol, "tol")
        if tol < 0.0:
            raise ValueError("tol must be nonnegative")
        g = self.gap()
        if not self.trusted:
            msg = "trace marked untrusted; collect clean telemetry before acting"
            return Finding(self, g, Action.UNTRUSTED, 0.0, msg)
        if self.silicon + self.noise < self.floor:
            shortfall = self.floor - self.silicon
            msg = (
                f"silicon {self.silicon:.3f} us + noise {self.noise:.3f} us "
                f"< floor {self.floor:.3f} us"
            )
            return Finding(self, g, Action.CONTRADICTED, shortfall, msg)
        limit = max(self.noise, tol * self.silicon)
        if abs(g.law) > limit:
            msg = f"|law| {abs(g.law):.3f} us exceeds tolerance {limit:.3f} us"
            return Finding(self, g, Action.CALIBRATE, abs(g.law), msg)
        if g.compiler > max(self.noise, g.kernel):
            msg = f"compiler {g.compiler:.3f} us dominates kernel {g.kernel:.3f} us"
            return Finding(self, g, Action.MRE, g.compiler, msg)
        if g.kernel > self.noise:
            msg = f"kernel {g.kernel:.3f} us > noise {self.noise:.3f} us"
            return Finding(self, g, Action.PATCH, g.kernel, msg)
        return Finding(self, g, Action.STOP, 0.0, "no recoverable gap above measurement noise")


@dataclass(frozen=True, slots=True)
class Finding:
    """Deterministic action routing and recoverable budget for one phase."""

    phase: Phase
    gap: Gap
    action: Action
    gain: float
    reason: str

    @property
    def name(self) -> str:
        return self.phase.name


@dataclass(frozen=True, slots=True)
class Totals:
    """Aggregate latency totals (microseconds) across all phases in a step."""

    silicon: float
    floor: float
    kernel: float
    compiler: float
    law: float


@dataclass(frozen=True, slots=True)
class Proposal:
    """Amdahl conservation verdict admitting or rejecting a proposed optimization."""

    status: Admission
    targets: Sequence[str]
    claimed: float
    ceiling: float
    reason: str

    @property
    def admitted(self) -> bool:
        return self.status == Admission.OK


@dataclass(frozen=True, slots=True)
class ScopedAdmission:
    """Scoped admission verdict enforcing step coverage and graph-axis guards before Amdahl."""

    admitted: bool
    block: ScopeBlock
    reason: str
    missing_axes: frozenset[SearchAxis]
    base: Proposal | None = None


@dataclass(frozen=True, slots=True)
class Step:
    """Step-wide aggregation of phase findings ranked by recoverable gain."""

    findings: Sequence[Finding]
    targets: Sequence[Finding]
    totals: Totals

    @classmethod
    def run(cls, phases: Sequence[Phase], *, tol: float = 0.10) -> Step:
        """Diagnose every phase in a step and rank actionable targets by gain."""
        if not phases:
            raise ValueError("Step.run requires at least one Phase")
        seen: set[str] = set()
        for phase in phases:
            if phase.name in seen:
                raise ValueError(f"duplicate phase name: {phase.name!r}")
            seen.add(phase.name)
        findings = tuple(p.diagnose(tol=tol) for p in phases)
        ranked = tuple(
            sorted(
                (f for f in findings if f.action != Action.STOP),
                key=lambda f: f.gain,
                reverse=True,
            )
        )
        totals = Totals(
            silicon=sum(f.phase.silicon for f in findings),
            floor=sum(f.phase.floor for f in findings),
            kernel=sum(f.gap.kernel for f in findings),
            compiler=sum(f.gap.compiler for f in findings),
            law=sum(f.gap.law for f in findings),
        )
        return cls(findings, ranked, totals)

    @property
    def contradicted(self) -> bool:
        bad = (Action.CONTRADICTED, Action.UNTRUSTED)
        return any(f.action in bad for f in self.findings)

    def finding(self, name: str) -> Finding | None:
        return next((f for f in self.findings if f.name == name), None)

    def admit(self, targets: Sequence[str], claimed: float) -> Proposal:
        """Gate a claimed saving against the physical Amdahl ceiling of its target phases."""
        validate_finite_number(claimed, "claimed")
        if claimed < 0.0:
            raise ValueError("claimed must be nonnegative")
        names = tuple(dict.fromkeys(targets))
        if not names:
            raise ValueError("Step.admit requires at least one target phase")
        lookup = {f.name: f for f in self.findings}
        missing = [n for n in names if n not in lookup]
        if missing:
            msg = f"unknown target phases: {', '.join(missing)}"
            return Proposal(Admission.UNKNOWN, names, claimed, 0.0, msg)
        selected = [lookup[n] for n in names]
        untrusted = [f.name for f in selected if not f.phase.trusted]
        if untrusted:
            msg = f"untrusted telemetry on target phases: {', '.join(untrusted)}"
            return Proposal(Admission.UNTRUSTED, names, claimed, 0.0, msg)
        ceiling = sum(max(0.0, f.phase.silicon - f.phase.floor) for f in selected)
        noise = sum(f.phase.noise for f in selected)
        if claimed > ceiling + noise:
            msg = (
                f"claimed {claimed:.3f} us exceeds physical ceiling "
                f"{ceiling:.3f} us (+ {noise:.3f} us noise)"
            )
            return Proposal(Admission.AMDAHL, names, claimed, ceiling, msg)
        msg = f"claimed {claimed:.3f} us within physical ceiling {ceiling:.3f} us"
        return Proposal(Admission.OK, names, claimed, ceiling, msg)

    def admit_scoped(
        self,
        targets: Sequence[str],
        claimed: float,
        bound: ScopedBound,
        target_us: float,
        scope: StepCoverage | None = None,
    ) -> ScopedAdmission:
        """Gate a saving behind whole-step scope, open graph axes, and Amdahl headroom."""
        missing = bound.coverage.missing_axes
        if scope is not None and scope.verdict == ScopeVerdict.PARTIAL_SCOPE:
            return ScopedAdmission(
                False, ScopeBlock.PARTIAL_SCOPE, ScopeBlock.PARTIAL_SCOPE.value, missing
            )
        if bound.blocks_target(target_us):
            return ScopedAdmission(
                False, ScopeBlock.OPEN_GRAPH_AXIS, ScopeBlock.OPEN_GRAPH_AXIS.value, missing
            )
        base = self.admit(targets, claimed)
        return ScopedAdmission(base.admitted, ScopeBlock.NONE, base.reason, missing, base)
