"""Typed Pydantic `StrictModel` JSON output schemas for all CLI commands."""

from __future__ import annotations

from ..ir.schema import StrictModel
from ..refine.compare import Comparison
from ..refine.diff import StructuralDiff
from ..search.analyze import Counterfactual, FloorHierarchy
from ..search.certify import Certified

__all__ = [
    "AnalyzeReport",
    "BarrierExcessReport",
    "CertifyReport",
    "CodeOverflowReport",
    "CompareReport",
    "CounterfactualReport",
    "DiffReport",
    "HbmExcessReport",
    "OpResidualReport",
    "StageReport",
    "TransferChangeReport",
    "render_model",
]


def render_model(model: StrictModel) -> str:
    """Serializes a `StrictModel` report to deterministic indented JSON with trailing newline."""
    return model.model_dump_json(indent=2) + "\n"


class CertifyReport(StrictModel):
    """JSON report emitted by `certify`."""

    optimal: bool
    floor_scope: str
    floor_ratio: float
    dual_lower: float
    primal_upper: float

    @classmethod
    def of(cls, cert: Certified) -> CertifyReport:
        bd = cert.solver_bound
        return cls(
            optimal=cert.optimal,
            floor_scope=cert.floor_scope.value,
            floor_ratio=cert.floor_ratio,
            dual_lower=bd.lower,
            primal_upper=bd.upper,
        )


class StageReport(StrictModel):
    """One `F0..F4` floor stage entry inside `AnalyzeReport`."""

    level: str
    lower_us: float
    upper_us: float | None
    optimal: bool


class CounterfactualReport(StrictModel):
    """Optional counterfactual DM-relaxation gain interval inside `AnalyzeReport`."""

    gain_lower_us: float | None
    gain_upper_us: float | None

    @classmethod
    def of(cls, cf: Counterfactual) -> CounterfactualReport:
        g = cf.gain
        return cls(
            gain_lower_us=g.lower.microseconds if g is not None else None,
            gain_upper_us=g.upper.microseconds if g is not None else None,
        )


class AnalyzeReport(StrictModel):
    """JSON report emitted by `analyze`."""

    floor_scope: str
    primal_us: float | None
    stages: tuple[StageReport, ...]
    counterfactual: CounterfactualReport | None = None

    @classmethod
    def of(cls, hier: FloorHierarchy, cf: Counterfactual | None = None) -> AnalyzeReport:
        stages = tuple(
            StageReport(
                level=st.level.value,
                lower_us=st.lower.microseconds,
                upper_us=st.upper.microseconds if st.upper is not None else None,
                optimal=st.optimal,
            )
            for st in hier.stages
        )
        return cls(
            floor_scope=hier.floor_scope.value,
            primal_us=hier.primal.microseconds if hier.primal is not None else None,
            stages=stages,
            counterfactual=CounterfactualReport.of(cf) if cf is not None else None,
        )


class OpResidualReport(StrictModel):
    """One per-`OpId` predicted-vs-measured residual entry inside `CompareReport`."""

    op_id: int
    predicted_us: float
    measured_us: float
    delta_us: float
    rel_error: float


class CompareReport(StrictModel):
    """JSON report emitted by `compare`."""

    total_predicted_lower_us: float
    total_predicted_upper_us: float
    total_measured_us: float
    unattributed_us: float
    ops: tuple[OpResidualReport, ...]

    @classmethod
    def of(cls, comp: Comparison) -> CompareReport:
        return cls(
            total_predicted_lower_us=comp.total_predicted.lower.microseconds,
            total_predicted_upper_us=comp.total_predicted.upper.microseconds,
            total_measured_us=comp.total_measured_us,
            unattributed_us=comp.unattributed_us,
            ops=tuple(
                OpResidualReport(
                    op_id=int(r.op_id),
                    predicted_us=r.predicted_us,
                    measured_us=r.measured_us,
                    delta_us=r.delta_us,
                    rel_error=r.rel_error,
                )
                for r in comp.ops
            ),
        )


class HbmExcessReport(StrictModel):
    op_id: int
    bytes: int


class BarrierExcessReport(StrictModel):
    op_id: int
    kind: str


class TransferChangeReport(StrictModel):
    op_id: int
    upper: str
    lower: str


class CodeOverflowReport(StrictModel):
    pe: int
    actual: int
    limit: int


class DiffReport(StrictModel):
    """JSON report emitted by `diff`."""

    has_drift: bool
    extra_hbm: tuple[HbmExcessReport, ...]
    extra_barriers: tuple[BarrierExcessReport, ...]
    transfer_changes: tuple[TransferChangeReport, ...]
    overflow_pes: tuple[CodeOverflowReport, ...]

    @classmethod
    def of(cls, sd: StructuralDiff) -> DiffReport:
        return cls(
            has_drift=sd.has_drift,
            extra_hbm=tuple(
                HbmExcessReport(op_id=int(x.op_id), bytes=x.bytes) for x in sd.extra_hbm
            ),
            extra_barriers=tuple(
                BarrierExcessReport(op_id=int(x.op_id), kind=x.kind) for x in sd.extra_barriers
            ),
            transfer_changes=tuple(
                TransferChangeReport(op_id=int(x.op_id), upper=x.upper, lower=x.lower)
                for x in sd.transfer_changes
            ),
            overflow_pes=tuple(
                CodeOverflowReport(pe=x.pe, actual=x.actual, limit=x.limit) for x in sd.overflow_pes
            ),
        )
