"""Three-boundary telescoping attribution and profiler observability envelope."""

from __future__ import annotations

from dataclasses import dataclass

from ..ir.program import FrozenMapping, StrEnum
from ..ir.rlir import RlirAudit, RlirGraph
from ..ir.trace import TraceData


class AttributionStatus(StrEnum):
    VERIFIED = "verified"
    UNTRUSTED_TRACE = "untrusted_trace"
    KERNEL_MISMATCH = "kernel_mismatch"
    FLOOR_CONTRADICTED = "floor_contradicted"
    WITHIN_NOISE = "within_noise"


@dataclass(frozen=True, slots=True)
class ObservabilityEnvelope:
    lost_hits: int
    trusted: bool
    blind_spot_us: float
    per_cluster_blind_spot_us: FrozenMapping[int, float]
    cluster_skew_us: float
    probe_overhead_us: float | None = None
    host_gap_us: float | None = None
    abba_noise_us: float | None = None
    kernel_mismatch: bool = False
    matched_ratio: float = 1.0


@dataclass(frozen=True, slots=True)
class Attribution:
    status: AttributionStatus
    floor_l_us: float
    u_visa_us: float
    w_wall_us: float
    t_rlir_us: float
    t_image_us: float
    headroom_us: float
    lowering_leak_us: float
    hardware_law_miss_us: float
    envelope: ObservabilityEnvelope
    warnings: tuple[str, ...]

    def telescoping_residual_us(self) -> float:
        total = (
            self.floor_l_us
            + self.headroom_us
            + self.w_wall_us
            + self.lowering_leak_us
            + self.hardware_law_miss_us
        )
        return abs(total - self.t_image_us)


def build_observability_envelope(
    trace: TraceData,
    *,
    rlir: RlirGraph | None = None,
    untraced_task_us: float | None = None,
    host_wall_us: float | None = None,
    abba_samples: tuple[float, float, float, float] | None = None,
    expected_kernel: str | None = None,
) -> tuple[ObservabilityEnvelope, tuple[str, ...]]:
    """Build explicit observability envelope; unmeasured terms stay None (never fabricated 0.0)."""
    warnings: list[str] = []
    per_cluster = {
        tid: max(0.0, trace.task_us - union_us) for tid, union_us in trace.cluster_union_us.items()
    }
    max_union = max(trace.cluster_union_us.values(), default=0.0)
    blind_spot = max(0.0, trace.task_us - max_union)

    probe_overhead = trace.task_us - untraced_task_us if untraced_task_us is not None else None
    host_gap = host_wall_us - trace.task_us if host_wall_us is not None else None
    abba_noise = (
        max(abs(abba_samples[3] - abba_samples[0]), abs(abba_samples[2] - abba_samples[1]))
        if abba_samples is not None
        else None
    )

    kernel_mismatch = False
    matched_ratio = 1.0
    if expected_kernel and trace.kernel and expected_kernel not in trace.kernel:
        kernel_mismatch = True
        warnings.append(f"kernel_mismatch: trace {trace.kernel!r} != expected {expected_kernel!r}")
    if rlir is not None and rlir.commands and trace.index_hits:
        rlir_indices = {c.index for c in rlir.commands}
        matched = sum(1 for idx in trace.index_hits if idx in rlir_indices)
        matched_ratio = matched / len(trace.index_hits)
        if matched == 0:
            kernel_mismatch = True
            warnings.append("kernel_mismatch: 0% of trace instruction indices matched target RLIR")
    if trace.lost_hits > 0:
        warnings.append(
            f"untrusted_trace: lost_hits={trace.lost_hits} ({trace.recorded}/{trace.attempted})"
        )

    env = ObservabilityEnvelope(
        trace.lost_hits,
        trace.lost_hits == 0 and not kernel_mismatch,
        blind_spot,
        FrozenMapping(per_cluster),
        trace.cluster_skew_us,
        probe_overhead,
        host_gap,
        abba_noise,
        kernel_mismatch,
        matched_ratio,
    )
    return env, tuple(warnings)


def attribute_boundaries(
    *,
    floor_l_us: float,
    u_visa_us: float,
    rlir_audit: RlirAudit,
    trace: TraceData,
    rlir: RlirGraph | None = None,
    untraced_task_us: float | None = None,
    host_wall_us: float | None = None,
    abba_samples: tuple[float, float, float, float] | None = None,
    expected_kernel: str | None = None,
) -> Attribution:
    """Enforce exact telescoping L -> U_visa -> T_rlir -> T_image under observability gating."""
    env, env_warnings = build_observability_envelope(
        trace,
        rlir=rlir,
        untraced_task_us=untraced_task_us,
        host_wall_us=host_wall_us,
        abba_samples=abba_samples,
        expected_kernel=expected_kernel,
    )
    # Use untraced task time for silicon verdicts when available; fall back to trace.task_us.
    t_image = untraced_task_us if untraced_task_us is not None else trace.task_us
    t_rlir = rlir_audit.schedule_us
    w_wall = sum(w.us for w in rlir_audit.walls)
    headroom = u_visa_us - floor_l_us
    lowering_leak = t_rlir - u_visa_us - w_wall
    hw_miss = t_image - t_rlir

    noise = env.abba_noise_us if env.abba_noise_us is not None else 0.0
    if env.kernel_mismatch:
        status = AttributionStatus.KERNEL_MISMATCH
    elif env.lost_hits > 0:
        status = AttributionStatus.UNTRUSTED_TRACE
    elif t_image + max(1e-6, noise) < floor_l_us:
        status = AttributionStatus.FLOOR_CONTRADICTED
    elif env.abba_noise_us is not None and abs(hw_miss) <= env.abba_noise_us:
        status = AttributionStatus.WITHIN_NOISE
    else:
        status = AttributionStatus.VERIFIED

    return Attribution(
        status,
        floor_l_us,
        u_visa_us,
        w_wall,
        t_rlir,
        t_image,
        headroom,
        lowering_leak,
        hw_miss,
        env,
        (*rlir_audit.warnings, *env_warnings),
    )
