"""Three-boundary telescoping attribution and profiler observability envelope."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..ir.program import FrozenMapping
from ..ir.rlir import RlirAudit, RlirGraph
from ..ir.trace import TraceData
from .refute import (
    CompFloorCheck as CompFloorCheck,
    CompFloorStatus as CompFloorStatus,
    DifferentialCheck as DifferentialCheck,
    LawStatus as LawStatus,
    SpanCheck as SpanCheck,
    WindowCheck as WindowCheck,
    WindowSample as WindowSample,
    WindowViolation as WindowViolation,
)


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
        tot = (
            self.floor_l_us
            + self.headroom_us
            + self.w_wall_us
            + self.lowering_leak_us
            + self.hardware_law_miss_us
        )
        return abs(tot - self.t_image_us)


def build_observability_envelope(
    trace: TraceData,
    *,
    rlir: RlirGraph | None = None,
    untraced_task_us: float | None = None,
    host_wall_us: float | None = None,
    abba_samples: tuple[float, float, float, float] | None = None,
    expected_kernel: str | None = None,
) -> tuple[ObservabilityEnvelope, tuple[str, ...]]:
    warns: list[str] = []
    per_cl = {tid: max(0.0, trace.task_us - u) for tid, u in trace.cluster_union_us.items()}
    blind = max(0.0, trace.task_us - max(trace.cluster_union_us.values(), default=0.0))
    probe = trace.task_us - untraced_task_us if untraced_task_us is not None else None
    host = host_wall_us - trace.task_us if host_wall_us is not None else None
    abba = (
        max(abs(abba_samples[3] - abba_samples[0]), abs(abba_samples[2] - abba_samples[1]))
        if abba_samples
        else None
    )
    km, ratio = False, 1.0
    if expected_kernel and trace.kernel and expected_kernel not in trace.kernel:
        km = True
        warns.append(f"kernel_mismatch: trace {trace.kernel!r} != expected {expected_kernel!r}")
    if rlir is not None and rlir.commands and trace.index_hits:
        r_idx = {c.index for c in rlir.commands}
        matched = sum(1 for i in trace.index_hits if i in r_idx)
        ratio = matched / len(trace.index_hits)
        if matched == 0:
            km = True
            warns.append("kernel_mismatch: 0% of trace instruction indices matched target RLIR")
    if trace.lost_hits > 0:
        warns.append(
            f"untrusted_trace: lost_hits={trace.lost_hits} ({trace.recorded}/{trace.attempted})"
        )
    head = (
        trace.lost_hits,
        trace.lost_hits == 0 and not km,
        blind,
        FrozenMapping(per_cl),
        trace.cluster_skew_us,
    )
    return ObservabilityEnvelope(*head, probe, host, abba, km, ratio), tuple(warns)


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
    env, env_w = build_observability_envelope(
        trace,
        rlir=rlir,
        untraced_task_us=untraced_task_us,
        host_wall_us=host_wall_us,
        abba_samples=abba_samples,
        expected_kernel=expected_kernel,
    )
    t_img = untraced_task_us if untraced_task_us is not None else trace.task_us
    t_rlir, w_wall = rlir_audit.schedule_us, sum(w.us for w in rlir_audit.walls)
    headroom, leak, miss = u_visa_us - floor_l_us, t_rlir - u_visa_us - w_wall, t_img - t_rlir
    noise = env.abba_noise_us if env.abba_noise_us is not None else 0.0
    if env.kernel_mismatch:
        st = AttributionStatus.KERNEL_MISMATCH
    elif env.lost_hits > 0:
        st = AttributionStatus.UNTRUSTED_TRACE
    elif t_img + max(1e-6, noise) < floor_l_us:
        st = AttributionStatus.FLOOR_CONTRADICTED
    elif env.abba_noise_us is not None and abs(miss) <= env.abba_noise_us:
        st = AttributionStatus.WITHIN_NOISE
    else:
        st = AttributionStatus.VERIFIED
    vals = (floor_l_us, u_visa_us, w_wall, t_rlir, t_img, headroom, leak, miss)
    return Attribution(st, *vals, env, (*rlir_audit.warnings, *env_w))
