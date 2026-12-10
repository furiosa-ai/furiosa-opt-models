"""General RNGD static-clock, closure branch-exit, symbolic lowering, and span-loop laws."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal, NamedTuple

from .link_laws import require_nonneg
from .spec import Machine

ROLLED_DRAIN_SCALE = 0.80


class ZeroTripClockArtifact(NamedTuple):
    is_artifact: bool
    main_saturation_ratio: float
    apparent_static_gap_us: float
    real_headroom_us: float
    reason: str


class ClosureBranchExitReport(NamedTuple):
    predicted_3l_delta_us: float
    effective_ratio: float
    cancelled_us: float
    passes_3l_gate: bool
    hoist_if_outside: bool


class SymbolicLoweringRisk(NamedTuple):
    legal: bool
    blowup_risk: bool
    estimated_lower_s: float
    reason: str


class SpanLoopFallbackChoice(NamedTuple):
    mode: Literal["unified_even_odd_tail", "serial_fallback_loop"]
    even_rounds: int
    has_odd_tail: bool
    unified_us: float
    serial_fallback_us: float
    saved_us: float
    code_bytes_saved: int
    dominates: bool


def zero_trip_clock_artifact(
    static_gap_us: float,
    silicon_span_us: float,
    main_floor_us: float,
    *,
    has_zero_trip_loop_before: bool,
    saturation_threshold: float = 0.90,
) -> ZeroTripClockArtifact:
    """Detect static schedule stalls after a 0-trip loop that overlap on Main-saturated silicon."""
    require_nonneg(static_gap_us, silicon_span_us, main_floor_us)
    if not isfinite(saturation_threshold) or not (0.0 < saturation_threshold <= 1.0):
        raise ValueError("saturation_threshold must lie in (0.0, 1.0]")
    real_headroom = max(0.0, silicon_span_us - main_floor_us)
    sat = (main_floor_us / silicon_span_us) if silicon_span_us > 0.0 else 1.0
    is_art = (
        has_zero_trip_loop_before and static_gap_us > real_headroom and sat >= saturation_threshold
    )
    if is_art:
        reason = "zero_trip_static_clock_artifact"
    elif not has_zero_trip_loop_before:
        reason = "no_zero_trip_loop"
    elif sat < saturation_threshold:
        reason = "not_main_saturated"
    else:
        reason = "within_real_headroom"
    return ZeroTripClockArtifact(is_art, sat, static_gap_us, real_headroom, reason)


def closure_branch_exit_3l(
    m: Machine,
    delta_1l_us: float,
    *,
    runtime_if_inside_closure: bool,
    delta_3l_us: float | None = None,
    min_ratio: float = 0.92,
    max_ratio: float = 1.08,
) -> ClosureBranchExitReport:
    """Guard against runtime-if BranchExit drains inside overlapped closures cancelling 3L wins."""
    if not isfinite(delta_1l_us) or (delta_3l_us is not None and not isfinite(delta_3l_us)):
        raise ValueError("delta_1l_us and delta_3l_us must be finite")
    if not isfinite(min_ratio) or not isfinite(max_ratio) or not (0.0 < min_ratio <= max_ratio):
        raise ValueError("min_ratio and max_ratio must satisfy 0 < min_ratio <= max_ratio")
    if not (0.0 <= m.closure_branch_cancel_frac < 1.0):
        raise ValueError("closure_branch_cancel_frac must lie in [0.0, 1.0)")
    pred_3l = (
        delta_1l_us * (1.0 - m.closure_branch_cancel_frac)
        if runtime_if_inside_closure
        else delta_1l_us
    )
    cancelled = (
        abs(delta_1l_us) * m.closure_branch_cancel_frac if runtime_if_inside_closure else 0.0
    )
    eff_3l = pred_3l if delta_3l_us is None else delta_3l_us
    ratio = (eff_3l / delta_1l_us) if abs(delta_1l_us) > 1e-12 else 1.0
    passes = min_ratio <= ratio <= max_ratio
    hoist = runtime_if_inside_closure or not passes
    return ClosureBranchExitReport(pred_3l, ratio, cancelled, passes, hoist)


def symbolic_loop_lowering(
    m: Machine,
    symbolic_ternary_depth: int,
    *,
    runtime_indexed_table_in_loop: bool = False,
    dynamic_nonzero_lower_bound: bool = False,
    base_lower_s: float = 19.5,
) -> SymbolicLoweringRisk:
    """Flag multi-way symbolic loop bounds or dynamic non-zero lower bounds in IR lowering."""
    require_nonneg(symbolic_ternary_depth, base_lower_s)
    if dynamic_nonzero_lower_bound:
        return SymbolicLoweringRisk(False, False, 0.0, "dynamic_nonzero_lower_bound_rejected")
    blowup = (
        symbolic_ternary_depth >= m.max_symbolic_loop_ternary_depth or runtime_indexed_table_in_loop
    )
    if blowup:
        exp_depth = min(12, symbolic_ternary_depth + (2 if runtime_indexed_table_in_loop else 0))
        return SymbolicLoweringRisk(
            True, True, base_lower_s * (2.0 ** (exp_depth + 2)), "symbolic_ternary_blowup"
        )
    return SymbolicLoweringRisk(True, False, base_lower_s, "single_variable_or_unrolled_ok")


def span_loop_fallback_choice(
    m: Machine,
    rounds: int,
    pipelined_round_us: float,
    odd_tail_us: float,
    *,
    serial_extra_branches_per_round: int = 10,
    fallback_code_bytes: int = 8_448,
    layers: int = 1,
) -> SpanLoopFallbackChoice:
    """Compare unified even-pair pipelined loop + branchless odd tail vs serial fallback loop."""
    require_nonneg(
        rounds,
        pipelined_round_us,
        odd_tail_us,
        serial_extra_branches_per_round,
        fallback_code_bytes,
        layers - 1,
    )
    even = rounds - (rounds % 2)
    has_odd = (rounds % 2) == 1
    uni_us = layers * (even * pipelined_round_us + (odd_tail_us if has_odd else 0.0))
    ser_us = (
        layers
        * rounds
        * (pipelined_round_us + serial_extra_branches_per_round * m.loop_barrier_drain_us)
    )
    saved = ser_us - uni_us
    dominates = saved >= 0.0
    mode: Literal["unified_even_odd_tail", "serial_fallback_loop"] = (
        "unified_even_odd_tail" if dominates else "serial_fallback_loop"
    )
    return SpanLoopFallbackChoice(
        mode,
        even,
        has_odd,
        uni_us,
        ser_us,
        saved,
        fallback_code_bytes if dominates else 0,
        dominates,
    )


@dataclass(frozen=True, slots=True)
class RolledLoop:
    """Fixed-schedule rolled-loop back-edge drain vs sparse-batch compute savings."""

    envelope_rows: int
    live_rows: int
    chunk_rows: int
    op_calls: int
    compute_us: float = 0.0
    base_us: float = 0.0
    chunks: int = 1

    def __post_init__(self) -> None:
        require_nonneg(
            self.envelope_rows - 1,
            self.live_rows,
            self.chunk_rows - 1,
            self.op_calls,
            self.compute_us,
            self.base_us,
            self.chunks - 1,
        )
        if self.live_rows > self.envelope_rows:
            raise ValueError("live_rows must not exceed envelope_rows")

    @property
    def iters(self) -> int:
        if self.live_rows == 0:
            return 0
        return ceil(self.live_rows / self.chunk_rows)

    def drain_us(self, m: Machine) -> float:
        """Price pipeline drain across rolled loop back-edges under fixed scheduling."""
        back_edges = max(0, self.iters - 1)
        if back_edges == 0 or self.op_calls == 0:
            return 0.0
        per_edge = m.loop_barrier_drain_us * ROLLED_DRAIN_SCALE
        return self.chunks * self.op_calls * back_edges * per_edge

    def active_compute_us(self) -> float:
        """Return active stationary compute proportional to executed chunk fraction."""
        if self.live_rows == 0 or self.compute_us == 0.0:
            return 0.0
        frac = min(1.0, (self.iters * self.chunk_rows) / float(self.envelope_rows))
        return self.chunks * self.compute_us * frac

    def cost(self, m: Machine) -> float:
        """Return total latency: base + active stationary compute + rolled back-edge drain."""
        return self.base_us + self.active_compute_us() + self.drain_us(m)
