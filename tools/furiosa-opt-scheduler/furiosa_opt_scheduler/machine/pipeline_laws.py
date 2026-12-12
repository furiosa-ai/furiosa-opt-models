"""General StoTrf TRF hazard, cluster-split prefix, gather/Broadcast1 overlap, and VE order laws."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Literal, NamedTuple, assert_never

from .link_laws import require_nonneg
from .spec import Machine


class VeStage(StrEnum):
    LOGIC = "logic"
    FXP = "fxp"
    CLIP = "clip"
    FP = "fp"
    FP_DIV = "fp_div"


class VeStageFusionResult(NamedTuple):
    fusable_single_pass: bool
    required_passes: int
    extra_pass_us: float
    reason: str


class ColdEntryFloor(NamedTuple):
    comp_floor_us: float
    cold_entry_dma_us: float
    effective_floor_us: float
    cold_entry_required: bool
    cold_entry_share: float


class SotrfHazardReport(NamedTuple):
    unsafe_corruption: bool
    lowering_overhead_us: float
    exposed_bcast_us: float
    total_penalty_us: float
    reason: str


class ClusterSplitReport(NamedTuple):
    serialized: bool
    penalty_us: float
    byte_saved_us: float
    net_delta_us: float
    prefer_unified: bool


class GatherOverlapReport(NamedTuple):
    exposed_stall_us: float
    hidden_us: float
    fully_hidden: bool
    placement: Literal[
        "no_gather",
        "hidden_under_long_contraction",
        "hidden_under_contraction",
        "stalled_behind_queued_dma",
        "partially_exposed",
    ]


class SwitchBroadcastOverlap(NamedTuple):
    wall_us: float
    optimal_wall_us: float
    serialized_penalty_us: float
    three_engine_overlapped: bool


def sto_trf(
    m: Machine, slabs: float, *, stationary: bool = False, sub_strided: bool = False
) -> float:
    require_nonneg(slabs)
    base = slabs * (m.stationary_us if stationary else m.slab_us)
    return base * m.sub_strided_factor if sub_strided else base


def ve_stage_rank(stage: VeStage) -> int:
    """Return one-way hardware VE pipeline rank (Logic->Fxp->Clip->Fp->FpDiv)."""
    match stage:
        case VeStage.LOGIC:
            return 0
        case VeStage.FXP:
            return 1
        case VeStage.CLIP:
            return 2
        case VeStage.FP:
            return 3
        case VeStage.FP_DIV:
            return 4
        case unreachable:
            assert_never(unreachable)


def check_ve_stage_fusion(
    m: Machine, stages: Sequence[VeStage], *, pass_overhead_us: float | None = None
) -> VeStageFusionResult:
    """Enforce one-way VE stage order, forbidding Clip->Logic and FpDiv->Fp in one pass."""
    if pass_overhead_us is not None:
        require_nonneg(pass_overhead_us)
    if not stages:
        return VeStageFusionResult(True, 0, 0.0, "empty_pipeline")
    passes = 1
    saw_clip_to_logic = False
    saw_fpdiv_to_fp = False
    prev = stages[0]
    for cur in stages[1:]:
        if ve_stage_rank(cur) < ve_stage_rank(prev):
            passes += 1
            if prev == VeStage.CLIP and cur == VeStage.LOGIC:
                saw_clip_to_logic = True
            elif prev == VeStage.FP_DIV and cur == VeStage.FP:
                saw_fpdiv_to_fp = True
        prev = cur
    if passes == 1:
        return VeStageFusionResult(True, 1, 0.0, "monotonic_pipeline_order")
    oh = m.tu_start_us if pass_overhead_us is None else pass_overhead_us
    if saw_fpdiv_to_fp:
        reason = "fpdiv_to_fp_loopback_forbidden"
    elif saw_clip_to_logic:
        reason = "clip_to_logic_loopback_forbidden"
    else:
        reason = "backward_stage_order"
    return VeStageFusionResult(False, passes, (passes - 1) * oh, reason)


def short_kernel_cold_entry_floor_us(
    m: Machine,
    comp_floor_us: float,
    cold_entry_dma_us: float,
    *,
    steady_state_prefetched: bool = False,
) -> ColdEntryFloor:
    """Add exposed cold-entry DMA to compute floor on isolated short (<30 us) kernels."""
    require_nonneg(comp_floor_us, cold_entry_dma_us)
    req = (
        comp_floor_us < m.short_kernel_cold_entry_max_us
        and not steady_state_prefetched
        and cold_entry_dma_us > 0.0
    )
    exposed = cold_entry_dma_us if req else 0.0
    eff = comp_floor_us + exposed
    return ColdEntryFloor(comp_floor_us, exposed, eff, req, (exposed / eff) if eff > 0.0 else 0.0)


def sotrf_trf_hazard(
    m: Machine,
    sotrf_calls: int,
    *,
    main_trf_live: bool = True,
    bcast_us: float | None = None,
    serialize_after_drop: bool = True,
) -> SotrfHazardReport:
    """Guard contiguous Sub Broadcast1->StoTrf lowering against live Main TRF concurrency."""
    require_nonneg(sotrf_calls)
    if bcast_us is not None:
        require_nonneg(bcast_us)
    lower_u = sotrf_calls * m.sotrf_lowering_overhead_us
    if sotrf_calls == 0 or not main_trf_live:
        return SotrfHazardReport(False, lower_u, 0.0, lower_u, "main_trf_free")
    span = m.sotrf_hazard_exposed_bcast_us if bcast_us is None else bcast_us
    if serialize_after_drop:
        return SotrfHazardReport(False, lower_u, span, lower_u + span, "serialized_after_trf_drop")
    return SotrfHazardReport(True, lower_u, 0.0, lower_u, "concurrent_sotrf_corrupts_main_trf")


def cluster_split_prefix_penalty_us(
    m: Machine,
    total_bytes: int,
    *,
    active_clusters: int = 2,
    byte_reduction_frac: float = 0.0,
) -> ClusterSplitReport:
    """Price cluster serialization from splitting bulk HBM<->DM into view + prefix per cluster."""
    require_nonneg(total_bytes, active_clusters - 1, byte_reduction_frac)
    if byte_reduction_frac > 1.0:
        raise ValueError("byte_reduction_frac must lie in [0.0, 1.0]")
    if active_clusters <= 1 or total_bytes == 0:
        return ClusterSplitReport(False, 0.0, 0.0, 0.0, True)
    extra_c = active_clusters - 1
    scaled = m.cluster_split_prefix_penalty_40m_us * (total_bytes / 41_943_040.0) * extra_c
    pen = max(extra_c * m.core_sync_us, scaled)
    saved = (total_bytes * byte_reduction_frac) / (m.gather_tbps * 1e6)
    net = pen - saved
    return ClusterSplitReport(True, pen, saved, net, net >= 0.0)


def gather_overlap_placement(
    m: Machine,
    gather_us: float,
    *,
    queued_dma_us: float = 0.0,
    active_contraction_us: float = 0.0,
) -> GatherOverlapReport:
    """Compare gather behind queued DMA (queued+gather stall) vs under a >=40 us contraction."""
    require_nonneg(gather_us, queued_dma_us, active_contraction_us)
    if gather_us == 0.0:
        return GatherOverlapReport(0.0, 0.0, True, "no_gather")
    exposed = max(0.0, queued_dma_us + gather_us - active_contraction_us)
    hidden = min(gather_us, max(0.0, active_contraction_us - queued_dma_us))
    if queued_dma_us == 0.0 and exposed == 0.0:
        tag: Literal["hidden_under_long_contraction", "hidden_under_contraction"] = (
            "hidden_under_long_contraction"
            if active_contraction_us >= m.long_contraction_hide_min_us
            else "hidden_under_contraction"
        )
        return GatherOverlapReport(0.0, hidden, True, tag)
    if queued_dma_us > 0.0:
        return GatherOverlapReport(exposed, hidden, exposed == 0.0, "stalled_behind_queued_dma")
    return GatherOverlapReport(exposed, hidden, False, "partially_exposed")


def switch_broadcast_overlap_us(
    main_us: float,
    next_dma_us: float,
    bcast_us: float,
    *,
    dma_before_bcast: bool = True,
    main_before_bcast: bool = True,
) -> SwitchBroadcastOverlap:
    """Model Sub Broadcast1 issuer-hold: issue Main and next DMA before Broadcast1 to overlap."""
    require_nonneg(main_us, next_dma_us, bcast_us)
    opt = max(main_us, next_dma_us, bcast_us)
    if main_before_bcast and dma_before_bcast:
        return SwitchBroadcastOverlap(opt, opt, 0.0, True)
    if main_before_bcast:
        wall = max(main_us, bcast_us + next_dma_us)
    elif dma_before_bcast:
        wall = max(next_dma_us, bcast_us + main_us)
    else:
        wall = bcast_us + max(main_us, next_dma_us)
    return SwitchBroadcastOverlap(wall, opt, wall - opt, False)


def sub_window_compatibility_stall_us(
    m: Machine,
    main_phase: Literal["calculate_no_ve", "multiply_with_ve"],
    sub_op: Literal["ve_pointwise", "transpose_switch"],
    main_us: float,
    sub_us: float,
    *,
    stall_wait_us: float = 0.0,
) -> float:
    """Price exposed stall when Sub VE overlaps Multiply or Sub Transpose overlaps Calculate."""
    require_nonneg(main_us, sub_us, stall_wait_us)
    incompatible = (main_phase == "multiply_with_ve" and sub_op == "ve_pointwise") or (
        main_phase == "calculate_no_ve" and sub_op == "transpose_switch"
    )
    scale = m.sync_us / 0.75
    return (sub_us + stall_wait_us) * scale if incompatible else max(0.0, sub_us - main_us) * scale
