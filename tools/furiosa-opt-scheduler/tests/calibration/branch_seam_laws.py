"""Branch-exclusive selection, 2-half collective overlap, control drains, and switch/gather laws."""

from __future__ import annotations

from typing import Final, Literal, NamedTuple, assert_never

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine

OWNED_TODM_BOUNCE_R256_US: Final[float] = 430.0
OWNED_TODM_BOUNCE_R1024_US: Final[float] = 700.0
SEAM_BASE_US: Final[float] = 10.874
SEAM_ROW_SLOPE_US: Final[float] = 0.000911
SLAB_AFTER_SEND_PENALTY_US: Final[float] = 5.4
PDMA_TDMA_CONTENTION_FACTOR: Final[float] = 135.0 / 98.5
SCATTER_64B_256E_US: Final[float] = 4.10
SCATTER_128B_128E_US: Final[float] = 0.99
RING_BCAST_START_US: Final[float] = 0.92
RING_BCAST_FLIT_US: Final[float] = 0.2561
INTER_XPOSE_START_US: Final[float] = 1.334
INTER_XPOSE_TICK_US: Final[float] = 0.00093359375
DM_BCAST_8TO256_FLOOR_US: Final[float] = 1.15
DM_BCAST_8TO256_US_PER_B: Final[float] = 0.00071
DM_SWAP_PURE_512K_US: Final[float] = 2.42
DM_SWAP_XPOSE_512K_US: Final[float] = 4.16
GATHER_32B_US_PER_ENTRY: Final[float] = 69.18 / 2_048.0
DYN_FP8_QUANT_OVERHEAD_US: Final[float] = 15.0
NARROW_512_WT_DELTA_US: Final[float] = 2.1

BranchPolicy = Literal["taken_only", "sum_all_arms"]
SwitchNarrowMode = Literal[
    "custom_broadcast_ring",
    "inter_transpose_stride",
    "dm_broadcast_8to256",
    "dm_cluster_swap",
    "narrow_32b_gather",
    "narrow_bf16_vs_fp8_linear",
]


class BranchExclusiveKvCost(NamedTuple):
    active_branch_us: float
    owned_todm_penalty_us: float
    shared_input_aliased: bool
    total_us: float


class LinearScatterSeamCost(NamedTuple):
    exposed_collective_us: float
    post_send_slab_penalty_us: float
    interlayer_seam_saved_us: float
    total_us: float


class ControlDrainContentionCost(NamedTuple):
    main_before_if_stall_us: float
    cf_entry_drain_us: float
    pdma_us: float
    bcast_exposed_us: float
    scatter_us: float
    coloring_64_safe: bool
    total_us: float


class SwitchNarrowGatherCost(NamedTuple):
    op_us: float
    prefer_alternative: bool
    total_us: float


def branch_exclusive_and_shared_kv_us(
    m: Machine,
    taken_arm_us: float,
    untaken_arm_us: float,
    *,
    policy: BranchPolicy = "taken_only",
    rows: int = 256,
    owned_to_dm: bool = True,
    base_layer_us: float = 0.0,
) -> BranchExclusiveKvCost:
    """Evaluate active taken branch only (no arm summation) and owned DM nested-loop aliasing."""
    require_nonneg(taken_arm_us, untaken_arm_us, rows - 1, base_layer_us)
    d_sc = 1.005 / m.gather_tbps
    match policy:
        case "taken_only":
            br_u = taken_arm_us * d_sc
        case "sum_all_arms":
            br_u = (taken_arm_us + untaken_arm_us) * d_sc
        case unreachable:
            assert_never(unreachable)
    f = min(1.0, max(0.0, (rows - 256.0) / 768.0))
    own_pen = (
        0.0
        if owned_to_dm
        else (
            OWNED_TODM_BOUNCE_R256_US + (OWNED_TODM_BOUNCE_R1024_US - OWNED_TODM_BOUNCE_R256_US) * f
        )
        * d_sc
    )
    return BranchExclusiveKvCost(
        br_u, own_pen, not owned_to_dm, base_layer_us * d_sc + br_u + own_pen
    )


def linear_scatter_overlap_seam_us(
    m: Machine,
    main_half0_us: float,
    main_half1_us: float,
    rs_half0_us: float,
    rs_half1_us: float,
    *,
    rendezvous_us: float = 1.5,
    split_2half: bool = True,
    preloaded_half1_slabs: bool = True,
    post_send_slabs: int = 0,
    layers: int = 1,
    rows: int = 256,
    fused_interlayer_seam: bool = False,
    base_step_us: float = 0.0,
) -> LinearScatterSeamCost:
    """Price 2-half RS(half0)||Main(half1) PCIe overlap and inter-layer scatter-norm seams."""
    require_nonneg(main_half0_us, main_half1_us, rs_half0_us, rs_half1_us, rendezvous_us)
    require_nonneg(post_send_slabs, layers - 1, rows - 1, base_step_us)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    c_sc, d_sc, s_sc = m.pcie_bidir_us_per_mib / 39.35, 1.005 / m.gather_tbps, m.sync_us / 0.75
    m0, m1, r0, r1, rv = (
        main_half0_us * m_sc,
        main_half1_us * m_sc,
        rs_half0_us * c_sc,
        rs_half1_us * c_sc,
        rendezvous_us * s_sc,
    )
    slab_pen = (
        max(1, post_send_slabs) * SLAB_AFTER_SEND_PENALTY_US * d_sc
        if (split_2half and not preloaded_half1_slabs)
        else 0.0
    )
    exp = (m0 + max(r0, m1) + r1 + rv + slab_pen) if split_2half else (m0 + m1 + r0 + r1 + rv)
    seam = (
        (layers - 1) * (SEAM_BASE_US + SEAM_ROW_SLOPE_US * rows) * d_sc
        if (fused_interlayer_seam and layers > 1)
        else 0.0
    )
    return LinearScatterSeamCost(exp, slab_pen, seam, base_step_us * d_sc + exp - seam)


def control_drain_contention_scatter_us(
    m: Machine,
    *,
    main_before_dma_if: bool = False,
    main_op_us: float = 0.0,
    if_dma_us: float = 33.0,
    if_main_us: float = 0.0,
    inflight_before_cf_entry: bool = False,
    inflight_drain_us: float = 0.0,
    pdma_uncontested_us: float = 0.0,
    pdma_overlaps_tdma: bool = False,
    bcast_op_us: float = 0.0,
    concurrent_dma_us: float = 0.0,
    scatter_entries: int = 0,
    scatter_coalesced_128b: bool = True,
    cond_dm_drop_across_cf: bool = False,
    hoisted_load_before_tile_loop: bool = False,
    direct_stationary_hbm_across_branch: bool = False,
    layers: int = 1,
    base_step_us: float = 0.0,
) -> ControlDrainContentionCost:
    """Price Main-before-DMA-if, CF-entry drains, PDMA contention, and 128-B scatter."""
    require_nonneg(main_op_us, if_dma_us, if_main_us, inflight_drain_us, pdma_uncontested_us)
    require_nonneg(bcast_op_us, concurrent_dma_us, scatter_entries, layers - 1, base_step_us)
    d_sc, c_sc = 1.005 / m.gather_tbps, m.pcie_bidir_us_per_mib / 39.35
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    mb_if = main_op_us * layers * m_sc if (main_before_dma_if and if_dma_us > if_main_us) else 0.0
    cf_dr = inflight_drain_us * layers * d_sc if inflight_before_cf_entry else 0.0
    pdma_u = (
        pdma_uncontested_us * (PDMA_TDMA_CONTENTION_FACTOR if pdma_overlaps_tdma else 1.0) * c_sc
    )
    bcast_exp = max(0.0, bcast_op_us - concurrent_dma_us) * layers * m_sc
    raw_s = SCATTER_128B_128E_US if scatter_coalesced_128b else SCATTER_64B_256E_US
    ref_e = 128.0 if scatter_coalesced_128b else 256.0
    scat_u = (raw_s * (scatter_entries / ref_e) * layers * d_sc) if scatter_entries > 0 else 0.0
    safe64 = not (
        cond_dm_drop_across_cf
        or hoisted_load_before_tile_loop
        or direct_stationary_hbm_across_branch
    )
    tot_u = base_step_us * d_sc + mb_if + cf_dr + pdma_u + bcast_exp + scat_u
    return ControlDrainContentionCost(mb_if, cf_dr, pdma_u, bcast_exp, scat_u, safe64, tot_u)


def switch_ring_narrow_gather_us(
    m: Machine,
    mode: SwitchNarrowMode,
    *,
    flits: int = 64,
    ring_size: int = 256,
    slice1: int = 2,
    slice0: int = 1,
    bytes_per_slice: int = 256,
    calls: int = 1,
    bytes_per_cluster: int = 524_288,
    transpose_in_slice: bool = False,
    entries: int = 2_048,
    burst_bytes: int = 32,
    groups: int = 1,
    use_dynamic_fp8: bool = False,
    base_us: float = 0.0,
) -> SwitchNarrowGatherCost:
    """Price ring broadcast, InterTranspose stride, 8->256 floor, 32-B gather, narrow BF16."""
    require_nonneg(flits - 1, ring_size - 1, slice1 - 1, slice0 - 1, bytes_per_slice, calls - 1)
    require_nonneg(bytes_per_cluster, entries, burst_bytes - 1, groups - 1, base_us)
    b_sc, it_sc = m.broadcast_tick_us / 0.001, m.inter_transpose_tick_us / 0.0077
    d_sc, s_sc = 1.005 / m.gather_tbps, 0.180 / m.sram_tdma_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    match mode:
        case "custom_broadcast_ring":
            op_u = (RING_BCAST_START_US + flits * (ring_size / 256.0) * RING_BCAST_FLIT_US) * b_sc
            alt = ring_size >= 64
        case "inter_transpose_stride":
            op_u = (INTER_XPOSE_START_US + flits * slice1 * slice0 * INTER_XPOSE_TICK_US) * it_sc
            alt = slice0 > 1
        case "dm_broadcast_8to256":
            op_u = (
                calls * DM_BCAST_8TO256_FLOOR_US + bytes_per_slice * DM_BCAST_8TO256_US_PER_B
            ) * s_sc
            alt = calls > 1
        case "dm_cluster_swap":
            ref = DM_SWAP_XPOSE_512K_US if transpose_in_slice else DM_SWAP_PURE_512K_US
            op_u = ref * (bytes_per_cluster / 524_288.0) * s_sc
            alt = transpose_in_slice
        case "narrow_32b_gather":
            bw_fl = (entries * burst_bytes) / (m.gather_tbps * 1e6)
            desc = (
                entries * GATHER_32B_US_PER_ENTRY * d_sc
                if burst_bytes <= 32
                else groups * (3.48125 if burst_bytes >= 512 else 2.78) * d_sc
            )
            op_u, alt = max(bw_fl, desc), burst_bytes <= 32
        case "narrow_bf16_vs_fp8_linear":
            op_u = (
                (DYN_FP8_QUANT_OVERHEAD_US * m_sc - NARROW_512_WT_DELTA_US * d_sc)
                if use_dynamic_fp8
                else 0.0
            )
            alt = use_dynamic_fp8
        case unreachable:
            assert_never(unreachable)
    return SwitchNarrowGatherCost(op_u, alt, base_us * d_sc + op_u)
