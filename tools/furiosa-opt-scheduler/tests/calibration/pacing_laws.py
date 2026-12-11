"""DM bank NoC-timeout, VE epilogue pacing, DM fusion, PDMA split, and prefetch-ring laws."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple, assert_never

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine

DM_BANKS = 16
DM_BANK_CYCLE_BYTES = 128
NOC_TIMEOUT_CYCLES = 64
DM_NOC_UTIL_CAP_PCT = 100
SHARED_SPM_SLOTS_PER_PE = 64
PDMA_FIXED_TRANSFER_US = 35.0
PDMA_ROLLED_SPLIT_US = 53.2
EXTRA_MULTICHIP_BUFFER_SYNC_US = 5.91
CROSS_BRANCH_PDMA_SERIAL_US = 25.50
PDMA_TDMA_WAW_DRAIN_US = 31.56
ONE_CLUSTER_PREFIX_SLOWDOWN = 4.0

RingTailMode = Literal[
    "ring_full", "inplace_prefix", "breakout_unprefetched", "breakout_prefetched"
]


class DmNocTimeoutCost(NamedTuple):
    combined_util_pct: int
    noc_timeout_triggered: bool
    bank_spread_healthy: bool
    exposed_sub_us: float
    trip_us: float
    total_us: float


class SlabQuarterPacingCost(NamedTuple):
    double_buffered: bool
    block0_tdma_us: float
    stretch_per_pass_us: float
    total_stretch_us: float
    total_us: float


class VeEpilogueOrderCost(NamedTuple):
    ve_head_of_line_blocked: bool
    exposed_sink_us: float
    hol_penalty_us: float
    total_us: float


class DmElementwiseFusionCost(NamedTuple):
    hbm_dma_us: float
    compute_and_launch_us: float
    total_us: float
    fused_single_pass: bool


class VrfEvent(NamedTuple):
    kind: Literal["alloc", "free"]
    name: str
    nbytes: int = 0


class VrfSpan(NamedTuple):
    start: int
    end: int


class LocalMemoryPackCheck(NamedTuple):
    vrf_fits: bool
    vrf_peak_bytes: int
    spm_fits: bool
    spm_slots_used: int
    spm_slots_cap: int


class PdmaSplitCost(NamedTuple):
    extra_transfer_us: float
    extra_buffer_sync_us: float
    cross_branch_us: float
    waw_drain_us: float
    per_layer_overhead_us: float
    total_overhead_us: float
    total_us: float
    split_regresses: bool


class PrefixLoadClusterCost(NamedTuple):
    full_chip_us: float
    single_cluster_us: float
    latency_us: float
    slowdown: float
    total_us: float


class RingTailPrefixCost(NamedTuple):
    mode: RingTailMode
    per_layer_delta_us: float
    total_delta_us: float
    total_us: float
    ring_preserved: bool


def dm_noc_timeout_us(
    m: Machine,
    main_dmn_util_pct: int,
    sub_dmn_util_pct: int,
    sub_us: float = 0.70,
    *,
    sram_dma_in_flight: bool = True,
    inner_stride_bytes: int = 0,
    base_trip_us: float = 35.15,
    trips: int = 1,
    base_total_us: float = 0.0,
    step0_after_branch: bool = False,
) -> DmNocTimeoutCost:
    """Price Sub serialization when Main+Sub DM bank util reaches 100% under active SRAM DMA."""
    require_nonneg(main_dmn_util_pct, sub_dmn_util_pct, sub_us, inner_stride_bytes, base_trip_us)
    require_nonneg(trips - 1, base_total_us)
    m_sc, s_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us, m.sync_us / 0.75
    combined = main_dmn_util_pct + sub_dmn_util_pct
    trig = sram_dma_in_flight and combined >= DM_NOC_UTIL_CAP_PCT
    spread_ok = (inner_stride_bytes % DM_BANK_CYCLE_BYTES != 0) if inner_stride_bytes else not trig
    exp_trip = sub_us * m_sc if trig else 0.0
    trip_u = base_trip_us * m_sc + exp_trip
    br_u = 13.34 * s_sc if step0_after_branch else 0.0
    tot_u = (base_total_us * m_sc + trips * exp_trip if base_total_us else trips * trip_u) + br_u
    return DmNocTimeoutCost(combined, trig, spread_ok, exp_trip, trip_u, tot_u)


def slab_quarter_pacing_us(
    m: Machine,
    passes: int,
    slab_kib: int,
    contraction_us: float,
    *,
    quarter0_on_block0: bool = False,
    row_dma_us: float = 24.0,
    quarter_dma_us: float = 20.16,
    base_double_buf_us: float = 5909.1,
) -> SlabQuarterPacingCost:
    """Price triple-DMA block-0 stretch when slab_quarter(0) shares block 0 with two row loads."""
    require_nonneg(passes - 1, slab_kib - 1, contraction_us, row_dma_us, quarter_dma_us)
    require_nonneg(base_double_buf_us)
    d_sc, m_sc = 1.005 / m.gather_tbps, (16_000_000.0 / 0.97) / m.macs_per_pe_us
    dbl = 2 * (slab_kib + 28) <= m.sram_pages * m.sram_page_kib
    b0_dma = (2.0 * row_dma_us + (quarter_dma_us if quarter0_on_block0 else 0.0)) * d_sc
    stretch_p = max(0.0, b0_dma - contraction_us * m_sc) if dbl else 0.0
    tot_s = max(0, passes - 1) * stretch_p
    tot_u = base_double_buf_us * m_sc + (0.0 if dbl else 89.6 * d_sc) + tot_s
    return SlabQuarterPacingCost(dbl, b0_dma, stretch_p, tot_s, tot_u)


def ve_epilogue_order_us(
    m: Machine,
    blocks: int,
    contraction_us: float,
    ve_sink_us: float,
    *,
    fused: bool = True,
    sink_before_fill: bool = False,
    prefetch_blocks: int = 24,
) -> VeEpilogueOrderCost:
    """Price VE-locked contraction head-of-line blocking when VE sink precedes non-VE fill/DMA."""
    require_nonneg(blocks - 1, contraction_us, ve_sink_us, prefetch_blocks)
    m_sc, d_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us, 1.005 / m.gather_tbps
    body_u = (blocks * contraction_us + 152.6) * m_sc
    if not fused:
        epi_u = 702.3 * d_sc
        return VeEpilogueOrderCost(False, epi_u, 0.0, body_u + epi_u)
    exp_u = blocks * ve_sink_us * m_sc
    hol_u = (blocks * 2.85 * m_sc + prefetch_blocks * 38.0 * d_sc) if sink_before_fill else 0.0
    return VeEpilogueOrderCost(sink_before_fill, exp_u, hol_u, body_u + exp_u + hol_u)


def dm_elementwise_fusion_us(m: Machine, hbm_mb: float, passes: int = 1) -> DmElementwiseFusionCost:
    """Price single-pass DM elementwise fusion vs multi-pass HBM round-trip."""
    require_nonneg(hbm_mb, passes - 1)
    dma_u = (hbm_mb * 1000.0) / (850.0 * (m.gather_tbps / 1.005))
    comp_u = (40.7 + passes * 4.3) * (m.sync_us / 0.75)
    return DmElementwiseFusionCost(dma_u, comp_u, dma_u + comp_u, passes == 1)


def check_local_memory_pack(
    vrf_events: Sequence[VrfEvent],
    *,
    vrf_cap_bytes: int = 8192,
    spm_base_slots: int = 45,
    spm_extra_slots: int = 0,
) -> LocalMemoryPackCheck:
    """Simulate first-fit VRF slot reuse and shared-SPM 64-line/PE scalar budget."""
    require_nonneg(vrf_cap_bytes - 1, spm_base_slots, spm_extra_slots)
    live: dict[str, VrfSpan] = {}
    vrf_ok, peak = True, 0
    for ev in vrf_events:
        if ev.kind == "free":
            live.pop(ev.name, None)
            continue
        require_nonneg(ev.nbytes)
        placed, cur = -1, 0
        for sp in sorted(live.values()):
            if sp.start - cur >= ev.nbytes:
                placed = cur
                break
            cur = max(cur, sp.end)
        if placed < 0 and vrf_cap_bytes - cur >= ev.nbytes:
            placed = cur
        if placed < 0:
            vrf_ok = False
        else:
            live[ev.name] = VrfSpan(placed, placed + ev.nbytes)
            peak = max(peak, placed + ev.nbytes)
    used = spm_base_slots + spm_extra_slots
    return LocalMemoryPackCheck(
        vrf_ok, peak, used <= SHARED_SPM_SLOTS_PER_PE, used, SHARED_SPM_SLOTS_PER_PE
    )


def pdma_split_pipeline_us(
    m: Machine,
    pdma_transfers: int,
    *,
    baseline_transfers: int = 1,
    extra_multichip_buffers: int = 0,
    cross_branch_pdma: bool = False,
    pdma_tdma_shared_buffer: bool = False,
    layers: int = 43,
    base_step_us: float = 0.0,
) -> PdmaSplitCost:
    """Price multi-chip PDMA transfer-count floor, for->if serialization, and WAW drain."""
    require_nonneg(pdma_transfers, baseline_transfers, extra_multichip_buffers, layers - 1)
    require_nonneg(base_step_us)
    c_sc, d_sc = m.multi_chip_sync_us / 12.0, 1.005 / m.gather_tbps
    extra_x = max(0, pdma_transfers - baseline_transfers) * PDMA_ROLLED_SPLIT_US * c_sc
    extra_buf = extra_multichip_buffers * EXTRA_MULTICHIP_BUFFER_SYNC_US * c_sc
    br_u = CROSS_BRANCH_PDMA_SERIAL_US * c_sc if cross_branch_pdma else 0.0
    waw_u = PDMA_TDMA_WAW_DRAIN_US * c_sc if pdma_tdma_shared_buffer else 0.0
    per_l = extra_x + extra_buf + br_u + waw_u
    tot_oh = layers * per_l
    return PdmaSplitCost(
        extra_x, extra_buf, br_u, waw_u, per_l, tot_oh, base_step_us * d_sc + tot_oh, per_l > 0.0
    )


def single_cluster_prefix_load_us(
    m: Machine,
    total_bytes: int,
    *,
    single_cluster: bool = False,
    layers: int = 1,
    base_step_us: float = 0.0,
) -> PrefixLoadClusterCost:
    """Price single-cluster prefix DM load (4x slower per byte) vs full-chip DM view load."""
    require_nonneg(total_bytes, layers - 1, base_step_us)
    d_sc = 1.005 / m.gather_tbps
    full_u = m.store_launch_us + total_bytes / (m.gather_tbps * 1e6) if total_bytes > 0 else 0.0
    s_u = full_u * ONE_CLUSTER_PREFIX_SLOWDOWN
    lat_u = s_u if single_cluster else full_u
    d_u = (s_u - full_u) if single_cluster else 0.0
    tot_u = (base_step_us * d_sc + layers * d_u) if base_step_us > 0.0 else (layers * lat_u)
    return PrefixLoadClusterCost(
        full_u, s_u, lat_u, ONE_CLUSTER_PREFIX_SLOWDOWN if single_cluster else 1.0, tot_u
    )


def ring_tail_prefix_us(
    m: Machine,
    mode: RingTailMode,
    *,
    ring_depth: int = 3,
    layers: int = 43,
    base_step_us: float = 99_545.0,
) -> RingTailPrefixCost:
    """Price partial-tail ring breakout vs in-place prefix inside a >=2-ahead prefetch ring."""
    require_nonneg(ring_depth - 1, layers - 1, base_step_us)
    d_sc = 1.005 / m.gather_tbps
    match mode:
        case "ring_full":
            per_l, preserved = 0.0, True
        case "inplace_prefix":
            per_l, preserved = -0.56 * d_sc, True
        case "breakout_unprefetched":
            per_l, preserved = (4.42 if ring_depth >= 2 else 1.20) * d_sc, False
        case "breakout_prefetched":
            per_l, preserved = 1.77 * d_sc, False
        case unreachable:
            assert_never(unreachable)
    tot_d = layers * per_l
    return RingTailPrefixCost(mode, per_l, tot_d, base_step_us * d_sc + tot_d, preserved)
