"""DM shuffle cliff, Sub-across-TDMA, ring-switch contention, W8A8 crossover, and sync slack."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, assert_never

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine

ROWDM_SHUFFLE_256B_US = 43.054
ROWDM_SHUFFLE_32B_US = 44.465
HBM_INDM_256B_US = 13.862
HBM_INDM_32B_US = 23.630
HILLIS_STEELE_STAGE_US = 2.0625
MID_QUANT_SPREAD_GRP_US = 10.1
NAIVE_CLUSTER_SYNC_US = 1.10

ShuffleSource = Literal["row_dm", "hbm_tensor"]
CompactionMode = Literal["butterfly", "max_scan"]


class RowDmShuffleCost(NamedTuple):
    rowdm_us: float
    hbm_us: float
    selected_us: float
    slowdown_ratio: float
    prefer_hbm: bool
    total_us: float


class SubAcrossTdmaCost(NamedTuple):
    serialized: bool
    stall_per_group_us: float
    step_us: float
    total_stall_us: float
    total_us: float


class SubBcastMainVruCost(NamedTuple):
    contended: bool
    isolated_main_us: float
    contention_penalty_us: float
    contended_main_us: float
    slowdown_ratio: float
    total_penalty_us: float


class W8A8SmallKCrossoverCost(NamedTuple):
    w8a16_exp_us: float
    w8a8_exp_us: float
    selected_exp_us: float
    contraction_saving_per_grp_us: float
    exposed_quant_per_grp_us: float
    net_delta_per_grp_us: float
    total_us: float
    w8a8_wins: bool


class ButterflyCompactionCost(NamedTuple):
    mode: CompactionMode
    stages: int
    prefix_sum_us: float
    compaction_us: float
    compute_us: float
    total_us: float
    logarithmic_compaction: bool


class SplitPhaseClusterSyncCost(NamedTuple):
    already_satisfied: bool
    pair_stall_us: float
    naive_fixed_barrier_us: float
    per_layer_stall_us: float
    total_stall_us: float
    total_us: float


def rowdm_indm_shuffle_us(
    m: Machine,
    width: int,
    rows: int = 256,
    *,
    source: ShuffleSource = "hbm_tensor",
    chunk_bytes: int | None = None,
    passes: int = 1,
    projections: int = 1,
    base_layer_us: float = 0.0,
) -> RowDmShuffleCost:
    """Price 256-slice RowDm(128x2)->InDm(16x16) all-to-all shuffle cliff vs HBM->InDm load."""
    require_nonneg(width - 1, rows - 1, passes - 1, projections - 1, base_layer_us)
    chunk = min(256, max(32, width // 8)) if chunk_bytes is None else chunk_bytes
    require_nonneg(chunk - 1)
    d_sc, s_sc = 1.005 / m.gather_tbps, 0.180 / m.sram_tdma_tbps
    row_sc = rows / 256.0
    narrow_frac = max(0.0, min(1.0, (256.0 - chunk) / 224.0))
    width_sc = max(1.0, width / 2048.0)
    hbm_base = HBM_INDM_256B_US + (HBM_INDM_32B_US - HBM_INDM_256B_US) * narrow_frac
    hbm_u = hbm_base * row_sc * width_sc * d_sc
    rdm_base = ROWDM_SHUFFLE_256B_US + (ROWDM_SHUFFLE_32B_US - ROWDM_SHUFFLE_256B_US) * narrow_frac
    rdm_u = rdm_base * row_sc * width_sc * s_sc
    if source == "row_dm":
        sel_u = rdm_u
    elif source == "hbm_tensor":
        sel_u = hbm_u
    else:
        assert_never(source)
    ratio = rdm_u / hbm_u if hbm_u > 0.0 else 1.0
    prefer_hbm = passes == 1 and hbm_u < rdm_u
    delta = max(0.0, sel_u - hbm_u)
    tot_u = (
        base_layer_us * d_sc + projections * delta if base_layer_us > 0.0 else projections * sel_u
    )
    return RowDmShuffleCost(rdm_u, hbm_u, sel_u, ratio, prefer_hbm, tot_u)


def sub_live_across_tdma_us(
    m: Machine,
    tdma_fifo_us: float,
    base_tu_us: float = 1.21,
    *,
    sub_live_across_tdma: bool = True,
    source_graph_order: bool = True,
    groups: int = 1,
    base_window_us: float = 0.0,
) -> SubAcrossTdmaCost:
    """Price Sub-preload serialization behind TDMA FIFO under source-graph ordering."""
    require_nonneg(tdma_fifo_us, base_tu_us, groups - 1, base_window_us)
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    ser = sub_live_across_tdma and source_graph_order and tdma_fifo_us > 0.0
    stall_g = tdma_fifo_us * d_sc if ser else 0.0
    step_u = base_tu_us * m_sc + stall_g
    tot_stall = groups * stall_g
    tot_u = base_window_us * m_sc + tot_stall if base_window_us > 0.0 else groups * step_u
    return SubAcrossTdmaCost(ser, stall_g, step_u, tot_stall, tot_u)


def sub_bcast_main_vru_contention_us(
    m: Machine,
    isolated_main_us: float,
    sub_bcast_us: float = 1.901,
    *,
    overlap_fraction: float = 1.0,
    groups: int = 1,
) -> SubBcastMainVruCost:
    """Price inter-slice ring contention when Sub CustomBroadcast overlaps Main inter-slice VRU."""
    require_nonneg(isolated_main_us, sub_bcast_us, overlap_fraction, groups - 1)
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    sw_sc = m.broadcast_tick_us / 0.001
    frac = min(1.0, overlap_fraction)
    iso = isolated_main_us * m_sc
    pen = sub_bcast_us * frac * sw_sc
    cont = iso + pen
    ratio = cont / iso if iso > 0.0 else 1.0
    return SubBcastMainVruCost(pen > 0.0, iso, pen, cont, ratio, groups * pen)


def w8a8_small_k_crossover_us(
    m: Machine,
    k: int,
    n: int,
    *,
    wave: int = 8,
    use_w8a8: bool = True,
    quant_spread_per_grp_us: float = MID_QUANT_SPREAD_GRP_US,
    quant_overlap_us: float = 0.0,
    groups: int = 1,
    active_slices: int = 512,
    base_window_us: float = 0.0,
) -> W8A8SmallKCrossoverCost:
    """Price W8A8 vs W8A16 small-K crossover against per-group MidQuant + 4->256 DM spread."""
    require_nonneg(
        k - 1,
        n - 1,
        wave - 1,
        quant_spread_per_grp_us,
        quant_overlap_us,
        groups - 1,
        active_slices - 1,
        base_window_us,
    )
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc = 1.005 / m.gather_tbps
    t_sc = m.tu_start_us / 0.6
    sl_sc = 512.0 / min(512, active_slices)
    n_passes = max(1, math.ceil(n / 2048.0))
    w_sc = max(1.0, wave / 8.0) * n_passes * sl_sc
    w16_exp = (0.206 * t_sc + 0.0009053 * k * m_sc) * w_sc
    w8_exp = (0.1734 * t_sc + 0.00050615 * k * m_sc) * w_sc
    save_g = wave * (w16_exp - w8_exp)
    exp_q = max(0.0, quant_spread_per_grp_us - quant_overlap_us) * d_sc
    net_g = exp_q - save_g
    wins = save_g > exp_q
    sel_exp = w8_exp if use_w8a8 else w16_exp
    if base_window_us > 0.0:
        tot_u = base_window_us * m_sc + (groups * net_g if use_w8a8 else 0.0)
    else:
        tot_u = groups * (wave * sel_exp + (exp_q if use_w8a8 else 0.0))
    return W8A8SmallKCrossoverCost(w16_exp, w8_exp, sel_exp, save_g, exp_q, net_g, tot_u, wins)


def butterfly_compaction_us(
    m: Machine,
    rows: int,
    waves: int = 1,
    *,
    mode: CompactionMode = "butterfly",
    wave_group: int = 8,
    compute_base_us: float = 0.0,
    fixed_overhead_us: float = 0.0,
) -> ButterflyCompactionCost:
    """Price O(log R) Hillis-Steele butterfly compaction + wave-group pipelining vs max-scan."""
    require_nonneg(rows - 1, waves - 1, wave_group - 1, compute_base_us, fixed_overhead_us)
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    stages = max(1, math.ceil(math.log2(max(2, rows))))
    prefix_u = stages * HILLIS_STEELE_STAGE_US * d_sc
    if mode == "butterfly":
        comp_u = prefix_u + 2.60 * max(0, waves - 1) * s_sc
    elif mode == "max_scan":
        comp_u = (212.40 + 73.68 * max(0, waves - 1)) * (rows / 256.0) * s_sc
    else:
        assert_never(mode)
    if compute_base_us == 0.0:
        tu_u = 0.0
    elif wave_group >= 8:
        tu_u = compute_base_us * m_sc
    else:
        unpipe = (8 - wave_group) / 7.0
        wave_frac = min(1.0, max(0, waves - 1) / 31.0)
        tu_u = compute_base_us * (1.0 + 1.3396 * unpipe * wave_frac) * m_sc
    tot_u = comp_u + tu_u + fixed_overhead_us * d_sc
    return ButterflyCompactionCost(mode, stages, prefix_u, comp_u, tu_u, tot_u, mode == "butterfly")


def split_phase_cluster_sync_us(
    m: Machine,
    skew_cluster_us: float,
    separation_work_us: float,
    *,
    barriers_per_layer: int = 8,
    sync_present: bool = True,
    tail_stall_per_layer_us: float = 0.0,
    layers: int = 40,
    base_step_us: float = 0.0,
) -> SplitPhaseClusterSyncCost:
    """Price split-phase SyncRelease->[T_sep]->SyncAcquire(Cluster): max(0, skew - T_sep)."""
    require_nonneg(
        skew_cluster_us,
        separation_work_us,
        barriers_per_layer,
        tail_stall_per_layer_us,
        layers - 1,
        base_step_us,
    )
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    d_sc, s_sc = 1.005 / m.gather_tbps, m.sync_us / 0.75
    naive_u = layers * barriers_per_layer * NAIVE_CLUSTER_SYNC_US * s_sc
    pair_u = max(0.0, skew_cluster_us - separation_work_us) * m_sc if sync_present else 0.0
    satisfied = separation_work_us >= skew_cluster_us and tail_stall_per_layer_us == 0.0
    layer_u = barriers_per_layer * pair_u + tail_stall_per_layer_us * s_sc if sync_present else 0.0
    tot_stall = layers * layer_u
    tot_u = base_step_us * d_sc + tot_stall
    return SplitPhaseClusterSyncCost(satisfied, pair_u, naive_u, layer_u, tot_stall, tot_u)
