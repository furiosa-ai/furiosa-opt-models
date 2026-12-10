"""General indirect gather/scatter, CP-hold, VRU replication, and blockwise MoE tile laws."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

from .link_laws import require_nonneg
from .spec import Machine


class AttendDmaCost(NamedTuple):
    total: float
    pro: float
    kv_eff: int
    pipe_w: int
    block_paged: bool


def paged_kv_gather(
    m: Machine,
    kv_bytes: int,
    kv_pages: int = 0,
    *,
    random_512b: bool = False,
    block_paged: bool = False,
) -> float:
    """Price paged KV gather: contiguous block-paged stream vs random 512-B indexed lookup."""
    require_nonneg(kv_bytes, kv_pages)
    if kv_bytes == 0:
        return 0.0
    if block_paged and not random_512b:
        return m.gather_start_us + kv_bytes / (m.gather_tbps * 1e6)
    tbps = m.random_512b_gather_tbps if random_512b else m.gather_tbps
    return m.gather_start_us + kv_bytes / (tbps * 1e6) + kv_pages * m.pert_index_us


def attend_dma_cost(
    m: Machine,
    kv_b: int,
    qb: int,
    ob: int,
    rows: int,
    tr: int,
    ctx: int,
    qd: int,
    *,
    causal: bool,
    rand: bool,
    is_idx: bool,
) -> AttendDmaCost:
    """Price attention KV/Q/O DMA with block-paged Key128 ping-pong and non-divisible Q floor."""
    w = max(1, math.ceil(rows / tr))
    pad_r = (w * tr) / max(1, rows) if rows >= tr else 1.0
    wave_sync = (w - 1) * (m.gather_issuer_hold_us + m.sync_us) if (kv_b > 0 and w > 1) else 0.0
    kv_eff = round(kv_b * (1.0 + 0.5 * (pad_r - 1.0))) if kv_b > 0 else 0
    kv_pages = math.ceil(kv_eff / m.sram_page_bytes) if kv_eff > 0 else 0
    blk_pg = not is_idx and not causal and not rand and qd < 16384 and kv_eff > 0 and ctx >= 256
    pipe_w = max(w, max(2, math.ceil(ctx / 128))) if blk_pg else w
    du_kv = (
        paged_kv_gather(m, kv_eff, kv_pages, random_512b=rand, block_paged=blk_pg) + wave_sync
        if kv_eff > 0
        else 0.0
    )
    qb_w, ob_w = math.ceil(qb * pad_r / w), math.ceil(ob * pad_r / w)
    if qb <= 0:
        du_q = 0.0
    elif rows % tr:
        du_q = (
            w * (m.gather_start_us + qb_w / (m.gather_tbps * 1e6)) * m.indirect_dma_overhead_factor
        )
    else:
        du_q = w * (m.gather_start_us + qb_w / (m.gather_tbps * 1e6))
    du_o = (
        w * (m.scatter_start_us + tr * m.scatter_entry_us + ob_w / (1e6 * m.burst_tbps))
        if ob > 0
        else 0.0
    )
    pro_kv = paged_kv_gather(
        m,
        math.ceil(kv_eff / pipe_w),
        math.ceil(kv_pages / pipe_w),
        random_512b=rand,
        block_paged=blk_pg,
    )
    return AttendDmaCost(
        du_kv + du_q + du_o, pro_kv + (du_q + du_o) / pipe_w, kv_eff, pipe_w, blk_pg
    )


INTRA_PE_BCAST_SPEEDUP = 15.0


class IndirectDmaFloor(NamedTuple):
    bulk_us: float
    indirect_us: float
    gather_us: float
    scatter_us: float
    overhead_us: float
    overhead_ratio: float


class VruReplicationChoice(NamedTuple):
    strategy: Literal["none", "replicate_activation", "replicate_weight", "cross_pe_broadcast"]
    cross_pe: bool
    replicate_activation_us: float
    replicate_weight_us: float
    cross_pe_broadcast_us: float
    min_overhead_us: float


class GatherCpHoldCost(NamedTuple):
    wall_us: float
    hidden_pre_us: float
    exposed_post_us: float
    asymmetry_penalty_us: float
    pre_overlapped: bool


def indirect_dma_floor_overhead(
    m: Machine,
    gather_bytes: int,
    scatter_bytes: int = 0,
    *,
    gather_repl: int = 1,
    random_512b_paged: bool = False,
) -> IndirectDmaFloor:
    """Price indirect indexed gather/scatter DMA floor over contiguous bulk HBM bandwidth."""
    require_nonneg(gather_bytes, scatter_bytes, gather_repl - 1)
    if gather_bytes == 0 and scatter_bytes == 0:
        return IndirectDmaFloor(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    g_bulk = (m.gather_start_us + gather_bytes / (m.gather_tbps * 1e6)) if gather_bytes > 0 else 0.0
    s_bulk = (
        (m.scatter_start_us + scatter_bytes / (m.gather_tbps * 1e6)) if scatter_bytes > 0 else 0.0
    )
    repl_scale = 1.0 + m.indirect_gather_repl_slope * (gather_repl - 1)
    if gather_bytes == 0:
        g_ind = 0.0
    elif random_512b_paged:
        g_ind = m.gather_start_us + (gather_bytes * repl_scale) / (
            m.random_512b_paged_gather_tbps * 1e6
        )
    else:
        g_ind = g_bulk * m.indirect_dma_overhead_factor * repl_scale
    s_ind = s_bulk * m.indirect_dma_overhead_factor if scatter_bytes > 0 else 0.0
    bulk_us = g_bulk + s_bulk
    indirect_us = g_ind + s_ind
    ratio = indirect_us / bulk_us if bulk_us > 0.0 else 1.0
    return IndirectDmaFloor(bulk_us, indirect_us, g_ind, s_ind, indirect_us - bulk_us, ratio)


def vru_innermost_replication_conservation(
    m: Machine,
    activation_bytes: int,
    weight_bytes: int,
    *,
    reduce_slices: int,
    outer_slices: int = 2,
    pre_quant_us: float = 0.0,
) -> VruReplicationChoice:
    """Price mandatory slice-replication conservation when VRU holds reduction axes innermost."""
    require_nonneg(
        activation_bytes, weight_bytes, reduce_slices - 1, outer_slices - 1, pre_quant_us
    )
    if outer_slices == 1 or (activation_bytes == 0 and weight_bytes == 0 and pre_quant_us == 0.0):
        return VruReplicationChoice("none", False, 0.0, 0.0, 0.0, 0.0)
    pe_slices = m.slices_per_chip // m.engines
    cross_pe = reduce_slices >= pe_slices
    ind_1x = indirect_dma_floor_overhead(m, activation_bytes, 0, gather_repl=1).gather_us
    ind_nx = indirect_dma_floor_overhead(m, activation_bytes, 0, gather_repl=outer_slices).gather_us
    act_us = (ind_nx - ind_1x) + (outer_slices - 1) * pre_quant_us
    wt_us = (
        ((outer_slices - 1) * weight_bytes) / (m.grouped_stream_tbps * 1e6)
        if weight_bytes > 0
        else 0.0
    )
    mb = activation_bytes / 1_000_000.0
    if cross_pe:
        pe_hops = reduce_slices / pe_slices
        bcast_us = mb * m.cross_pe_bcast_us_per_mb * (outer_slices - 1) * pe_hops
    else:
        bcast_us = mb * (m.cross_pe_bcast_us_per_mb / INTRA_PE_BCAST_SPEEDUP) * (outer_slices - 1)
    candidates: dict[
        Literal["replicate_activation", "replicate_weight", "cross_pe_broadcast"], float
    ] = {
        "replicate_activation": act_us,
        "replicate_weight": wt_us,
        "cross_pe_broadcast": bcast_us,
    }
    best_name = min(candidates, key=candidates.__getitem__)
    return VruReplicationChoice(best_name, cross_pe, act_us, wt_us, bcast_us, candidates[best_name])


def gather_cp_hold_asymmetry(
    m: Machine,
    gather_us: float,
    pre_cmd_us: float,
    post_cmd_us: float = 0.0,
    *,
    has_control_barrier: bool = False,
) -> GatherCpHoldCost:
    """Price asymmetric gather CP-hold overlap: pre-gather overlaps, post-gather serializes."""
    require_nonneg(gather_us, pre_cmd_us, post_cmd_us)
    if gather_us == 0.0:
        return GatherCpHoldCost(pre_cmd_us + post_cmd_us, 0.0, post_cmd_us, 0.0, False)
    if has_control_barrier:
        wall_us = pre_cmd_us + gather_us + post_cmd_us + m.dm_prefix_ctrl_us
        return GatherCpHoldCost(wall_us, 0.0, post_cmd_us, min(post_cmd_us, gather_us), False)
    hidden = min(pre_cmd_us, gather_us)
    wall_us = max(pre_cmd_us, gather_us) + post_cmd_us
    return GatherCpHoldCost(wall_us, hidden, post_cmd_us, min(post_cmd_us, gather_us), hidden > 0.0)


@dataclass(frozen=True, slots=True)
class BlockTile:
    """Blockwise MoE tile-height tradeoff under uniform vs skewed expert routing."""

    block_height: int
    active_experts: int
    split_blocks: int = 0
    block_weight_bytes: int = 1_572_864
    base_us: float = 0.0
    layers: int = 1

    def __post_init__(self) -> None:
        require_nonneg(
            self.block_height - 1,
            self.active_experts,
            self.split_blocks,
            self.block_weight_bytes,
            self.base_us,
            self.layers - 1,
        )

    @property
    def total_blocks(self) -> int:
        return self.active_experts + self.split_blocks

    def weight_us(self, m: Machine) -> float:
        """Price HBM weight gathers across active plus hot-expert split blocks."""
        blocks = self.total_blocks
        if blocks == 0 or self.block_weight_bytes == 0:
            return 0.0
        total_bytes = blocks * self.block_weight_bytes
        return self.layers * (m.gather_start_us + total_bytes / (m.grouped_stream_tbps * 1e6))

    def tile_dma_us(self, m: Machine) -> float:
        """Price per-block metadata, code, and activation DMA scaling with tile height."""
        blocks = self.total_blocks
        if blocks == 0:
            return 0.0
        per_block = m.dm_prefix_ctrl_us + (self.block_height / 32.0) * m.store_launch_us
        return self.layers * blocks * per_block

    def cost(self, m: Machine) -> float:
        """Return total blockwise MoE cost (base + weight re-gathers + per-block tile DMA)."""
        return self.base_us + self.weight_us(m) + self.tile_dma_us(m)
