"""Hardware physics laws for DMN boundaries, TDMA slice replication, MoE, attention, and SRAM."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from . import engine_laws as el, laws
from .engine_laws import (
    InterReduce as InterReduce,
    PrefixStore as PrefixStore,
    QueueBreak as QueueBreak,
    SubQueue as SubQueue,
    WideDecode as WideDecode,
)
from .link_laws import SpTransfer as SpTransfer, require_nonneg
from .moe_laws import (
    TDMA_SCATTER_ALIGN_BYTES as TDMA_SCATTER_ALIGN_BYTES,
    MoeDynamicCost as MoeDynamicCost,
    SmallMoe as SmallMoe,
    grouped_weight_us as grouped_weight_us,
    is_compact_blockwise as is_compact_blockwise,
    moe_dynamic_routing_us as moe_dynamic_routing_us,
    moe_stage_costs as moe_stage_costs,
)
from .spec import Machine

DMN_SLICES = 128


class SramSlotCheck(NamedTuple):
    working_pages: int
    back_edge_pages: int
    total_pages: int
    limit_pages: int
    fits: bool


def tdma_slice_repl_read_us(m: Machine, nbytes: int, repl_factor: int) -> float:
    """Price TDMA m![N] slice replication as N independent HBM reads rather than 1x multicast."""
    require_nonneg(nbytes, repl_factor - 1)
    if nbytes == 0:
        return 0.0
    if repl_factor <= 1:
        return laws.gather(m, nbytes)
    return m.gather_start_us + (nbytes * repl_factor) / (m.burst_tbps * 1e6)


def dmn_broadcast_us(m: Machine, payload_bytes: int, span_slices: int, *, tiles: int = 1) -> float:
    """Distinguish intra-DMN (<=128 slices) Broadcast1(32, 4) from cross-DMN ring stalls."""
    require_nonneg(payload_bytes, span_slices - 1, tiles - 1)
    if span_slices <= 1 or payload_bytes == 0:
        return 0.0
    flits = max(1, math.ceil(payload_bytes / m.flit_bytes))
    if span_slices <= DMN_SLICES:
        s1 = min(32, span_slices)
        tile_us = laws.broadcast(m, tiles, s1, max(1, math.ceil(span_slices / s1)), mode="tiles")
        flit_us = m.broadcast1_start_us + flits * m.broadcast_tick_us * max(1.0, span_slices / 8.0)
        return max(tile_us, flit_us)
    hops = 2 if span_slices > 256 else 1
    return (
        laws.custom_broadcast(m, payload_bytes, ring_size=min(256, span_slices)) + m.sync_us * hops
    )


def reduction_axis_placement_us(
    m: Machine,
    payload_bytes: int,
    reduce_slices: int,
    *,
    outer_stride: int = 1,
    waves: int = 1,
    cross_cluster: bool = False,
) -> float:
    """Price innermost 0-TDMA VRU reduction vs outer-axis Broadcast1 + intra-PE DM transpose."""
    require_nonneg(payload_bytes, reduce_slices - 1, outer_stride - 1, waves - 1)
    if reduce_slices <= 1 and not cross_cluster:
        return 0.0
    ps_flits = max(
        1, math.ceil(payload_bytes / max(1, max(1, waves) * m.slices_per_chip * m.flit_bytes))
    )
    sync, pe_stride = (m.sync_us * waves if cross_cluster else 0.0), min(8, outer_stride)
    if outer_stride <= 1:
        vru = laws.broadcast(m, ps_flits, 1, min(8, reduce_slices)) * waves
        dm_xp = (
            el.dm_strided_transpose_us(m, payload_bytes, chunk_bytes=256, cross_cluster=False)
            + waves * (m.tu_start_us + m.sync_us)
            if (reduce_slices > 8 and payload_bytes > 0)
            else 0.0
        )
        dmn = (
            dmn_broadcast_us(
                m,
                max(m.flit_bytes, payload_bytes // max(1, reduce_slices)),
                reduce_slices,
                tiles=waves,
            )
            if reduce_slices > 8
            else 0.0
        )
        return vru + dm_xp + dmn + sync
    bcast = laws.broadcast(m, ps_flits, min(32, reduce_slices), pe_stride, mode="tiles") * waves
    chunk_b = max(32, 256 // pe_stride)
    dm_xp = (
        el.dm_strided_transpose_us(m, payload_bytes, chunk_bytes=chunk_b, cross_cluster=False)
        + waves * (m.tu_start_us + m.sync_us) * 2.0
    )
    dmn = (
        dmn_broadcast_us(
            m, max(m.flit_bytes, payload_bytes), reduce_slices * pe_stride, tiles=waves
        )
        if reduce_slices * pe_stride > DMN_SLICES
        else 0.0
    )
    return bcast + dm_xp + dmn + sync


def attend_softmax_bcast_us(
    m: Machine,
    rows: int,
    q_dim: int,
    ctx: int,
    kv_dim: int,
    waves: int,
    *,
    causal: bool = False,
) -> float:
    """Price FlashAttention VE mask/softmax/online-merge plus intra-DMN Broadcast1(32, 4)."""
    require_nonneg(rows, q_dim, ctx, kv_dim, waves - 1)
    if rows == 0 or q_dim == 0 or ctx == 0:
        return 0.0
    has_kv, absorbed = (0 < kv_dim <= q_dim * 2), q_dim >= 16384
    if absorbed:
        hd = 512
    elif has_kv and kv_dim % 512 == 0 and q_dim % 256 == 0 and q_dim > kv_dim:
        hd = 256
    else:
        hd = 128 if (q_dim >= 128 and q_dim % 128 == 0) else max(64, q_dim)
    qh = max(1, q_dim // hd)
    gqa = max(1, qh // (max(1, kv_dim // (2 * hd)) if has_kv else qh))
    long_seq = not absorbed and rows >= 256 and ctx >= 512
    split_k = (
        max(1, m.slices_per_chip // max(1, rows * qh))
        if (not absorbed and rows <= 16 and ctx > 64)
        else 1
    )
    kv_tile = 512 if absorbed else (2048 if long_seq else 64 * split_k)
    kt = max(1, math.ceil(ctx / kv_tile))
    merge = math.ceil(math.log2(split_k)) if split_k > 1 else 0
    kt_eff = (max(1.0, (kt + 1) / 2.0) if causal else float(kt)) + merge
    tile_steps = waves * kt_eff
    eff_scores = rows * qh * ctx * (0.125 if absorbed else (0.5 if causal else 1.0))
    sc_psl = max(1, math.ceil(eff_scores / m.slices_per_chip))
    ve_u = laws.ve(m, sc_psl * 4, tu_cmds=round(tile_steps))
    sfu_u = laws.ve(m, sc_psl * (1 if long_seq else 2), sfu=True, tu_cmds=round(tile_steps))
    bcast_tiles = max(1, math.ceil(min(hd, 256) / 64))
    bc_u = tile_steps * (
        laws.broadcast(m, 1, 32, 4, mode="tiles")
        + (laws.broadcast(m, bcast_tiles, 32, 4, mode="tiles") if gqa > 1 else 0.0)
    )
    return ve_u + sfu_u + bc_u


def weight_repl_fetch_us(
    m: Machine,
    wdb0: int,
    wb: int,
    wrepl: int,
    pk: int,
    pn: int,
    asl: int,
    *,
    grouped: bool = False,
    groups: int = 1,
    kc: int = 0,
    nc: int = 0,
    web: float = 1.0,
) -> tuple[int, float, float]:
    """Price HBM weight replication via cheaper of TDMA m![N] or 1x gather + on-chip broadcast."""
    _ = (wb, pk, pn)
    if wdb0 <= 0:
        return 0, 0.0, 0.0
    if grouped:
        return wdb0, grouped_weight_us(m, wdb0, groups=groups, kc=kc, nc=nc, web=web), 0.0
    if wrepl <= 1:
        return wdb0, laws.gather(m, wdb0), 0.0
    tdma_u, bc_dma = tdma_slice_repl_read_us(m, wdb0, wrepl), laws.gather(m, wdb0)
    bc_b, ring = max(m.flit_bytes, math.ceil(wdb0 / max(1, asl))), min(64, max(2, wrepl * 4))
    bc_sw = laws.custom_broadcast(m, bc_b, ring_size=ring)
    return (wdb0, bc_dma, bc_sw) if bc_dma + bc_sw < tdma_u else (wdb0 * wrepl, tdma_u, 0.0)


def narrow_proj_dmn_us(
    m: Machine, ab: int, ob: int, kc: int, nc: int, nrepl: int, waves: int, *, grouped: bool = False
) -> float:
    """Price cross-DMN broadcast and intra-PE DM->DM landing on narrow-input wide projections."""
    if grouped or nc <= kc or kc > 512 or nc < 4096:
        return 0.0
    dmn_u = dmn_broadcast_us(m, ab, max(1, nrepl), tiles=max(1, waves)) if nrepl > 1 else 0.0
    xp_u = el.dm_strided_transpose_us(m, ob, chunk_bytes=256, cross_cluster=False) * 0.8
    return dmn_u + xp_u + (m.tu_start_us + m.sync_us) * (5.0 + 0.45 * waves)


def dm_tensor_pages(m: Machine, per_slice_bytes: int) -> int:
    """Every distinct resident DmTensor reserves at least one full 32 KiB SRAM page."""
    require_nonneg(per_slice_bytes)
    return 0 if per_slice_bytes == 0 else max(1, math.ceil(per_slice_bytes / m.sram_page_bytes))


def sram_page_slots(
    m: Machine,
    rotating_per_slice_bytes: Sequence[int],
    *,
    buffering: int = 1,
    static_per_slice_bytes: Sequence[int] = (),
    back_edge_pages: int = 0,
) -> SramSlotCheck:
    """Enforce per-DmTensor 1-page minimum reservation and loop back-edge SRAM page cap."""
    require_nonneg(buffering - 1, back_edge_pages)
    rot_pages = sum(dm_tensor_pages(m, b) for b in rotating_per_slice_bytes) * buffering
    stat_pages = sum(dm_tensor_pages(m, b) for b in static_per_slice_bytes)
    work = max(1, rot_pages + stat_pages) if (rot_pages + stat_pages) > 0 else 0
    total = work + back_edge_pages
    return SramSlotCheck(work, back_edge_pages, total, m.sram_pages, total <= m.sram_pages)


def paired_wy_us(
    m: Machine, seq_len: int, heads: int = 16, *, head_dim: int = 128, chunk_size: int = 32
) -> float:
    """Price a block-inverse 2x-chunk wrapper layered atop chunk_size setup and output."""
    base = laws.wy_chunk_recurrence(m, seq_len, heads, head_dim=head_dim, chunk_size=chunk_size)
    if seq_len == 0:
        return 0.0
    pairs = max(1, math.ceil(seq_len / (2 * chunk_size)))
    coup = el.dm_strided_transpose_us(m, heads * seq_len * head_dim * 2, chunk_bytes=16)
    return base + coup + pairs * (7.0 * m.tu_start_us + 3.0 * m.sync_us)


def fp8_mlp_us(
    m: Machine,
    rows: int,
    hidden: int,
    inter: int,
    *,
    gu_bytes: int,
    dn_bytes: int,
    gu_panels: int,
    dn_panels: int,
    gu_eff: float = 0.74,
    dn_eff: float = 0.62,
    fanout: int = 8,
) -> float:
    """Price a block-scaled padded FP8 MLP body with 8-way HBM3 activation staging."""
    require_nonneg(
        rows, hidden, inter, gu_bytes, dn_bytes, gu_panels - 1, dn_panels - 1, fanout - 1
    )
    if rows == 0:
        return 0.0
    gp, dp = max(1, gu_panels - 1), max(1, dn_panels - 1)
    sl, groups = m.slices_per_chip, gu_panels + dn_panels
    gu_dma = grouped_weight_us(m, gu_bytes, groups=groups, kc=hidden, nc=inter, web=1.0)
    dn_dma = grouped_weight_us(m, dn_bytes, groups=groups, kc=inter, nc=hidden, web=1.0)
    gu_mac = laws.mac(m, rows * hidden * 2 * inter, fp8=True, tu_cmds=gu_panels) / gu_eff
    dn_mac = laws.mac(m, rows * inter * hidden, fp8=True, tu_cmds=dn_panels) / dn_eff
    gu_add = laws.ve(m, math.ceil((gp * rows * 2 * inter) / sl), tu_cmds=gp)
    dn_add = laws.ve(m, math.ceil((dp * rows * hidden) / sl), tu_cmds=dp)
    nb, ps = rows * inter, max(m.flit_bytes, math.ceil(rows * inter / sl))
    stage = (
        laws.store(m, nb, 256, active_slices=sl)
        + laws.gather(m, nb * fanout, trusted=True)
        + laws.ve(m, math.ceil(nb / sl), tu_cmds=2) * 2.0
        + laws.custom_broadcast(m, ps, ring_size=64)
        + 2.0 * m.sync_us
    )
    return max(gu_dma, gu_mac) + gu_add + stage + max(dn_dma, dn_mac) + dn_add
