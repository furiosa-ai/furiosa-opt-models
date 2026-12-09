"""Hardware physics laws for DMN boundaries, TDMA slice replication, MoE, attention, and SRAM."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from . import engine_laws as el, laws
from .link_laws import require_nonneg
from .spec import Machine

DMN_SLICES = 128
TDMA_SCATTER_ALIGN_BYTES = 256


class MoeDynamicCost(NamedTuple):
    compaction_us: float
    fold_us: float
    scatter_align_penalty_us: float

    @property
    def total_us(self) -> float:
        return self.compaction_us + self.fold_us + self.scatter_align_penalty_us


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
        s0 = max(1, math.ceil(span_slices / s1))
        tile_us = laws.broadcast(m, tiles, s1, s0, mode="tiles")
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
    ps_flits = max(1, math.ceil(payload_bytes / max(1, m.slices_per_chip * m.flit_bytes)))
    sync = m.sync_us * waves if cross_cluster else 0.0
    pe_stride = min(8, outer_stride)
    if outer_stride <= 1:
        vru = laws.broadcast(m, ps_flits, 1, min(8, reduce_slices)) * waves
        dm_xp = (
            el.dm_strided_transpose_us(m, payload_bytes, chunk_bytes=256, cross_cluster=False)
            + waves * (m.tu_start_us + m.sync_us)
            if (reduce_slices >= 8 and payload_bytes > 0)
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


def moe_dynamic_routing_us(
    m: Machine,
    total_rows: int,
    groups: int,
    out_dim: int,
    *,
    per_slice_scatter_bytes: int = 1280,
    routing_skew: float = 1.0,
) -> MoeDynamicCost:
    """Price dynamic expert compaction, weighted Fold, and 256-B per-slice scatter alignment."""
    require_nonneg(total_rows, groups, out_dim, per_slice_scatter_bytes)
    if groups < 16 or total_rows <= 0 or out_dim <= 0:
        return MoeDynamicCost(0.0, 0.0, 0.0)
    sk = max(1.0, float(routing_skew))
    chunks = max(1, math.ceil(total_rows / 256))
    g_scale = groups / 128.0
    pass1 = chunks * (groups * m.tu_start_us * 0.75 + 16.0 * m.sync_us * g_scale) * sk
    pass3 = (
        chunks * (groups * m.dm_prefix_ctrl_us * 0.08 + 12.0 * m.broadcast1_start_us * g_scale) * sk
    )
    compaction = pass1 + pass3
    fold_bytes = total_rows * out_dim * 2
    fold = (
        m.scatter_start_us
        + total_rows * m.scatter_entry_us * 4.0
        + fold_bytes / (m.burst_tbps * 1e6) * 4.0
        + chunks * 18.0 * m.tu_start_us
    ) * sk
    unaligned = per_slice_scatter_bytes > 0 and (
        per_slice_scatter_bytes % TDMA_SCATTER_ALIGN_BYTES != 0
    )
    penalty = fold_bytes / (m.dm_strided_256b_tbps * 1e6) * 6.0 * sk if unaligned else 0.0
    return MoeDynamicCost(compaction, fold, penalty)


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
    has_kv_dim = 0 < kv_dim <= q_dim * 2
    absorbed = q_dim >= 16384
    if absorbed:
        hd = 512
    elif has_kv_dim and kv_dim % 512 == 0 and q_dim % 256 == 0 and q_dim > kv_dim:
        hd = 256
    elif q_dim >= 128 and q_dim % 128 == 0:
        hd = 128
    else:
        hd = max(64, q_dim)
    qh = max(1, q_dim // hd)
    kvh = max(1, kv_dim // (2 * hd)) if has_kv_dim else qh
    gqa = max(1, qh // kvh)
    kv_tile = 512 if absorbed else 64
    kt = max(1, math.ceil(ctx / kv_tile))
    kt_eff = max(1.0, (kt + 1) / 2.0) if causal else float(kt)
    tile_steps = waves * kt_eff
    eff_scores = rows * qh * ctx * (0.125 if absorbed else (0.5 if causal else 1.0))
    sc_psl = max(1, math.ceil(eff_scores / m.slices_per_chip))
    ve_u = laws.ve(m, sc_psl * 4, tu_cmds=round(tile_steps))
    sfu_u = laws.ve(m, sc_psl * 2, sfu=True, tu_cmds=round(tile_steps))
    bcast_tiles = max(1, math.ceil(min(hd, 256) / 64))
    bc_u = tile_steps * (
        laws.broadcast(m, 1, 32, 4, mode="tiles")
        + (laws.broadcast(m, bcast_tiles, 32, 4, mode="tiles") if gqa > 1 else 0.0)
    )
    return ve_u + sfu_u + bc_u


def weight_repl_fetch_us(
    m: Machine, wdb0: int, wb: int, wrepl: int, pk: int, pn: int, asl: int, *, grouped: bool = False
) -> tuple[int, float, float]:
    """Price TDMA m![N] HBM weight slice replication as N independent HBM reads."""
    _ = (wb, pk, pn, asl)
    if wdb0 <= 0:
        return 0, 0.0, 0.0
    if wrepl <= 1 or grouped:
        return wdb0, laws.gather(m, wdb0), 0.0
    return wdb0 * wrepl, tdma_slice_repl_read_us(m, wdb0, wrepl), 0.0


def moe_stage_costs(
    m: Machine,
    groups: int,
    mc: int,
    kc: int,
    nc: int,
    ab: int,
    ob: int,
    aeb: float,
    oeb: float,
    pn: int,
    routing_skew: float,
) -> tuple[float, float]:
    """Return (pre_compaction_us, post_fold_us) for dynamically routed grouped projections."""
    if groups < 16:
        return 0.0, 0.0
    in_r = max(mc, round(ab / max(1.0, kc * aeb))) if ab > 0 else mc
    out_r = max(mc, round(ob / max(1.0, nc * oeb))) if ob > 0 else mc
    exp_rows = groups * mc
    pre = 0.0
    if mc * 2 < in_r < exp_rows:
        pre = moe_dynamic_routing_us(m, in_r, groups, nc, routing_skew=routing_skew).compaction_us
    post = 0.0
    if kc < nc and out_r < exp_rows:
        ps_sc = math.ceil(nc * oeb / max(1, pn))
        md = moe_dynamic_routing_us(
            m, out_r, groups, nc, per_slice_scatter_bytes=ps_sc, routing_skew=routing_skew
        )
        post = md.fold_us + md.scatter_align_penalty_us
    return pre, post


def narrow_proj_dmn_us(
    m: Machine, ab: int, ob: int, kc: int, nc: int, nrepl: int, waves: int, *, grouped: bool = False
) -> float:
    """Price cross-DMN broadcast and intra-PE DM->DM landing on narrow-aspect projections."""
    if grouped or min(kc, nc) > 512 or max(kc, nc) < 4096:
        return 0.0
    wide_b = max(ab, ob)
    dmn_u = (
        dmn_broadcast_us(m, ab, max(1, nrepl), tiles=max(1, waves))
        if (nrepl > 1 and nc > kc)
        else 0.0
    )
    xp_u = el.dm_strided_transpose_us(m, wide_b, chunk_bytes=256, cross_cluster=False) * 0.8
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
