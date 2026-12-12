"""Hardware physics laws for grouped MoE dynamic routing and weight streaming."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from . import laws
from .engine_laws import InterReduce, PrefixStore, QueueBreak, SubQueue
from .gather_laws import BlockTile as BlockTile
from .link_laws import require_nonneg
from .spec import Machine

TDMA_SCATTER_ALIGN_BYTES = 256
COMPACT_EXPERT_MAX_GROUPS = 256
COMPACT_EXPERT_MAX_INNER = 512
COMPACT_EXPERT_MAX_OUTER = 2048
COMPACT_EXPERT_MAX_BYTES = 1_048_576
TU_LAUNCH_SCALE = 0.72
DM_REF_START_US = 0.50


class MoeDynamicCost(NamedTuple):
    compaction_us: float
    fold_us: float
    scatter_align_penalty_us: float

    @property
    def total_us(self) -> float:
        return self.compaction_us + self.fold_us + self.scatter_align_penalty_us


def is_compact_blockwise(groups: int, kc: int, nc: int, web: float = 1.0) -> bool:
    """True when grouped experts form <=1 MiB 256-B-aligned contiguous blockwise tiles."""
    return (
        0 < groups <= COMPACT_EXPERT_MAX_GROUPS
        and 0 < min(kc, nc) <= COMPACT_EXPERT_MAX_INNER
        and 0 < max(kc, nc) <= COMPACT_EXPERT_MAX_OUTER
        and kc % TDMA_SCATTER_ALIGN_BYTES == 0
        and nc % TDMA_SCATTER_ALIGN_BYTES == 0
        and kc * nc * web <= COMPACT_EXPERT_MAX_BYTES
    )


def grouped_weight_us(
    m: Machine, wdb0: int, *, groups: int, kc: int, nc: int, web: float = 1.0
) -> float:
    """Price grouped expert weight reads using contiguous or coalesced HBM3 streaming."""
    require_nonneg(wdb0, groups, kc, nc)
    if wdb0 <= 0:
        return 0.0
    if groups >= 16 and is_compact_blockwise(groups, kc, nc, web):
        return m.store_launch_us + wdb0 / (m.stream_tbps * 1e6)
    if groups >= 16 and wdb0 >= COMPACT_EXPERT_MAX_BYTES * 16:
        return m.gather_start_us + wdb0 / (m.grouped_stream_tbps * 1e6)
    return laws.gather(m, wdb0)


def moe_dynamic_routing_us(
    m: Machine,
    total_rows: int,
    groups: int,
    out_dim: int,
    *,
    per_slice_scatter_bytes: int = 1280,
    routing_skew: float = 1.0,
    tile_k_bytes: int = 2560,
    expert_inner_dim: int = 640,
) -> MoeDynamicCost:
    """Price dynamic expert compaction, weighted Fold, and 256-B per-slice scatter alignment."""
    require_nonneg(
        total_rows, groups, out_dim, per_slice_scatter_bytes, tile_k_bytes, expert_inner_dim
    )
    if groups < 16 or total_rows <= 0 or out_dim <= 0:
        return MoeDynamicCost(0.0, 0.0, 0.0)
    sk = max(1.0, float(routing_skew))
    chunks = max(1, math.ceil(total_rows / 256))
    fold_bytes = total_rows * out_dim * 2
    unaligned = per_slice_scatter_bytes > 0 and (
        per_slice_scatter_bytes % TDMA_SCATTER_ALIGN_BYTES != 0
    )
    compact = (
        not unaligned
        and groups <= COMPACT_EXPERT_MAX_GROUPS
        and 0 < expert_inner_dim <= COMPACT_EXPERT_MAX_INNER
        and 0 < tile_k_bytes <= COMPACT_EXPERT_MAX_OUTER
        and tile_k_bytes % TDMA_SCATTER_ALIGN_BYTES == 0
        and out_dim <= COMPACT_EXPERT_MAX_OUTER
        and out_dim % TDMA_SCATTER_ALIGN_BYTES == 0
    )
    if compact:
        extra_tiles = max(0.0, total_rows / 64.0 - 1.0)
        scan = total_rows * (m.dm_prefix_ctrl_us * 0.10 + m.scatter_entry_us * 0.4)
        merge = extra_tiles * (m.sync_us * 4.0 + m.tu_start_us * 10.0)
        arena = (chunks - 1) * (groups * m.tu_start_us * 0.25 + 12.8 * m.sync_us)
        compaction = (scan + merge + arena) * sk
        fold = (
            m.scatter_start_us
            + total_rows * m.scatter_entry_us * 2.0
            + fold_bytes / (m.stream_tbps * 1e6) * 2.0
            + extra_tiles * 10.0 * m.tu_start_us
        ) * sk
        return MoeDynamicCost(compaction, fold, 0.0)
    g_scale = groups / 128.0
    max_w = max(2, math.ceil(chunks * sk / 2.0))
    pass1 = chunks * (groups * m.tu_start_us * 0.65 + 12.0 * m.sync_us * g_scale)
    pass3 = chunks * (groups * m.dm_prefix_ctrl_us * 0.08 + 8.0 * m.broadcast1_start_us * g_scale)
    skew_waves = (max_w - 2) * (32.0 * m.tu_start_us + 14.0 * m.sync_us)
    compaction = pass1 + pass3 + skew_waves
    fold = (
        m.scatter_start_us
        + total_rows * m.scatter_entry_us * 4.0
        + fold_bytes / (m.burst_tbps * 1e6) * 4.0
        + chunks * 18.0 * m.tu_start_us
    ) * sk
    penalty = fold_bytes / (m.dm_strided_256b_tbps * 1e6) * 11.5 * sk if unaligned else 0.0
    return MoeDynamicCost(compaction, fold, penalty)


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
    *,
    web: float = 1.0,
    explicit_routing: bool = False,
) -> tuple[float, float]:
    """Return (pre_compaction_us, post_fold_us) for dynamically routed grouped projections."""
    if groups < 16 or explicit_routing or min(kc, nc) <= 1:
        return 0.0, 0.0
    in_r = max(mc, round(ab / max(1.0, kc * aeb))) if ab > 0 else mc
    out_r = max(mc, round(ob / max(1.0, nc * oeb))) if ob > 0 else mc
    exp_rows = groups * mc
    unexp_lim = groups * (mc - 1) if mc >= 2 else exp_rows - 1
    compact_ok = is_compact_blockwise(groups, kc, nc, web)
    tile_k = round(kc * aeb) if compact_ok else max(2560, round(kc * aeb))
    inner = min(kc, nc) if compact_ok else max(640, min(kc, nc))
    pre = 0.0
    if mc * 2 < in_r <= unexp_lim and not (kc < nc and out_r < in_r):
        pre = moe_dynamic_routing_us(
            m,
            in_r,
            groups,
            nc,
            routing_skew=routing_skew,
            tile_k_bytes=tile_k,
            expert_inner_dim=inner,
        ).compaction_us
    post = 0.0
    if kc < nc and out_r <= unexp_lim:
        ps_sc = math.ceil(nc * oeb / max(1, pn))
        md = moe_dynamic_routing_us(
            m,
            out_r,
            groups,
            nc,
            per_slice_scatter_bytes=ps_sc,
            routing_skew=routing_skew,
            tile_k_bytes=tile_k,
            expert_inner_dim=inner,
        )
        post = md.fold_us + md.scatter_align_penalty_us
    return pre, post


@dataclass(frozen=True, slots=True)
class SmallMoe:
    """Small-batch MoE pricing separating Main launch saturation from full DMA busy floor."""

    main_us: float
    gather_us: float
    sync_us: float
    total_us: float
    main_bound: bool
    dma_us: float = 0.0

    @staticmethod
    def launch_us(m: Machine, launches: int) -> float:
        """Price back-to-back Main TuExec launch floor (~0.43 us/launch)."""
        require_nonneg(launches)
        return launches * m.tu_start_us * TU_LAUNCH_SCALE

    @classmethod
    def price(
        cls,
        m: Machine,
        *,
        p1_launches: int,
        shared_launches: int,
        routed_launches: int,
        gather_bytes: int,
        active_slices: int = 512,
        routed_bytes: int = 12_582_912,
        shared_bytes: int = 3_145_728,
        shared_slices: int = 32,
        shared_reduces: int = 3,
        epilogue_launches: int = 7,
        dm_syncs: int = 3,
        isr: InterReduce | None = None,
        qbreak: QueueBreak | None = None,
        aux_hbm_bytes: int = 0,
        dm_copy_us: float = 0.0,
        sub: SubQueue | None = None,
        store: PrefixStore | None = None,
    ) -> SmallMoe:
        """Return Main-launch-floor vs full DMA-busy pricing for small-batch sparse MoE."""
        require_nonneg(
            p1_launches,
            shared_launches,
            routed_launches,
            gather_bytes,
            active_slices - 1,
            routed_bytes,
            shared_bytes,
            shared_slices - 1,
            shared_reduces,
            epilogue_launches,
            dm_syncs,
            aux_hbm_bytes,
            dm_copy_us,
        )
        pipe = 4.0 * m.main_values_ns * 1000.0
        p1 = cls.launch_us(m, p1_launches) + (isr.cost(m) if isr is not None else 0.0)
        sh_isr = InterReduce(shared_reduces, 16).cost(m) + (
            InterReduce(1, 2).cost(m) if shared_reduces > 0 else 0.0
        )
        shared = cls.launch_us(m, shared_launches) + shared_bytes / (shared_slices * pipe) + sh_isr
        routed = cls.launch_us(m, routed_launches) + routed_bytes / (active_slices * pipe)
        main_us = p1 + shared + routed + cls.launch_us(m, epilogue_launches)
        if sub is not None:
            main_us = max(0.0, main_us - sub.saved_us(m)) + sub.stall_us(m)
        if gather_bytes >= COMPACT_EXPERT_MAX_BYTES * 16:
            gather_us = m.gather_start_us + gather_bytes / (m.grouped_stream_tbps * 1e6)
        else:
            gather_us = laws.gather(m, gather_bytes)
        aux_us = laws.gather(m, aux_hbm_bytes) if aux_hbm_bytes > 0 else 0.0
        dm_us = dm_copy_us * (m.broadcast_load_start_us / DM_REF_START_US)
        store_us = store.cost(m) if store is not None else 0.0
        dma_us = gather_us + aux_us + dm_us + store_us
        sync_us = dm_syncs * m.sync_us + (qbreak.cost(m) if qbreak is not None else 0.0)
        dma_path = max(p1 + gather_us, dma_us)
        return cls(
            main_us,
            gather_us,
            sync_us,
            max(dma_path, main_us) + sync_us,
            main_us > dma_path,
            dma_us,
        )
