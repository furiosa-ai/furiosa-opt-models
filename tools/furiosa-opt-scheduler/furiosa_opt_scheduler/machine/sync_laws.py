"""Sync-merge loop DramReuse penalty and small inline prefix-gather critical-path laws."""

from __future__ import annotations

from typing import NamedTuple

from .link_laws import require_nonneg
from .spec import Machine

INLINE_PREFIX_MAX_ENTRIES = 32


class MergePendingSyncCost(NamedTuple):
    dram_reuse_us: float
    page_update_us: float
    reuse_wait_us: float
    penalty_us: float
    total_us: float
    safe: bool


class InlinePrefixGatherCost(NamedTuple):
    gather_path_us: float
    critical_path_us: float
    wall_us: float
    exposed_saving_us: float
    off_critical_path: bool
    inline_eligible: bool


def merge_pending_sync_penalty_us(
    m: Machine,
    *,
    loop_limit: int = 1,
    has_scatter: bool = False,
    merge_attempted: bool = False,
    extra_dram_reuse: int | None = None,
    extra_page_updates: int | None = None,
    extra_reuse_dma_waits: int | None = None,
    base_us: float = 0.0,
) -> MergePendingSyncCost:
    """Price in-loop DramReuse ClusterSync and page-reuse stalls from unsafe pending-sync merge."""
    require_nonneg(loop_limit - 1, base_us)
    s_sc = m.sync_us / 0.75
    base = base_us * s_sc
    unsafe = merge_attempted and (loop_limit > 1 or has_scatter)
    if not unsafe:
        return MergePendingSyncCost(0.0, 0.0, 0.0, 0.0, base, True)
    dr = (
        max(1, min(3, (loop_limit - 1) + int(has_scatter)))
        if extra_dram_reuse is None
        else extra_dram_reuse
    )
    pu = 10 if extra_page_updates is None else extra_page_updates
    rw = 308 if extra_reuse_dma_waits is None else extra_reuse_dma_waits
    require_nonneg(dr, pu, rw)
    dram_reuse_us = dr * m.loop_barrier_drain_us
    page_update_us = pu * 2.50 * s_sc
    reuse_wait_us = rw * 0.168 * (m.cp_cmd_us / 0.075)
    penalty = dram_reuse_us + page_update_us + reuse_wait_us
    return MergePendingSyncCost(
        dram_reuse_us, page_update_us, reuse_wait_us, penalty, base + penalty, False
    )


def inline_prefix_gather_us(
    m: Machine,
    *,
    listed_gathers: int = 0,
    inline_gathers: int = 0,
    entries_per_pe: int = 32,
    critical_path_us: float = 0.0,
    aux_base_us: float = 0.0,
) -> InlinePrefixGatherCost:
    """Price small (<=32-entry/PE) Inline vs Listed prefix gathers under critical-path load."""
    require_nonneg(
        listed_gathers, inline_gathers, entries_per_pe - 1, critical_path_us, aux_base_us
    )
    eligible = entries_per_pe <= INLINE_PREFIX_MAX_ENTRIES
    d_sc = 1.005 / m.gather_tbps
    m_sc = (16_000_000.0 / 0.97) / m.macs_per_pe_us
    per_listed = m.gather_start_us + m.gather_cp_hold_us + entries_per_pe * m.pert_index_us
    per_inline = (
        m.dm_prefix_ctrl_us + entries_per_pe * 0.005 * (m.dm_prefix_ctrl_us / 0.30)
        if eligible
        else per_listed
    )
    total_gathers = listed_gathers + inline_gathers
    base_aux = aux_base_us * d_sc
    baseline_path = base_aux + total_gathers * per_listed
    gather_path = base_aux + listed_gathers * per_listed + inline_gathers * per_inline
    crit = critical_path_us * m_sc
    if crit > 0.0:
        base_wall = max(crit, baseline_path)
        wall = max(crit, gather_path)
        off_crit = baseline_path <= crit
    else:
        base_wall = baseline_path
        wall = gather_path
        off_crit = False
    saving = max(0.0, base_wall - wall)
    return InlinePrefixGatherCost(gather_path, crit, wall, saving, off_crit, eligible)
