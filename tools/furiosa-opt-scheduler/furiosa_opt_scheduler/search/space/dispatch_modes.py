"""Active candidate emitters for BatchedIndexSelect, SlotCombine blocks, and OneSl PlanBuilder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...cost.dispatch import allow_index_split, index_select_us, plan_onesl_us, slot_combine_us
from ...ir.program import Engine, Op, ShapeTemplate
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate
from .moe_regimes import build_moe_cand, int_opt as int_attr

DEFAULT_SLOT_ROW_BYTES: Final[int] = 28 * 1024


def float_attr(op: Op, key: str, default: float) -> float:
    raw = op.attrs.get(key, default)
    return float(raw) if isinstance(raw, (int, float)) else default


def index_select_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip: Sequence[int],
    gb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit single-call BatchedIndexSelect and guard window splits by T_setup threshold."""
    if "index_select_waves" not in op.attrs and not bool(op.attrs.get("batched_index_select")):
        return []
    ic_t, oc_t, ip_k = tuple(ic), tuple(oc), tuple(ip)
    waves = max(1, int_attr(op, "index_select_waves", 4))
    iters = max(0, int_attr(op, "index_select_iters", 1))
    split_calls = max(2, int_attr(op, "index_split_calls", 2))
    shadow_saved = max(0.0, float_attr(op, "index_shadow_saved_us", 0.0))
    single_u = index_select_us(m, waves, iters, calls=1)
    out = [
        make_candidate(
            "index_select_single",
            op,
            ic_t,
            oc_t,
            (Step("idx_sel_single", Engine.DMA, single_u, (), ip_k, 0, gb),),
            2,
        )
    ]
    if allow_index_split(m, shadow_saved, extra_calls=split_calls - 1):
        split_u = max(0.0, index_select_us(m, waves, iters, calls=split_calls) - shadow_saved)
        out.append(
            make_candidate(
                "index_select_split",
                op,
                ic_t,
                oc_t,
                (Step("idx_sel_split", Engine.DMA, split_u, (), ip_k, 0, gb),),
                2,
            )
        )
    return out


def slot_combine_modes(
    op: Op,
    hbm_ic: Sequence[ShapeTemplate],
    hbm_oc: Sequence[ShapeTemplate],
    ip: Sequence[int],
    live: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit SlotCombine CombBlk=128 vs CombBlk=64 candidates under mixed-RW BW + block sync."""
    if not (
        "combine_block_rows" in op.attrs
        or "slot_combine_bytes" in op.attrs
        or bool(op.attrs.get("slot_combine_blk_search", False))
    ):
        return []
    ip_k = tuple(ip)
    shards = max(1, int_attr(op, "combine_shards", max(1, m.chips)))
    row_b = max(256, int_attr(op, "slot_row_bytes", DEFAULT_SLOT_ROW_BYTES))
    base_b = int_attr(op, "slot_combine_bytes", 0)
    blks_128 = shards * max(1, math.ceil(max(1, live) / 128))
    out: list[CutCandidate] = []
    for blk_rows, buf in ((128, 2), (64, 1)):
        blks = shards * max(1, math.ceil(max(1, live) / blk_rows))
        if base_b > 0:
            hbm_b = round(base_b * (blks * blk_rows) / max(1, blks_128 * 128))
        else:
            hbm_b = blks * blk_rows * row_b
        us = slot_combine_us(m, hbm_b, blks)
        nm = f"combine_slot_blk{blk_rows}"
        out.append(
            build_moe_cand(
                nm,
                op,
                hbm_ic,
                hbm_oc,
                (Step(f"slot_comb_{blk_rows}", Engine.DMA, us, (), ip_k, 0, hbm_b),),
                sram=2,
                trf=0.0,
                tile_rows=min(max(1, live), blk_rows),
                buf=buf,
                pkey=nm,
                code_bytes=40_960,
            )
        )
    return out


def plan_onesl_modes(
    op: Op,
    dm_ic: Sequence[ShapeTemplate],
    dm_oc: Sequence[ShapeTemplate],
    ip: Sequence[int],
    live: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit partial-slice OneSl PlanBuilder candidates charging dispatch and slice utilization."""
    if "one_slice_dispatches" not in op.attrs and "plan_active_slices" not in op.attrs:
        return []
    ip_k = tuple(ip)
    dispatches = max(0, int_attr(op, "one_slice_dispatches", 42))
    act_sl = max(1, int_attr(op, "plan_active_slices", 64))
    base_work = max(0.0, float_attr(op, "plan_base_work_us", 10.5))
    copy_b = max(0, int_attr(op, "plan_copy_bytes", 0))
    sram_c = 2 if live <= 64 else (3 if live <= 256 else 4)
    u_part = plan_onesl_us(m, base_work, dispatches, act_sl, hbm_bytes=copy_b)
    out = [
        build_moe_cand(
            "route_plan_onesl_partial",
            op,
            dm_ic,
            dm_oc,
            (Step("plan_onesl_partial", Engine.MAIN, u_part, (), ip_k, 0, copy_b),),
            sram=sram_c,
            trf=0.0,
            tile_rows=min(max(1, live), 256),
            buf=1,
            pkey="route_plan_onesl_partial",
            code_bytes=49_152,
        )
    ]
    if bool(op.attrs.get("allow_full_slice_plan", False)):
        u_full = plan_onesl_us(m, base_work, 0, m.slices_per_chip, hbm_bytes=0)
        out.append(
            build_moe_cand(
                "route_plan_full_slice",
                op,
                dm_ic,
                dm_oc,
                (Step("plan_full_slice", Engine.MAIN, u_full, (), ip_k),),
                sram=sram_c,
                trf=0.0,
                tile_rows=min(max(1, live), 256),
                buf=1,
                pkey="route_plan_full_slice",
                code_bytes=32_768,
            )
        )
    return out
