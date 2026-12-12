"""Active attention overlap modes: fold compute hiding, fused DM PageTopK, and Sub-TU ceiling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...ir.program import Engine, Op, ShapeTemplate, Space, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .burst_modes import float_attr, int_attr
from .cuts import CutCandidate, Step, make_candidate, make_tpl

FOLD_EXPOSED_GAIN_US: Final[float] = 6.50
FOLD_HIDDEN_GAIN_US: Final[float] = 1.15
PAGE_TOPK_HBM_SAVED_US: Final[float] = 142.0
PAGE_TOPK_DEFER_TAX_US: Final[float] = 20.0
SUB_TO_TRF_GBPS: Final[float] = 5.3
SUB_DM_CONTEND_MULT: Final[float] = 1.25
SUB_ATTEND_FIXED_US: Final[float] = 4.30
FUSED_FOLD_GAIN_US: Final[float] = 9.79
FUSED_FOLD_ZC_GAIN_US: Final[float] = 36.9
FUSED_FOLD_PRESSURE_US: Final[float] = 4.60
FUSED_FOLD_DM_CAP: Final[int] = 131_072
FIXED_BASE_SFU_EXPOSED: Final[float] = 0.58


def fixed_base_us(
    m: Machine,
    rows: int,
    qd: int,
    ctx: int,
    kv_dim: int,
    waves: int,
    mac_b: float,
) -> float:
    """Price 1-pass fixed-base exp flash core without running-max or decay rescale."""
    has_kv = 0 < kv_dim <= qd * 2
    if has_kv and kv_dim % 512 == 0 and qd % 256 == 0 and qd > kv_dim:
        hd = 256
    else:
        hd = 128 if (qd >= 128 and qd % 128 == 0) else max(64, qd)
    qh = max(1, qd // hd)
    kt = max(1, math.ceil(ctx / 2048))
    tsteps = max(1, waves * kt)
    sc_psl = max(1, math.ceil((rows * qh * ctx) / m.slices_per_chip))
    ve_u = laws.ve(m, sc_psl, tu_cmds=tsteps)
    sfu_u = laws.ve(m, sc_psl, sfu=True, tu_cmds=tsteps)
    return max(mac_b, ve_u + sfu_u) + FIXED_BASE_SFU_EXPOSED * min(mac_b, sfu_u)


def shared_fold_delta(tile_rows: int, dm_bytes: int, zerocopy: bool) -> float:
    """Price shared-KV fused fold gain (-36.9 us/win for zerocopy TileRows<=2, disabled >=4)."""
    if zerocopy:
        return -FUSED_FOLD_ZC_GAIN_US if tile_rows <= 2 else FUSED_FOLD_PRESSURE_US
    fits = tile_rows < 4 and dm_bytes <= FUSED_FOLD_DM_CAP
    return -FUSED_FOLD_GAIN_US if fits else FUSED_FOLD_PRESSURE_US


def emit_fold_overlap(
    op: Op,
    ic: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    kv_b: int,
    res: list[CutCandidate],
) -> None:
    """Model max(kv_gather, attend_fold_compute): 6.5 us/fold exposed vs 1.15 us hidden."""
    folds = max(1, int_attr(op, "attend_fold_windows", 112))
    clk, d_sc = 2.0 / m.clock_ghz, 1.005 / m.gather_tbps
    comp_u = max(1.0, float_attr(op, "fold_compute_us", 18.0)) * clk
    gath_u = max(0.0, float_attr(op, "kv_gather_us", 0.0)) * d_sc
    fus_m, unf_m = folds * max(0.0, comp_u - FOLD_EXPOSED_GAIN_US * clk), folds * comp_u
    ip, ic_t = tuple(range(len(op.inputs))), tuple(ic)
    for sp in (Space.DM, Space.HBM):
        oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
        if gath_u > 0.0:
            st_f = (
                Step("kv_gather", Engine.DMA, folds * gath_u, (), ip, 0, kv_b),
                Step("fold_fused", Engine.MAIN, fus_m, (), ip),
            )
            st_u = (
                Step("kv_gather", Engine.DMA, folds * gath_u, (), ip, 0, kv_b),
                Step("fold_unfused", Engine.MAIN, unf_m, (), ip),
                Step("fold_tail", Engine.MAIN, folds * FOLD_HIDDEN_GAIN_US * clk, (0, 1), ()),
            )
        else:
            st_f = (Step("fold_fused", Engine.MAIN, fus_m, (), ip),)
            st_u = (Step("fold_unfused", Engine.MAIN, unf_m, (), ip),)
        sfx = sp.lower()
        res.append(make_candidate(f"attend_fold_fused_{sfx}", op, ic_t, oc, st_f, 5))
        res.append(make_candidate(f"attend_fold_unfused_{sfx}", op, ic_t, oc, st_u, 4))


def emit_page_topk(
    op: Op,
    ic: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    kv_b: int,
    res: list[CutCandidate],
) -> None:
    """Price fused DM commit_view PageTopK vs separate HBM idx_scores + StoS and deferred store."""
    if not bool(op.attrs.get("fused_page_topk", False)) and "idx_scores_bytes" not in op.attrs:
        return
    clk, bw_sc = 2.0 / m.clock_ghz, m.stream_tbps / 1.40
    idx_b = max(1, int_attr(op, "idx_scores_bytes", 5_242_880))
    base_u = max(1.0, float_attr(op, "page_topk_base_us", 713.0)) * clk
    sep_u = base_u + PAGE_TOPK_HBM_SAVED_US * (idx_b / 5_242_880.0) / bw_sc
    def_u = base_u + PAGE_TOPK_DEFER_TAX_US * clk
    ip, ic_t = tuple(range(len(op.inputs))), tuple(ic)
    for sp in (Space.DM, Space.HBM):
        oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
        sfx = sp.lower()
        st_fus = (Step("page_topk_fused", Engine.MAIN, base_u, (), ip, 0, kv_b),)
        st_sep = (Step("page_topk_hbm_stos", Engine.DMA, sep_u, (), ip, 0, kv_b + idx_b),)
        st_def = (Step("page_topk_deferred_bc", Engine.SUB, def_u, (), ip),)
        res.append(make_candidate(f"attend_page_topk_fused_{sfx}", op, ic_t, oc, st_fus, 5))
        res.append(make_candidate(f"attend_page_topk_separate_{sfx}", op, ic_t, oc, st_sep, 4))
        res.append(make_candidate(f"attend_page_topk_deferred_{sfx}", op, ic_t, oc, st_def, 5))


def emit_sub_attend(
    op: Op,
    ic: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    kv_b: int,
    res: list[CutCandidate],
) -> None:
    """Model Sub-TU serial block ceiling (to_trf 5.3 GB/s/slice + 25% Main DM read stretch)."""
    if "sub_attend_blocks" not in op.attrs:
        return
    blks = max(1, int_attr(op, "sub_attend_blocks", 16))
    sl_b = max(1, int_attr(op, "sub_block_slice_bytes", 16_384))
    gath_blk = max(1.0, float_attr(op, "gather_block_us", 8.8)) * (1.005 / m.gather_tbps)
    clk = 2.0 / m.clock_ghz
    v_trf_u = (sl_b / (SUB_TO_TRF_GBPS * 1_000.0)) * clk
    k_trf_u = v_trf_u * SUB_DM_CONTEND_MULT
    sub_blk = v_trf_u + k_trf_u + SUB_ATTEND_FIXED_US * clk
    main_blk = max(1.0, float_attr(op, "main_block_us", 6.0)) * clk
    ip, ic_t = tuple(range(len(op.inputs))), tuple(ic)
    for sp in (Space.DM, Space.HBM):
        oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
        st_sub = (
            Step("sub_blk_gather", Engine.DMA, blks * gath_blk, (), ip, 0, kv_b),
            Step("sub_blk_main", Engine.MAIN, blks * main_blk, (), ip),
            Step("sub_blk_serial", Engine.SUB, blks * sub_blk, (), ip),
        )
        res.append(make_candidate(f"attend_sub_saturated_{sp.lower()}", op, ic_t, oc, st_sub, 5))
