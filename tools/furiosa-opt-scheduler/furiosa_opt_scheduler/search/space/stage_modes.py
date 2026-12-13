"""Active-engine staging, OutCl crossover, TDMA ring preload, conjugate rot, and DM carry modes."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Final

from ...ir.program import Engine, Op, ShapeTemplate, Space, TensorSpec
from ...machine import laws
from ...machine.dma_laws import row_stage_us, tdma_ring_us, xcluster_bcast_us
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate, make_tpl
from .moe_regimes import build_moe_cand, int_opt as int_attr

OUTCL_WAVE_ROWS: Final[int] = 128
WIDECL_WAVE_ROWS: Final[int] = 256
OUTCL_WAVE_SETUP_US: Final[float] = 38.7
CONJ_PRECOMP_US_448: Final[float] = 51.2
CONJ_ONTHEFLY_US_448: Final[float] = 83.7
PLAN_DM_BASE_US: Final[float] = 18.0
PLAN_DM_SLOPE_US_448: Final[float] = 53.0
PLAN_HBM_PENALTY_US_448: Final[float] = 131.0


def outcl_wave_us(m: Machine, weight_bytes: int, local_rows: int, *, outcl: bool) -> float:
    """Price OutCl (1x cluster-sharded 128-row) vs WideCl (2x 256-row) shared linear waves."""
    if weight_bytes <= 0 or local_rows <= 0:
        return 0.0
    sw_tbps = 1.22 * (m.stream_tbps / 1.40)
    clk = 2.0 / m.clock_ghz
    waves = max(1, math.ceil(local_rows / (OUTCL_WAVE_ROWS if outcl else WIDECL_WAVE_ROWS)))
    wt_u = (0.5 * weight_bytes if outcl else 2.0 * weight_bytes) / (sw_tbps * 1e6)
    return wt_u + waves * OUTCL_WAVE_SETUP_US * clk


def outcl_wave_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip: Sequence[int],
    src_b: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit OutCl (<=128 local rows) vs WideCl (>=257 local rows) shared-weight wave candidates."""
    if "local_rows" not in op.attrs or not (
        bool(op.attrs.get("allow_out_cluster", False))
        or bool(op.attrs.get("outcl_crossover", False))
    ):
        return []
    ic_t, oc_t, ip_k = tuple(ic), tuple(oc), tuple(ip)
    lr = max(1, int_attr(op, "local_rows", 128))
    wb = max(1, int_attr(op, "weight_bytes", src_b))
    u_out = outcl_wave_us(m, wb, lr, outcl=True)
    u_wide = outcl_wave_us(m, wb, lr, outcl=False)
    st_out = (Step("shared_outcl", Engine.DMA, u_out, (), ip_k, 0, wb // 2),)
    st_wide = (Step("shared_widecl", Engine.DMA, u_wide, (), ip_k, 0, wb),)
    return [
        make_candidate("shared_outcl_128", op, ic_t, oc_t, st_out, 2),
        make_candidate("shared_widecl_256", op, ic_t, oc_t, st_wide, 2),
    ]


def row_copy_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip: Sequence[int],
    tb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit direct 2048B HBM row copy vs 64B DM-staged copy and own_hbm vs xcluster DM view."""
    ic_t, oc_t, ip_k = tuple(ic), tuple(oc), tuple(ip)
    out: list[CutCandidate] = []
    if ("dm_stage_burst_bytes" in op.attrs or "row_burst_bytes" in op.attrs) and tb > 0:
        row_b = max(256, int_attr(op, "row_burst_bytes", 2048))
        stg_b = max(1, int_attr(op, "dm_stage_burst_bytes", 64))
        act_sl = max(1, int_attr(op, "active_slices", 256))
        dir_u = row_stage_us(m, tb, row_b, active_slices=act_sl)
        stg_u = row_stage_us(m, tb, stg_b, active_slices=act_sl)
        st_dir = (Step("hbm_direct_row", Engine.DMA, dir_u, (), ip_k, 0, tb),)
        st_stg = (Step(f"dm_staged_{stg_b}b", Engine.DMA, stg_u, (), ip_k, 0, tb),)
        out.append(make_candidate("dma_hbm_direct_row", op, ic_t, oc_t, st_dir, 1))
        out.append(make_candidate(f"dma_dm_staged_{stg_b}b", op, ic_t, oc_t, st_stg, 2))
    if (
        "xcluster_bcast_tile_bytes" in op.attrs or bool(op.attrs.get("concurrent_bcast2", False))
    ) and tb > 0:
        tile_b = max(1, int_attr(op, "xcluster_bcast_tile_bytes", tb))
        own_u = laws.store(m, tile_b, 256, active_slices=m.slices_per_chip) + laws.gather(
            m, tile_b, trusted=True
        )
        xc_u = own_u + xcluster_bcast_us(m, tile_b)
        st_own = (Step("own_hbm_stage", Engine.DMA, own_u, (), ip_k, 0, tile_b),)
        st_xc = (Step("xcluster_dm_view", Engine.DMA, xc_u, (), ip_k, 0, tile_b),)
        out.append(make_candidate("dma_own_hbm_stage", op, ic_t, oc_t, st_own, 2))
        out.append(make_candidate("dma_xcluster_dm_view", op, ic_t, oc_t, st_xc, 2))
    return out


def preload_ring_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip: Sequence[int],
    tb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit deferred vs slice-TDMA-ring-contended overlapping HBM weight preload candidates."""
    if not (bool(op.attrs.get("preload_ring_contend", False)) or "overlap_hbm_bytes" in op.attrs):
        return []
    if tb <= 0:
        return []
    ic_t, oc_t, ip_k = tuple(ic), tuple(oc), tuple(ip)
    ov_b = max(1, int_attr(op, "overlap_hbm_bytes", tb))
    def_u = laws.gather(m, tb, trusted=True)
    ov_u = tdma_ring_us(def_u, ov_b, m)
    return [
        make_candidate(
            "dma_preload_deferred",
            op,
            ic_t,
            oc_t,
            (Step("preload_def", Engine.DMA, def_u, (), ip_k, 0, tb),),
            2,
        ),
        make_candidate(
            "dma_preload_overlapped",
            op,
            ic_t,
            oc_t,
            (Step("preload_ov", Engine.DMA, ov_u, (), ip_k, 0, tb),),
            2,
        ),
    ]


def conj_rot_us(m: Machine, rows: int, *, precomputed: bool) -> float:
    """Price per-head unit RMS norm plus conjugate output rotation (precomputed vs on-the-fly)."""
    if rows <= 0:
        return 0.0
    base = CONJ_PRECOMP_US_448 if precomputed else CONJ_ONTHEFLY_US_448
    return max(m.tu_start_us, base * (rows / 448.0) * (2.0 / m.clock_ghz))


def conj_rot_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    *,
    rows: int,
    res: list[CutCandidate],
) -> None:
    """Emit precomputed conjugate-table vs on-the-fly sign-flip unit-norm attention candidates."""
    if not (
        bool(op.attrs.get("unit_rms_norm_q", False)) or bool(op.attrs.get("conjugate_rot_o", False))
    ):
        return
    res.clear()
    ip, ic_t = tuple(range(len(op.inputs))), tuple(ic)
    oc = tuple(make_tpl(t, Space.DM) for t in outs) or (make_tpl(None, Space.DM),)
    for nm, pre in (("attend_conj_precomp", True), ("attend_conj_onthefly", False)):
        st = (Step(nm, Engine.MAIN, conj_rot_us(m, rows, precomputed=pre), (), ip),)
        res.append(make_candidate(nm, op, ic_t, oc, st, 3))


def plan_dm_modes(
    op: Op,
    dm_ic: Sequence[ShapeTemplate],
    dm_oc: Sequence[ShapeTemplate],
    ip: Sequence[int],
    live: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit direct DM router->plan fusion (PoolTile32 + Broadcast01(8,4)) vs HBM-staged plan."""
    a = op.attrs
    if not (a.get("router_plan_dm_fused") or a.get("pool_tile_32") or a.get("bcast01_32sl")):
        return []
    ip_k, clk = tuple(ip), 2.0 / m.clock_ghz
    fused_u = (PLAN_DM_BASE_US + PLAN_DM_SLOPE_US_448 * (max(1, live) / 448.0)) * clk
    hbm_u = fused_u + PLAN_HBM_PENALTY_US_448 * max(0.25, live / 448.0) * (1.40 / m.stream_tbps)
    sram_c, tr = (2 if live <= 64 else (3 if live <= 256 else 4)), min(live, 256)
    specs = (
        ("route_plan_dm_fused", Engine.MAIN, fused_u, 12_288),
        ("route_plan_hbm_staged", Engine.DMA, hbm_u, 49_536),
    )
    return [
        build_moe_cand(
            nm,
            op,
            dm_ic,
            dm_oc,
            (Step(nm, e, u, (), ip_k),),
            sram=sram_c,
            trf=0.0,
            tile_rows=tr,
            buf=1,
            pkey=nm,
            code_bytes=cb,
        )
        for nm, e, u, cb in specs
    ]


def residual_carry_us(m: Machine, nbytes: int, *, dm_fused: bool) -> float:
    """Price DM-resident 3-way fused residual carry vs HBM-staged residual round-trip."""
    if nbytes <= 0:
        return 0.0
    psl = max(1, math.ceil(nbytes / max(1, m.slices_per_chip * 2)))
    if dm_fused:
        return laws.ve(m, psl) * 0.75
    return (
        laws.gather(m, nbytes, trusted=True)
        + laws.store(m, nbytes, 256, active_slices=m.slices_per_chip)
        + 2.0 * laws.ve(m, psl)
    )


def residual_dm_modes(
    op: Op,
    ip: Sequence[int],
    nb: int,
    m: Machine,
    add_dm: Callable[[str, Sequence[Step], int, Space], None],
) -> None:
    """Emit DM-resident 3-way fused residual add vs HBM-staged carry candidates."""
    if not (
        bool(op.attrs.get("residual_dm_carry", False))
        or bool(op.attrs.get("fused_3way_add", False))
    ):
        return
    if nb <= 0:
        return
    ip_k = tuple(ip)
    dm_u = residual_carry_us(m, nb, dm_fused=True)
    hbm_u = residual_carry_us(m, nb, dm_fused=False)
    add_dm("add_dm_fused_3way", (Step("res_3way_dm", Engine.MAIN, dm_u, (), ip_k),), 1, Space.DM)
    add_dm(
        "add_hbm_residual_carry",
        (Step("res_hbm_carry", Engine.DMA, hbm_u, (), ip_k, 0, nb),),
        2,
        Space.HBM,
    )
