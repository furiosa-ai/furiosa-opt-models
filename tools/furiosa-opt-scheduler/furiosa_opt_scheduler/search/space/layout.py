"""Shared tensor-template helpers, intra-chip slice cuts, and contraction step-DAG pricing."""

from __future__ import annotations

import math

from ...ir.program import AxisCut, ContractionShape, Engine, Op, ShapeTemplate, Space, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step


def make_candidate(
    name: str,
    op: Op,
    io: tuple[tuple[ShapeTemplate, ...], tuple[ShapeTemplate, ...]],
    steps: tuple[Step, ...],
    sram: int = 2,
    regs: tuple[float, float] = (0.0, 0.0),
    tile: tuple[int, int] = (64, 1),
    tags: tuple[str, str] = ("", ""),
    loop_mode: str = "sequential",
) -> CutCandidate:
    oi = max(0, len(steps) - 1)
    pk, tp = tags
    return CutCandidate(
        name,
        op.name,
        io[0],
        io[1],
        steps,
        tuple(oi for _ in io[1]),
        sram,
        regs[0],
        regs[1],
        tile[0],
        tile[1],
        pk or name,
        tp,
        loop_mode=loop_mode,
    )


def make_tpl(ts: TensorSpec | None, sp: Space, cuts: tuple[AxisCut, ...] = ()) -> ShapeTemplate:
    if ts is None:
        return ShapeTemplate(sp, "bf16", (), cuts, 512, 256)
    nb = ts.nbytes if ts.nbytes > 0 else None
    return ShapeTemplate(sp, ts.dtype, tuple(ts.axes.items()), cuts, 512, 256, nbytes_override=nb)


def infer_rows(ts: TensorSpec | None) -> int:
    if ts is None or not ts.axes:
        return 64
    for k in ("Rows", "B", "M", "D0"):
        if k in ts.axes:
            return max(1, ts.axes[k])
    return max(1, next(iter(ts.axes.values())))


def split_cuts(
    cl: tuple[str, int],
    sl: tuple[int, int, int],
    ctag: str,
    chips: int,
    tcut: AxisCut | None,
    tag_io: tuple[bool, bool],
    *,
    slice_order: str = "k_inner",
) -> tuple[tuple[AxisCut, ...], tuple[AxisCut, ...], tuple[AxisCut, ...]]:
    cl_ax, cl_fac = cl
    pm, pk, pn = sl
    a_c: list[AxisCut] = [tcut] if (tcut is not None and tag_io[0]) else []
    w_c: list[AxisCut] = []
    o_c: list[AxisCut] = [tcut] if (tcut is not None and tag_io[1]) else []
    if chips > 1 and tcut is None and ctag != "repl":
        ax = {"dp_m": "Rows", "tp_n": "N", "tp_k": "K"}[ctag]
        for cond, lst in (
            (ax in ("Rows", "K"), a_c),
            (ax in ("K", "N"), w_c),
            (ax in ("Rows", "N"), o_c),
        ):
            if cond:
                lst.append(AxisCut(ax, chips, "chip"))
    if cl_fac > 1:
        r_ax = "Rows" if cl_ax == "M" else cl_ax
        for cond, ax, lst in (
            (cl_ax in ("M", "K"), r_ax, a_c),
            (cl_ax in ("K", "N", "G"), cl_ax, w_c),
            (cl_ax in ("M", "N", "G"), r_ax, o_c),
        ):
            if cond:
                lst.append(AxisCut(ax, cl_fac, "cluster"))
    kn_pair = (
        ((pn, "N", w_c, o_c), (pk, "K", a_c, w_c))
        if slice_order == "n_inner"
        else ((pk, "K", a_c, w_c), (pn, "N", w_c, o_c))
    )
    for fac, ax, l1, l2 in ((pm, "Rows", a_c, o_c), *kn_pair):
        if fac > 1:
            l1.append(AxisCut(ax, fac, "slice"))
            l2.append(AxisCut(ax, fac, "slice"))
    return tuple(a_c), tuple(w_c), tuple(o_c)


def k_reduction_us(
    m: Machine,
    pk: int,
    cl_ax: str,
    cl_f: int,
    flits: int,
    waves: int,
    *,
    pn: int = 1,
    slice_order: str = "k_inner",
) -> float:
    us = (m.sync_us * waves) if (cl_ax == "K" and cl_f > 1) else 0.0
    if pk <= 1:
        return us
    if slice_order == "n_inner" and pn > 1:
        return (
            us
            + (laws.inter_transpose(m, max(1, flits), min(8, pk), min(8, pn)) + m.sync_us) * waves
        )
    if pk <= 8:
        return us + laws.broadcast(m, flits, 1, pk) * waves
    return (
        us + (laws.inter_transpose(m, max(1, flits // 8), 8, min(8, pk // 8)) + m.sync_us) * waves
    )


def act_broadcast_us(
    m: Machine,
    a_eb: float,
    er: int,
    k_l: int,
    sl: tuple[int, int, int],
    cl: tuple[str, int],
    mw: int,
    *,
    fetch_bytes: int | None = None,
    slice_order: str = "k_inner",
) -> float:
    pm, pk, pn = sl
    cl_ax, cl_f = cl
    a_sl = max(m.flit_bytes, math.ceil((er * k_l * a_eb) / max(1, pm * pk)))
    fb = (
        min(m.flit_bytes, max(1, int((k_l * a_eb) // max(1, pk))))
        if fetch_bytes is None
        else fetch_bytes
    )
    stride0 = 1 if slice_order == "n_inner" else pk
    if pn <= 1:
        us = 0.0
    elif pn <= 8:
        flits = max(1, math.ceil(a_sl / m.flit_bytes))
        us = laws.broadcast(m, flits, pn, stride0, fetch_bytes=fb) * mw
    else:
        subflit = max(1, math.ceil(m.flit_bytes / fb))
        us = laws.custom_broadcast(m, a_sl * stride0 * subflit, ring_size=min(256, pn * 4)) * mw
    return us + (m.sync_us * mw if (cl_ax == "N" and cl_f > 1) else 0.0)


def prefer_tdma_broadcast(
    m: Machine,
    onchip_us: float,
    a_bytes: int,
    fanout: int,
    *,
    slice0: int = 1,
    fetch_bytes: int | None = None,
) -> bool:
    """Prefer non-multicast TDMA when ring stride or sub-flit fetch makes switch slower."""
    fb = m.flit_bytes if fetch_bytes is None else fetch_bytes
    if fanout <= 1 or a_bytes <= 0 or (slice0 <= 1 and fb >= m.flit_bytes):
        return False
    return onchip_us + laws.gather(m, a_bytes) > laws.burst(m, a_bytes, fanout=fanout)


def build_contraction_steps(
    m: Machine,
    shape: ContractionShape,
    dims: tuple[int, int, int, int],
    nbytes: tuple[int, int, int],
    geom: tuple[int, int, int, int, int, int, int],
    flags: tuple[str, int, Space, Space, bool, int, float, float],
    *,
    use_tdma_bcast: bool = False,
    rest_mult: float = 1.0,
    extra_main_us: float = 0.0,
) -> tuple[tuple[Step, ...], int]:
    g_c, m_c, k_c, n_c = dims
    a_b, w_b, o_b = nbytes
    act_sl, o_act, o_run, m_w, tu_w, rest, n_repl = geom
    stat, buf, a_sp, o_sp, w_hbm, tile_r, red_u, skew = flags
    w_mult = rest_mult if (shape.groups > 1 and rest_mult > 1.0) else (m_w if stat == "act" else 1)
    w_dma_b = round(w_b * w_mult) if w_hbm else 0
    is_fp8 = shape.fp8 or shape.fp4
    util_ops = round(g_c * m_c * k_c * n_c * (m.slices_per_chip / max(1, act_sl)))
    rest_eff = round(rest * rest_mult * (m.slices_per_chip / max(1, act_sl))) if rest > 0 else 0
    main_u = (
        laws.mac(m, util_ops, fp8=is_fp8, fp32=shape.fp32, tu_cmds=tu_w) * skew
        + laws.fp4_restore(m, rest_eff)
        + red_u
        + extra_main_us
    )
    sub_u = laws.sto_trf(
        m, max(0.05, (w_b / max(1, act_sl)) / m.slab_bytes), stationary=(stat == "wei")
    )
    steps: list[Step] = []
    deps: list[int] = []
    if w_dma_b > 0:
        steps.append(
            Step("w_dma", Engine.DMA, laws.gather(m, w_dma_b), (), (1,), hbm_bytes=w_dma_b)
        )
        deps.append(len(steps) - 1)
    if a_sp == Space.HBM and a_b > 0:
        if (stat == "wei" or use_tdma_bcast) and n_repl > 1:
            a_u, a_hb = laws.burst(m, a_b, fanout=n_repl), a_b * n_repl
        else:
            a_u, a_hb = laws.gather(m, a_b), a_b
        steps.append(Step("a_dma", Engine.DMA, a_u, (), (0,), hbm_bytes=a_hb))
        deps.append(len(steps) - 1)
    steps.append(Step("sto_trf", Engine.SUB, sub_u, tuple(deps), (1,)))
    steps.append(
        Step("mac", Engine.MAIN, main_u, (len(steps) - 1,) if buf == 1 else tuple(deps), (0, 1))
    )
    oi = len(steps) - 1
    if o_sp == Space.HBM and o_b > 0:
        su = laws.store(m, o_b, o_run, active_slices=o_act)
        steps.append(Step("o_store", Engine.DMA, su, (oi,), (), hbm_bytes=o_b))
        oi = len(steps) - 1
    elif o_sp == Space.DM and buf == 1 and tile_r == 64:
        ep = max(1, math.ceil((g_c * m_c * n_c) / m.slices_per_chip))
        steps.append(Step("epilogue", Engine.MAIN, laws.ve(m, ep) * 0.25, (oi,), ()))
        oi = len(steps) - 1
    return tuple(steps), oi
