"""Recurrent chunk and state-decode cut candidate generation (WY32, WY64, decode)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from ...ir.program import Engine, Op, Program, Space, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .conv_modes import (
    ConvTileSpec as ConvTileSpec,
    conv1d_modes as conv1d_modes,
    conv1d_tile_us as conv1d_tile_us,
)
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl
from .fusion import build_io_cuts


class GdnGeometry(NamedTuple):
    heads: int
    head_dim: int
    state_bytes: int


def infer_gdn_geom(st_t: TensorSpec | None, rows: int) -> GdnGeometry:
    if st_t is None:
        return GdnGeometry(12, 128, rows * 12 * 128 * 128 * 4)
    vals = list(st_t.axes.values())
    heads = st_t.axes.get("V") or st_t.axes.get("Heads") or (vals[1] if len(vals) >= 3 else 12)
    hdim = 128
    if len(vals) >= 4:
        hdim = max(1, vals[-1])
    elif len(vals) == 3:
        last = vals[-1]
        rt = math.isqrt(last)
        hdim = rt if (last > 256 and rt * rt == last) else (last if last > 0 else 128)
    elif st_t.axes.get("D", 0) > 0:
        hdim = st_t.axes["D"]
    return GdnGeometry(max(1, heads), max(1, hdim), st_t.nbytes or rows * heads * hdim * hdim * 4)


def select_state_tensor(ins: Sequence[TensorSpec | None]) -> TensorSpec | None:
    valid = [t for t in ins if t is not None]
    if not valid:
        return None
    ranked = [
        t
        for t in valid
        if len(t.axes) >= 4
        or "state" in t.name.lower()
        or (len(t.axes) == 3 and ("V" in t.axes or "Heads" in t.axes))
    ]
    return max(ranked or valid, key=lambda t: (len(t.axes) >= 4, t.nbytes))


def gdn_candidates(op: Op, prog: Program, m: Machine) -> Sequence[CutCandidate]:
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip = tuple(range(len(op.inputs)))
    st_t = select_state_tensor(ins)
    rows = infer_rows(outs[0] if outs else st_t)
    g = infer_gdn_geom(st_t, rows)
    res: list[CutCandidate] = []
    if g.state_bytes <= 1_048_576:
        io = build_io_cuts(op, ins, outs, Space.DM)
        u32 = laws.wy_chunk_recurrence(m, rows, heads=g.heads, head_dim=g.head_dim)
        res.append(
            make_candidate(
                "wy_chunk_dm",
                op,
                io.in_cuts,
                io.out_cuts,
                (Step("wy_chunk", Engine.MAIN, u32, (), ip),),
                4,
                32.0,
                8.0,
                min(rows, 64),
            )
        )
        if rows >= 512 or op.attrs.get("chunk_size") == 64:
            u64 = laws.wy_chunk_recurrence(m, rows, g.heads, head_dim=g.head_dim, chunk_size=64)
            st64 = (Step("wy_chunk", Engine.MAIN, u64, (), ip),)
            res.append(
                make_candidate("wy_chunk_dm_c64", op, io.in_cuts, io.out_cuts, st64, 6, 48.0, 12.0)
            )
        if rows > 8:
            return tuple(res)
    st_hbm = g.state_bytes > 1_048_576 or (st_t is not None and st_t.space == Space.HBM)
    ic = tuple(make_tpl(t, Space.HBM if (t is st_t and st_hbm) else Space.DM) for t in ins)
    oc = tuple(
        make_tpl(
            t,
            Space.HBM if (t and t.space == Space.HBM and t.nbytes >= g.state_bytes) else Space.DM,
        )
        for t in outs
    ) or (make_tpl(None, Space.DM),)
    fp32 = st_t is not None and st_t.dtype in ("f32", "fp32")
    g_us = laws.gather(m, g.state_bytes, rows * g.heads) if st_hbm else 0.0
    s_us = laws.store(m, g.state_bytes, 256, active_slices=m.slices_per_chip) if st_hbm else 0.0
    modes = (
        (("tile16", rows),)
        if rows <= 8
        else (("tile16", min(rows, 16)), ("tile32", min(rows, 32)), ("fullpair", min(rows, 64)))
    )
    for mode, tr in modes:
        w = max(1, math.ceil(rows / max(1, tr)))
        c = laws.gdn_decode_step(
            m, g.state_bytes, rows, heads=g.heads, head_dim=g.head_dim, waves=w, fp32=fp32
        )
        if w >= 2 and st_hbm:
            bw = math.ceil(g.state_bytes / w)
            bb = max(0, g.state_bytes * 2 - 2 * bw)
            st = (
                Step("state_gather_pro", Engine.DMA, g_us / w, (), ip, 0, bw),
                Step("state_dma_body", Engine.DMA, (g_us + s_us) * (w - 1) / w, (0,), ip, 0, bb),
                Step("gdn_rec", Engine.MAIN, c.main_us, (0,), ip),
                Step("state_store_tail", Engine.DMA, s_us / w, (1, 2), ip, 0, bw),
            )
        elif st_hbm:
            st = (
                Step("state_gather", Engine.DMA, g_us, (), ip, 0, g.state_bytes),
                Step("gdn_rec", Engine.MAIN, c.main_us, (0,), ip),
                Step("state_store", Engine.DMA, s_us, (1,), ip, 0, g.state_bytes),
            )
        else:
            st = (Step("gdn_rec", Engine.MAIN, c.main_us, (), ip),)
        res.append(
            make_candidate(
                f"gdn_decode_{mode}_b2",
                op,
                ic,
                oc,
                st,
                8 if st_hbm else 4,
                32.0,
                8.0,
                tr,
                2,
                f"gdn_{mode}_b2",
            )
        )
    return tuple(res)
