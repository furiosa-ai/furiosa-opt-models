"""Wave-piped projection step emission and cross-cluster replication transfer helpers."""

from __future__ import annotations

import math

from ...ir.program import AxisCut, Engine, ShapeTemplate, Space
from ...machine import laws
from ...machine.spec import Machine
from . import translayout
from .collective import StepChain
from .cuts import CutCandidate, Step


def pipe_cut(
    tpl: ShapeTemplate, buf: int, w: int, *, space: Space = Space.DM, axis: str = "TilePipe"
) -> ShapeTemplate:
    if space == Space.HBM:
        rb = tpl.nbytes
    else:
        rb = (
            min(tpl.nbytes, buf * max(32, math.ceil(tpl.nbytes / max(1, w))))
            if tpl.nbytes > 0
            else 0
        )
    cs = (*tuple(c for c in tpl.cuts if c.level != "time"), AxisCut(axis, buf, "time"))
    return ShapeTemplate(
        space, tpl.dtype, tpl.dims, cs, tpl.active_slices, tpl.run_bytes, False, rb or None
    )


def cross_repl_edge(src: ShapeTemplate, dst: ShapeTemplate) -> int:
    if translayout.cuts_by_level(src.cuts, "cluster") == translayout.cuts_by_level(
        dst.cuts, "cluster"
    ):
        return 0
    repl = translayout.dm_repl_factor(dst)
    return repl if repl >= 4 else 0


def cross_repl_dma(
    m: Machine, nbytes: int, repl: int, waves: int, *, use_hbm: bool
) -> tuple[float, int]:
    if repl <= 0 or nbytes <= 0:
        return (0.0, 0)
    if use_hbm:
        eff = nbytes * repl
        return (laws.gather(m, eff, trusted=True), eff)
    return (laws.sram_tdma_copy(m, nbytes, cross_cluster=True, repl_factor=repl, waves=waves), 0)


def pipe_store_dma(m: Machine, tpl: ShapeTemplate | None, *, enabled: bool) -> tuple[float, int]:
    if not enabled or tpl is None or tpl.nbytes <= 0:
        return (0.0, 0)
    return (laws.store(m, tpl.nbytes, tpl.run_bytes, active_slices=tpl.active_slices), tpl.nbytes)


def split_proj(
    base: CutCandidate,
    w: int,
    early_out: bool,
    save_us: float,
    *,
    extra_a_dma: tuple[float, int] = (0.0, 0),
    pipe_o_store: tuple[float, int] = (0.0, 0),
) -> StepChain:
    by_n = {
        k: (
            sum(s.us for s in base.steps if s.engine == Engine.DMA and s.name.startswith(k)),
            sum(s.hbm_bytes for s in base.steps if s.engine == Engine.DMA and s.name.startswith(k)),
        )
        for k in ("w_dma", "a_dma", "o_store")
    }
    if extra_a_dma[0] > 0.0:
        by_n["a_dma"] = (by_n["a_dma"][0] + extra_a_dma[0], by_n["a_dma"][1] + extra_a_dma[1])
    sub_u, main_u = base.engine_us(Engine.SUB), max(0.1, base.engine_us(Engine.MAIN) - save_us)
    f0, f1 = 1.0 / w, (w - 1.0) / w
    st, pd, bd = [], [], []
    dmas = [(nm, port, *by_n[nm]) for nm, port in (("w_dma", (1,)), ("a_dma", (0,))) if by_n[nm][0]]
    for nm, port, du, hb in dmas:
        st.append(Step(f"{nm}_pro", Engine.DMA, du * f0, (), port, 0, math.ceil(hb * f0)))
        pd.append(len(st) - 1)
    for (nm, port, du, hb), pi in zip(dmas, list(pd), strict=True):
        b0 = math.ceil(hb * f0)
        deps = (pi, bd[-1]) if bd else (pi,)
        st.append(Step(f"{nm}_body", Engine.DMA, du * f1, deps, port, 0, max(0, hb - b0)))
        bd.append(len(st) - 1)
    if sub_u > 0.0:
        st.append(Step("sto_pro", Engine.SUB, sub_u * f0, tuple(pd), (1,)))
        pd.append(len(st) - 1)
        st.append(Step("sto_body", Engine.SUB, sub_u * f1, tuple(bd), (1,)))
        bd.append(len(st) - 1)
    mp = (0, 1) if len(base.in_cuts) >= 2 else (0,)
    st.append(Step("mac_pro", Engine.MAIN, main_u * f0, tuple(pd), mp))
    imp = len(st) - 1
    if w >= 3 and bd:
        st.append(Step("mac_body", Engine.MAIN, main_u * (w - 2.0) / w, (imp,), mp))
        st.append(Step("mac_tail", Engine.MAIN, main_u * f0, (len(st) - 1, *bd), mp))
    else:
        st.append(Step("mac_body", Engine.MAIN, main_u * f1, (imp, *bd), mp))
    imb = len(st) - 1
    oi = imp if early_out else imb
    if pipe_o_store[0] > 0.0:
        su, ob = pipe_o_store
        b0 = math.ceil(ob * f0)
        st.append(Step("o_store_pro", Engine.DMA, su * f0, (imp,), (), 0, b0))
        oi = len(st) - 1
        st.append(Step("o_store_body", Engine.DMA, su * f1, (oi, imb), (), 0, max(0, ob - b0)))
    elif by_n["o_store"][0] > 0.0:
        st.append(
            Step("o_store", Engine.DMA, by_n["o_store"][0], (imb,), (), 0, by_n["o_store"][1])
        )
        oi = len(st) - 1
    return StepChain(tuple(st), oi)
