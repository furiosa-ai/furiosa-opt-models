"""Wave-piped projection step emission and cross-cluster replication transfer helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ...ir import program as pr
from ...ir.program import AxisCut, Engine, ShapeTemplate, Space
from ...machine import laws
from ...machine.spec import Machine
from . import factorize as fac, translayout
from .collective import StepChain
from .cuts import CutCandidate, Step, make_tpl
from .topology import TopoMode

RESIDENT_SPACES = (Space.TRF, Space.VRF)


def select_weight_spec(in_ts: Sequence[pr.TensorSpec | None]) -> pr.TensorSpec | None:
    tail = in_ts[1:]
    for ts in tail:
        if ts is not None and ts.space == Space.TRF:
            return ts
    for ts in tail:
        if ts is not None and ts.space != Space.VRF:
            return ts
    return tail[0] if tail else None


def align_resident_candidate(
    cand: CutCandidate, op_name: str, in_ts: Sequence[pr.TensorSpec | None]
) -> CutCandidate:
    if not any(ts is not None and ts.space in RESIDENT_SPACES for ts in in_ts):
        return replace(cand, op_name=op_name)
    ic = tuple(
        make_tpl(ts, ts.space)
        if (p < len(in_ts) and (ts := in_ts[p]) is not None and ts.space in RESIDENT_SPACES)
        else tpl
        for p, tpl in enumerate(cand.in_cuts)
    )
    extra = [
        p for p, ts in enumerate(in_ts) if p >= 2 and ts is not None and ts.space in RESIDENT_SPACES
    ]
    if not extra:
        return replace(cand, op_name=op_name, in_cuts=ic)
    steps = tuple(
        replace(st, input_ports=tuple(dict.fromkeys((*st.input_ports, *extra))))
        if (1 in st.input_ports or (0 in st.input_ports and not st.deps))
        else st
        for st in cand.steps
    )
    return replace(cand, op_name=op_name, in_cuts=ic, steps=steps)


SP_PAIRS = (
    (Space.DM, Space.DM),
    (Space.DM, Space.HBM),
    (Space.HBM, Space.DM),
    (Space.HBM, Space.HBM),
)
IoMap = dict[tuple[Space, Space], tuple[tuple[ShapeTemplate, ...], tuple[ShapeTemplate, ...]]]


@dataclass(frozen=True, slots=True)
class SliceWork:
    m: Machine
    sh: pr.ContractionShape
    tm: TopoMode
    tcut: AxisCut | None
    topo: str
    eff_c: int
    n_io: tuple[int, int]
    tag_io: tuple[bool, bool]
    whbm: bool
    dims: tuple[int, int, int, int]
    nbs: tuple[int, int, int]
    dts: tuple[str, str, str]
    rest: int
    qus: float
    ptag: str
    rskew: float = 1.0
    live_rows: int = 0


def build_io(w: SliceWork, cuts: fac.ContractionCuts, asl: int, oact: int, orun: int) -> IoMap:
    _, mc, kc, nc = w.dims
    ab, wb, ob = w.nbs
    adt, wdt, odt = w.dts
    wc = (
        tuple(c for c in cuts.weight if c.level == "time")
        if w.whbm
        else tuple(c for c in cuts.weight if c.level != "chip")
    )
    wsp, wsl = (Space.HBM, 512) if w.whbm else (Space.DM, asl)
    wt = ShapeTemplate(wsp, wdt, (("K", kc), ("N", nc)), wc, wsl, 256, not w.whbm, wb)
    pad = (ShapeTemplate(Space.DM, "bf16", (), (), asl, 256),) * max(0, w.n_io[0] - 2)
    out: IoMap = {}
    for asp, osp in SP_PAIRS:
        ha, ho = asp == Space.HBM, osp == Space.HBM
        ac, asl_a = (fac.chip_only(cuts.act), 512) if ha else (cuts.act, asl)
        oc, osl, oru = (fac.chip_only(cuts.out), 512, 256) if ho else (cuts.out, oact, orun)
        at = ShapeTemplate(asp, adt, (("Rows", mc), ("K", kc)), ac, asl_a, 256, False, ab)
        ot = ShapeTemplate(osp, odt, (("Rows", mc), ("N", nc)), oc, osl, oru, False, ob)
        ins: tuple[ShapeTemplate, ...] = (at, wt, *pad) if w.n_io[0] >= 2 else (at,)
        out[(asp, osp)] = (ins, (ot,) * max(1, w.n_io[1]))
    return out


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


def build_contraction_steps(
    buf: int,
    tw: int,
    wdu: float,
    wdb: int,
    au: float,
    adb: int,
    sub_u: float,
    mac_u: float,
    ost_u: float,
    ob: int,
    ep_u: float,
    osp: Space,
    tr: int,
    moe_pre: float = 0.0,
    moe_post: float = 0.0,
    sync_sto: bool = False,
) -> StepChain:
    st_l: list[Step] = [Step("moe_compact", Engine.MAIN, moe_pre, (), (0,))] if moe_pre > 0 else []
    pre_d: tuple[int, ...] = (0,) if st_l else ()
    if buf == 2 and tw >= 2 and (wdb > 0 or adb > 0):
        f0, f1 = 1.0 / tw, (tw - 1.0) / tw
        dmas = [x for x in (("w_dma", (1,), wdu, wdb), ("a_dma", (0,), au, adb)) if x[3] > 0]
        pro: list[int] = []
        bdy: list[int] = []
        for nm, port, du, hb in dmas:
            st_l.append(Step(f"{nm}_pro", Engine.DMA, du * f0, pre_d, port, 0, math.ceil(hb * f0)))
            pro.append(len(st_l) - 1)
        for (nm, port, du, hb), pi in zip(dmas, pro, strict=True):
            b0, deps = math.ceil(hb * f0), (pi, bdy[-1]) if bdy else (pi,)
            st_l.append(Step(f"{nm}_body", Engine.DMA, du * f1, deps, port, 0, max(0, hb - b0)))
            bdy.append(len(st_l) - 1)
        st_l.append(Step("sto_trf", Engine.SUB, sub_u, tuple(pro), (1,)))
        sto_i = len(st_l) - 1
        st_l.append(Step("mac_body", Engine.MAIN, mac_u * f1, tuple(pro), (0, 1)))
        mb_i = len(st_l) - 1
        tail_d = (*bdy, mb_i, sto_i) if sync_sto else (*bdy, mb_i)
        st_l.append(Step("mac_tail", Engine.MAIN, mac_u * f0, tail_d, (0, 1)))
    else:
        dp: list[int] = list(pre_d)
        if wdb > 0:
            st_l.append(Step("w_dma", Engine.DMA, wdu, pre_d, (1,), 0, wdb))
            dp.append(len(st_l) - 1)
        if adb > 0:
            st_l.append(Step("a_dma", Engine.DMA, au, pre_d, (0,), 0, adb))
            dp.append(len(st_l) - 1)
        st_l.append(Step("sto_trf", Engine.SUB, sub_u, tuple(dp), (1,)))
        md = (len(st_l) - 1,) if buf == 1 else tuple(dp)
        st_l.append(Step("mac", Engine.MAIN, mac_u, md, (0, 1)))
    if osp == Space.HBM and ob > 0:
        st_l.append(Step("o_store", Engine.DMA, ost_u, (len(st_l) - 1,), (), 0, ob))
    elif osp == Space.DM and buf == 1 and tr == 64:
        st_l.append(Step("epilogue", Engine.MAIN, ep_u, (len(st_l) - 1,), ()))
    if moe_post > 0.0:
        st_l.append(Step("moe_fold", Engine.DMA, moe_post, (len(st_l) - 1,), (), 0, ob))
    return StepChain(tuple(st_l), len(st_l) - 1)
