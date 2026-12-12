"""Factorized TU slice geometry, switch laws, MoE RowW skew, and PPC/precision ADTs."""

from __future__ import annotations

import math
from typing import NamedTuple

from ...ir.program import AxisCut
from ...machine import dpe_rate_laws as drl, laws
from ...machine.spec import Machine


class SliceFactor(NamedTuple):
    pm: int
    pk: int
    pn: int


class ClusterSplit(NamedTuple):
    axis: str
    factor: int


class PpcPenalty(NamedTuple):
    extra_main_us: float
    tile_bytes_mult: float


class TileOption(NamedTuple):
    tile_rows: int
    lockstep: int


class RowBlockSpec(NamedTuple):
    eff_rows: int
    m_waves: int
    pad_skew: float
    restore_mult: float


class KnTileSpec(NamedTuple):
    k_tiles: int
    n_tiles: int
    trf_kib: float
    vrf_kib: float


class ContractionCuts(NamedTuple):
    act: tuple[AxisCut, ...]
    weight: tuple[AxisCut, ...]
    out: tuple[AxisCut, ...]


def pow2_divs(val: int, cap: int) -> tuple[int, ...]:
    v, lim = max(1, val), max(1, cap)
    return tuple(
        1 << k for k in range(lim.bit_length()) if (1 << k) <= lim and v % (1 << k) == 0
    ) or (1,)


def chip_only(cuts: tuple[AxisCut, ...]) -> tuple[AxisCut, ...]:
    return tuple(c for c in cuts if c.level == "chip")


def enumerate_slice_factors(
    ml: int, kl: int, nl: int, pcl: int, clf: int, m: Machine, aeb: float, oeb: float
) -> tuple[SliceFactor, ...]:
    ku = max(1, kl // max(4, round(8 / max(0.5, aeb))))
    nu, er, kept, c1 = max(1, nl // 8), 64, [], ClusterSplit("M", 1)
    for pm in (p for p in (1, 2, 4, 8, 16) if p <= pcl and (p == 1 or p <= ml)):
        rem = max(1, pcl // pm)
        pks = pow2_divs(ku, min(128, rem))
        legal = [
            SliceFactor(pm, pk, pn)
            for pk in pks
            for pn in pow2_divs(nu, max(1, rem // pk))
            if pm * pk * pn <= pcl
        ] or [SliceFactor(pm, 1, 1)]
        sc = []
        for sf in legal:
            asl = min(m.slices_per_chip, clf * sf.pm * sf.pk * sf.pn)
            mr = (er * kl * nl * m.slices_per_chip / max(1, asl)) / (m.macs_per_pe_us * m.engines)
            orun = min(256, max(8, int(nl * oeb // max(1, sf.pn))))
            fl = max(1, math.ceil((er * nl * oeb) / max(1, sf.pm * sf.pn * m.flit_bytes)))
            fb = min(m.flit_bytes, max(1, int((kl * aeb) // max(1, sf.pk))))
            k1 = k_reduction_us(m, sf.pk, "M", 1, fl, 1, pn=sf.pn, slice_order="k_inner")
            k2 = k_reduction_us(m, sf.pk, "M", 1, fl, 1, pn=sf.pn, slice_order="n_inner")
            a1 = act_broadcast_us(m, aeb, er, kl, sf, c1, 1, fb, "k_inner")
            a2 = act_broadcast_us(m, aeb, er, kl, sf, c1, 1, fb, "n_inner")
            sc.append((mr + k1 + a1, mr + k2 + a2, -orun, -asl, sf))
        b1 = min(sc, key=lambda x: (x[0], x[2], x[3]))[4]
        b2 = min(sc, key=lambda x: (x[1], x[2], x[3]))[4]
        full = tuple(SliceFactor(pm, pk, pow2_divs(nu, max(1, rem // pk))[-1]) for pk in pks)
        kept.extend((b1, b2, *full) if pm == 1 else (b1,))
    return tuple(dict.fromkeys(kept))


def tr_lock_opts(ml: int, gl: int, grouped: bool) -> tuple[TileOption, ...]:
    opts = [
        TileOption(tr, 1)
        for tr in (8, 16, 32, 48, 64, 128, 256, 512, 1024)
        if tr <= ml
        or (tr in (64, 128) and tr <= max(128, ml))
        or (ml < 8 and tr == 8)
        or (ml < 16 and tr == 16)
    ]
    if grouped and gl >= 2:
        opts.extend(
            TileOption(tr, lk)
            for lk in (4, 8)
            if gl >= lk
            for tr in (256, 512)
            if lk * ml >= tr // 2 or ml >= tr // 2
        )
    return tuple(opts)


def kn_tiles(
    er: int,
    kl: int,
    nl: int,
    sl: SliceFactor,
    aeb: float,
    oeb: float,
    stat: str,
    wpg: float,
    gt: int,
    m: Machine,
) -> tuple[KnTileSpec, ...]:
    kts = tuple(t for t in (1, 2, 4) if t == 1 or t <= max(1, kl // max(1, 16 * sl.pk)))
    nts = tuple(t for t in (1, 2, 4, 8, 16) if t == 1 or t <= max(1, nl // max(1, 8 * sl.pn)))
    out: list[KnTileSpec] = []
    multi_n = sl.pm == 1 and wpg > m.trf_total_kib * 4.0
    for kt in kts:
        for nt in nts:
            vr = (er * (nl / nt) * oeb) / max(1, sl.pm * sl.pn * 1024.0)
            if vr > m.vrf_kib + 1e-6:
                continue
            vrf = min(m.vrf_kib, max(1.0, vr))
            if stat == "act":
                tr = (er * (kl / kt) * aeb) / max(1, sl.pm * sl.pk * 1024.0)
                if tr > m.trf_total_kib + 1e-6:
                    continue
                trf = max(2.0, tr)
            else:
                trf = min(float(m.trf_total_kib), max(2.0, (wpg * gt) / (kt * nt)))
            out.append(KnTileSpec(kt, nt, trf, vrf))
            if not multi_n:
                return tuple(out)
        if out:
            return tuple(out)
    kt, nt = (kts[-1], nts[-1]) if stat == "act" else (1, nts[-1])
    vrf = min(m.vrf_kib, max(1.0, (er * (nl / nt) * oeb) / max(1, sl.pm * sl.pn * 1024.0)))
    den = max(1, sl.pm * sl.pk * 1024.0)
    tv = (er * (kl / kt) * aeb) / den if stat == "act" else (wpg * gt) / (kt * nt)
    return (KnTileSpec(kt, nt, min(float(m.trf_total_kib), max(2.0, tv)), vrf),)


def moe_row_block_law(
    ml: int, gl: int, tr: int, stat: str, *, lockstep: int = 1, routing_skew: float = 1.0
) -> RowBlockSpec:
    sk = max(1.0, float(routing_skew)) if gl > 1 else 1.0
    if lockstep <= 1 or gl <= 1:
        er, mw = min(ml, tr), max(1, math.ceil(ml / max(1, min(ml, tr))))
        pad = ((mw * er) / max(1, ml)) if gl <= 1 else sk
        rm_s = 1.0 + (sk - 1.0) * (1.0 if tr < ml * sk else 0.5)
        return RowBlockSpec(er, mw, pad, (float(mw) if stat == "act" else 1.0) * rm_s)
    ql, qr = min(gl, lockstep), min(gl, lockstep) * ml
    eff_qr, qw_nom = math.ceil(qr * sk), max(1, math.ceil(qr / tr))
    qw = max(1, math.ceil(eff_qr / tr))
    rm = 1.0 + max(float(qw_nom - 1), (qr * sk) / tr - 1.0) / max(1, ql)
    if stat == "act" and tr < ml:
        rm = max(rm, float(math.ceil((ml * sk) / tr)))
    return RowBlockSpec(min(eff_qr, tr), qw, ((qw_nom * tr) / max(1, qr)) * sk, rm)


def ppc_bank_penalty_us(
    m: Machine, kl: int, aeb: float, pk: int, tw: int, narrow: bool, ppc: int
) -> PpcPenalty:
    rb = int(kl * aeb // max(1, pk))
    if min(m.flit_bytes, max(1, rb)) > 8 or not (narrow or rb % 256 == 0):
        return PpcPenalty(0.0, 1.0)
    b = tw * m.bank_conflict_512b_factor * m.tu_start_us
    return PpcPenalty(b, 1.0) if ppc == 1 else PpcPenalty(b / ppc + tw * m.core_imp_cmd_us, 1.15)


def split_cuts(
    cl: ClusterSplit,
    sl: SliceFactor,
    ctag: str,
    chips: int,
    tcut: AxisCut | None,
    tag_io: tuple[bool, bool],
    slice_order: str = "k_inner",
) -> ContractionCuts:
    ac = [tcut] if (tcut is not None and tag_io[0]) else []
    wc: list[AxisCut] = []
    oc = [tcut] if (tcut is not None and tag_io[1]) else []
    if chips > 1 and tcut is None and ctag != "repl":
        ax = {"dp_m": "Rows", "tp_n": "N", "tp_k": "K"}[ctag]
        for cond, lst in ((ax != "N", ac), (ax != "Rows", wc), (ax != "K", oc)):
            if cond:
                lst.append(AxisCut(ax, chips, "chip"))
    if cl.factor > 1:
        rax, ca = ("Rows" if cl.axis == "M" else cl.axis), cl.axis
        pairs = ((ca in ("M", "K"), rax, ac), (ca != "M", ca, wc), (ca != "K", rax, oc))
        for cond, ax, lst in pairs:
            if cond:
                lst.append(AxisCut(ax, cl.factor, "cluster"))
    kn = (
        ((sl.pn, "N", wc, oc), (sl.pk, "K", ac, wc))
        if slice_order == "n_inner"
        else ((sl.pk, "K", ac, wc), (sl.pn, "N", wc, oc))
    )
    for fv, ax, l1, l2 in ((sl.pm, "Rows", ac, oc), *kn):
        if fv > 1:
            l1.append(AxisCut(ax, fv, "slice"))
            l2.append(AxisCut(ax, fv, "slice"))
    return ContractionCuts(tuple(ac), tuple(wc), tuple(oc))


def k_reduction_us(
    m: Machine,
    pk: int,
    cl_ax: str,
    cl_f: int,
    fl: int,
    w: int,
    *,
    pn: int = 1,
    slice_order: str = "k_inner",
) -> float:
    us = (m.sync_us * w) if (cl_ax == "K" and cl_f > 1) else 0.0
    if pk <= 1:
        return us
    if slice_order == "n_inner" and pn > 1:
        return us + (laws.inter_transpose(m, max(1, fl), min(8, pk), min(8, pn)) + m.sync_us) * w
    if pk <= 8:
        return us + laws.broadcast(m, fl, 1, pk) * w
    return us + (laws.inter_transpose(m, max(1, fl // 8), 8, min(8, pk // 8)) + m.sync_us) * w


def act_broadcast_us(
    m: Machine,
    aeb: float,
    er: int,
    kl: int,
    sl: SliceFactor | tuple[int, int, int],
    cl: ClusterSplit | tuple[str, int],
    mw: int,
    fetch_bytes: int | None = None,
    slice_order: str = "k_inner",
) -> float:
    (pm, pk, pn), (cl_ax, cl_f) = sl, cl
    asl = max(m.flit_bytes, math.ceil((er * kl * aeb) / max(1, pm * pk)))
    fb = (
        min(m.flit_bytes, max(1, int((kl * aeb) // max(1, pk))))
        if fetch_bytes is None
        else fetch_bytes
    )
    s0 = 1 if slice_order == "n_inner" else pk
    if pn <= 1:
        us = 0.0
    elif s0 >= 32:
        us = drl.switch_slice0_ring_hop_us(m, asl, slice0=s0).switch_us * mw
    elif pn <= 8:
        us = laws.broadcast(m, max(1, math.ceil(asl / m.flit_bytes)), pn, s0, fetch_bytes=fb) * mw
    else:
        us = (
            laws.custom_broadcast(
                m, asl * s0 * max(1, math.ceil(m.flit_bytes / fb)), ring_size=min(256, pn * 4)
            )
            * mw
        )
    return us + (m.sync_us * mw if (cl_ax == "N" and cl_f > 1) else 0.0)


def prefer_tdma_broadcast(
    m: Machine,
    onchip_us: float,
    ab: int,
    fanout: int,
    *,
    slice0: int = 1,
    fetch_bytes: int | None = None,
) -> bool:
    fb = m.flit_bytes if fetch_bytes is None else fetch_bytes
    if fanout <= 1 or ab <= 0 or (slice0 <= 1 and fb >= m.flit_bytes):
        return False
    return onchip_us + laws.gather(m, ab) > laws.burst(m, ab, fanout=fanout)
