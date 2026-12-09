"""Factorized TU slice enumeration, MoE RowW/quartet skew law, and PPC/precision helpers."""

from __future__ import annotations

import math

from ...ir.program import AxisCut, ContractionShape, Op, ShapeTemplate, Space
from ...machine import laws
from ...machine.spec import Machine


def pow2_divs(val: int, cap: int) -> tuple[int, ...]:
    """Return all powers of 2 dividing max(1, val) up to max(1, cap)."""
    v, lim = max(1, val), max(1, cap)
    out: list[int] = []
    p = 1
    while p <= lim:
        if v % p == 0:
            out.append(p)
        p *= 2
    return tuple(out) or (1,)


def chip_only(cuts: tuple[AxisCut, ...]) -> tuple[AxisCut, ...]:
    return tuple(c for c in cuts if c.level == "chip")


def enumerate_slice_factors(
    m_l: int,
    k_l: int,
    n_l: int,
    per_cl: int,
    cl_f: int,
    m: Machine,
    a_eb: float,
    o_eb: float,
) -> tuple[tuple[int, int, int], ...]:
    """Enumerate legal power-of-2 (pm, pk, pn) with pm*pk*pn <= per_cl, Pareto-capped."""
    pms = tuple(p for p in (1, 2, 4, 8, 16) if p <= per_cl and (p == 1 or p <= m_l))
    k_unit, n_unit = max(1, k_l // 16), max(1, n_l // 8)
    er_ref = 64
    kept: list[tuple[int, int, int]] = []
    for pm in pms:
        rem = max(1, per_cl // pm)
        pks = pow2_divs(k_unit, min(32, rem))
        legal = [
            (pk, pn)
            for pk in pks
            for pn in pow2_divs(n_unit, max(1, rem // pk))
            if pm * pk * pn <= per_cl
        ] or [(1, 1)]
        scored: list[tuple[float, float, int, int, tuple[int, int]]] = []
        for pk, pn in legal:
            act_sl = min(m.slices_per_chip, cl_f * pm * pk * pn)
            util = m.slices_per_chip / max(1, act_sl)
            mac_r = (er_ref * k_l * n_l * util) / (m.macs_per_pe_us * m.engines)
            o_run = min(256, max(8, int(n_l * o_eb // max(1, pn))))
            fl = max(1, math.ceil((er_ref * n_l * o_eb) / max(1, pm * pn * m.flit_bytes)))
            a_sl = max(m.flit_bytes, math.ceil((er_ref * k_l * a_eb) / max(1, pm * pk)))
            fb = min(m.flit_bytes, max(1, int((k_l * a_eb) // max(1, pk))))
            kr = (
                laws.broadcast(m, fl, 1, pk)
                if 1 < pk <= 8
                else (
                    laws.inter_transpose(m, max(1, fl // 8), 8, min(8, pk // 8)) + m.sync_us
                    if pk > 8
                    else 0.0
                )
            )
            subf = max(1, math.ceil(m.flit_bytes / fb))
            ab_ki = (
                laws.broadcast(m, max(1, math.ceil(a_sl / m.flit_bytes)), pn, pk, fetch_bytes=fb)
                if 1 < pn <= 8
                else (
                    laws.custom_broadcast(m, a_sl * pk * subf, ring_size=min(256, pn * 4))
                    if pn > 8
                    else 0.0
                )
            )
            ab_ni = (
                laws.broadcast(m, max(1, math.ceil(a_sl / m.flit_bytes)), pn, 1, fetch_bytes=fb)
                if 1 < pn <= 8
                else (
                    laws.custom_broadcast(m, a_sl * subf, ring_size=min(256, pn * 4))
                    if pn > 8
                    else 0.0
                )
            )
            kr_ni = (
                laws.inter_transpose(m, fl, min(8, pk), min(8, pn)) + m.sync_us
                if pk > 1 and pn > 1
                else kr
            )
            scored.append((mac_r + kr + ab_ki, mac_r + kr_ni + ab_ni, -o_run, -act_sl, (pk, pn)))
        best_ki = min(scored, key=lambda x: (x[0], x[2], x[3]))[4]
        best_ni = min(scored, key=lambda x: (x[1], x[2], x[3]))[4]
        pn_hi = pow2_divs(n_unit, rem)[-1]
        pk_for_pn = pow2_divs(k_unit, min(32, max(1, rem // pn_hi)))[-1]
        pk_hi = pks[-1]
        pn_for_pk = pow2_divs(n_unit, max(1, rem // pk_hi))[-1]
        picks = (
            (best_ki, best_ni, (pk_for_pn, pn_hi), (pk_hi, pn_for_pk)) if pm == 1 else (best_ki,)
        )
        for pair in dict.fromkeys(picks):
            kept.append((pm, pair[0], pair[1]))
    return tuple(dict.fromkeys(kept))


def tr_lock_opts(m_l: int, g_l: int, grouped: bool) -> list[tuple[int, int]]:
    opts: list[tuple[int, int]] = []
    for tr in (16, 32, 48, 64, 128, 256, 512):
        if tr <= m_l or (tr in (64, 128) and tr <= max(128, m_l)) or (m_l < 16 and tr == 16):
            opts.append((tr, 1))
    if grouped and g_l >= 2:
        for lock in (4, 8):
            if g_l < lock:
                continue
            for tr in (256, 512):
                if lock * m_l >= tr // 2 or m_l >= tr // 2:
                    opts.append((tr, lock))
    return opts


def kn_tiles(
    er: int,
    k_l: int,
    n_l: int,
    sl: tuple[int, int, int],
    ebs: tuple[float, float],
    stat: str,
    w_pg: float,
    g_tile: int,
    m: Machine,
) -> list[tuple[int, int, float, float]]:
    pm, pk, pn = sl
    a_eb, o_eb = ebs
    k_cap, n_cap = max(1, k_l // max(1, 16 * pk)), max(1, n_l // max(1, 8 * pn))
    kt_opts = tuple(t for t in (1, 2, 4) if t == 1 or t <= k_cap)
    nt_opts = tuple(t for t in (1, 2) if t == 1 or t <= n_cap)
    for kt in kt_opts:
        for nt in nt_opts:
            vrf = min(m.vrf_kib, max(1.0, (er * (n_l / nt) * o_eb) / max(1, pm * pn * 1024.0)))
            vrf_raw = (er * (n_l / nt) * o_eb) / max(1, pm * pn * 1024.0)
            if stat == "act":
                trf_raw = (er * (k_l / kt) * a_eb) / max(1, pm * pk * 1024.0)
                if trf_raw <= m.trf_total_kib + 1e-6 and vrf_raw <= m.vrf_kib + 1e-6:
                    return [(kt, nt, max(2.0, trf_raw), vrf)]
            elif vrf_raw <= m.vrf_kib + 1e-6:
                trf = min(float(m.trf_total_kib), max(2.0, (w_pg * g_tile) / (kt * nt)))
                return [(kt, nt, trf, vrf)]
    kt, nt = (kt_opts[-1], nt_opts[-1]) if stat == "act" else (1, nt_opts[-1])
    vrf = min(m.vrf_kib, max(1.0, (er * (n_l / nt) * o_eb) / max(1, pm * pn * 1024.0)))
    tv = (
        (er * (k_l / kt) * a_eb) / max(1, pm * pk * 1024.0)
        if stat == "act"
        else (w_pg * g_tile) / (kt * nt)
    )
    return [(kt, nt, min(float(m.trf_total_kib), max(2.0, tv)), vrf)]


def moe_row_block_law(
    m_l: int, g_l: int, tr: int, stat: str, *, lockstep: int = 1
) -> tuple[int, int, float, float]:
    """Price MoE RowW/Lb block-width restore reduction vs lockstep quartet padding skew."""
    if lockstep <= 1 or g_l <= 1:
        er = min(m_l, tr)
        mw = max(1, math.ceil(m_l / max(1, er)))
        pad = (mw * er) / max(1, m_l) if er < tr else 1.0
        return er, mw, pad, float(mw) if stat == "act" else 1.0
    q_lock = min(g_l, lockstep)
    q_rows = q_lock * m_l
    q_waves = max(1, math.ceil(q_rows / tr))
    pad_skew = (q_waves * tr) / max(1, q_rows)
    rest_mult = 1.0 + (q_waves - 1) / max(1, q_lock)
    if stat == "act" and tr < m_l:
        rest_mult = max(rest_mult, float(math.ceil(m_l / tr)))
    return min(q_rows, tr), q_waves, pad_skew, rest_mult


def ppc_bank_penalty_us(
    m: Machine, k_l: int, a_eb: float, pk: int, tw: int, is_narrow: bool, ppc: int
) -> tuple[float, float]:
    """Return (extra_main_us, tile_bytes_mult) for PPC in {1, 2} narrow-fetch bank conflict."""
    row_bytes = int(k_l * a_eb // max(1, pk))
    fb = min(m.flit_bytes, max(1, row_bytes))
    if fb > 8 or not (is_narrow or row_bytes % 256 == 0):
        return 0.0, 1.0
    base = tw * m.bank_conflict_512b_factor * m.tu_start_us
    return (base, 1.0) if ppc == 1 else (base / ppc + tw * m.core_imp_cmd_us, 1.15)


def precision_modes(
    op: Op, shape: ContractionShape, a_dt: str, w_dt: str
) -> tuple[tuple[str, ContractionShape, str, str, bool], ...]:
    """Return (tag, eff_shape, eff_a_dt, eff_w_dt, inline_quant) precision choices."""
    raw_prec = op.attrs.get("precisions")
    allow_mixed = bool(op.attrs.get("allow_mixed_precision", False))
    if not allow_mixed and not isinstance(raw_prec, (list, tuple)):
        return (("", shape, a_dt, w_dt, False),)
    modes = (
        tuple(str(p).lower() for p in raw_prec)
        if isinstance(raw_prec, (list, tuple))
        else ("bf16", "fp8")
    )
    out: list[tuple[str, ContractionShape, str, str, bool]] = []
    for mode in dict.fromkeys(modes):
        if mode == "fp8":
            sh = ContractionShape(
                shape.m, shape.k, shape.n, shape.groups, True, False, False, shape.sharded
            )
            out.append(("_fp8", sh, "fp8", "fp8", a_dt.lower() != "fp8"))
        elif mode == "bf16":
            sh = ContractionShape(
                shape.m, shape.k, shape.n, shape.groups, False, False, False, shape.sharded
            )
            out.append(("_bf16", sh, "bf16", "bf16", False))
    return tuple(out) or (("", shape, a_dt, w_dt, False),)


def make_io_templates(
    op: Op,
    sp_io: tuple[Space, Space, bool],
    dts: tuple[str, str, str],
    dims: tuple[int, int, int],
    nbs: tuple[int, int, int],
    cuts: tuple[tuple[AxisCut, ...], tuple[AxisCut, ...], tuple[AxisCut, ...]],
    sl_info: tuple[int, int, int],
) -> tuple[tuple[ShapeTemplate, ...], tuple[ShapeTemplate, ...]]:
    """Build normalized ShapeTemplates (HBM tensors carry chip-level cuts only)."""
    a_sp, o_sp, w_hbm = sp_io
    a_dt, w_dt, o_dt = dts
    m_c, k_c, n_c = dims
    a_b, w_b, o_b = nbs
    a_c, w_c, o_c = cuts
    act_sl, o_act, o_run = sl_info
    at = ShapeTemplate(
        a_sp,
        a_dt,
        (("Rows", m_c), ("K", k_c)),
        chip_only(a_c) if a_sp == Space.HBM else a_c,
        512 if a_sp == Space.HBM else act_sl,
        256,
        False,
        a_b,
    )
    wt = ShapeTemplate(
        Space.HBM if w_hbm else Space.DM,
        w_dt,
        (("K", k_c), ("N", n_c)),
        chip_only(w_c) if w_hbm else w_c,
        512 if w_hbm else act_sl,
        256,
        not w_hbm,
        w_b,
    )
    ot = ShapeTemplate(
        o_sp,
        o_dt,
        (("Rows", m_c), ("N", n_c)),
        chip_only(o_c) if o_sp == Space.HBM else o_c,
        512 if o_sp == Space.HBM else o_act,
        256 if o_sp == Space.HBM else o_run,
        False,
        o_b,
    )
    in_t: tuple[ShapeTemplate, ...] = (at, wt) if len(op.inputs) >= 2 else (at,)
    if len(op.inputs) > 2:
        pad = ShapeTemplate(Space.DM, "bf16", (), (), act_sl, 256)
        in_t = (*in_t, *(pad for _ in range(len(op.inputs) - 2)))
    return in_t, tuple(ot for _ in op.outputs) or (ot,)
