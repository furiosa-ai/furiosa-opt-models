"""Tile-loop candidate builder and exact Pareto pre-filter for factorized contractions."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

from ...ir.program import AxisCut, ContractionShape, Op, Space
from ...machine.spec import Machine
from .collective import monolithic_allreduce_steps
from .cuts import CutCandidate, Step
from .factorize import kn_tiles, make_io_templates, moe_row_block_law, ppc_bank_penalty_us
from .layout import (
    act_broadcast_us,
    build_contraction_steps,
    k_reduction_us,
    prefer_tdma_broadcast,
    split_cuts,
)

_SP_PAIRS = (
    (Space.DM, Space.DM),
    (Space.DM, Space.HBM),
    (Space.HBM, Space.DM),
    (Space.HBM, Space.HBM),
)


def pareto_pre_filter(cands: Sequence[CutCandidate]) -> tuple[CutCandidate, ...]:
    """Fast exact Pareto pre-filter per (in_keys, out_keys, topo, stat, step_skeleton)."""
    buckets: dict[tuple[object, ...], list[CutCandidate]] = {}
    for c in cands:
        key = (
            tuple(x.canonical_key() for x in c.in_cuts),
            tuple(x.canonical_key() for x in c.out_cuts),
            c.topology,
            c.name.split("_", 1)[0],
            tuple((s.engine, s.deps, s.input_ports) for s in c.steps),
            c.output_steps,
        )
        buckets.setdefault(key, []).append(c)
    out: list[CutCandidate] = []
    for grp in buckets.values():
        if len(grp) == 1:
            out.append(grp[0])
            continue
        grp.sort(
            key=lambda c: (c.cp_us(), c.total_us(), c.sram_pages, abs(c.tile_rows - 64), c.name)
        )
        kept: list[CutCandidate] = []
        for cand in grp:
            n_st = len(cand.steps)
            if not any(
                k.sram_pages <= cand.sram_pages
                and all(
                    k.steps[i].us <= cand.steps[i].us + 1e-12
                    and k.steps[i].pcie_bytes <= cand.steps[i].pcie_bytes
                    and k.steps[i].hbm_bytes <= cand.steps[i].hbm_bytes
                    for i in range(n_st)
                )
                for k in kept
            ):
                kept.append(cand)
        out.extend(kept)
    return tuple(out)


def emit_slice_candidates(
    op: Op,
    eff_sh: ContractionShape,
    machine: Machine,
    cl: tuple[str, int],
    sl: tuple[int, int, int],
    local_dims: tuple[int, int, int, int],
    chip_dims: tuple[int, int, int, int],
    nbs: tuple[int, int, int],
    dts: tuple[str, str, str],
    ebs: tuple[float, float, float],
    meta: tuple[
        str, str, AxisCut | None, int, tuple[bool, bool], bool, int, float, float, float, str
    ],
    tr_locks: Sequence[tuple[int, int]],
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, tuple[tuple[Step, ...], str, int, int, int]],
) -> None:
    """Emit all legal tile/residency/slice_order/PPC candidates for one (cl, pm, pk, pn)."""
    cl_ax, cl_f = cl
    pm, pk, pn = sl
    m_l, k_l, n_l, g_l = local_dims
    g_c, m_c, k_c, n_c = chip_dims
    a_b, w_b, o_b = nbs
    a_dt, w_dt, o_dt = dts
    a_eb, w_eb, o_eb = ebs
    topo_n, ctag, tcut, eff_c, tag_io, w_hbm, rest, w_sc, skew, q_us, p_tag = meta

    act_sl = min(machine.slices_per_chip, cl_f * pm * pn * pk)
    o_act = min(machine.slices_per_chip, cl_f * pm * pn)
    n_repl = (cl_f if cl_ax == "N" else 1) * pn
    m_comp = max(m_c, math.ceil(m_l / pm) * pm * (cl_f if cl_ax == "M" else 1))
    w_pg = (k_l * n_l * w_eb * w_sc) / max(1, pk * pn * 1024.0)
    g_tile = max(1, min(g_l, int(machine.trf_half_kib / max(0.25, w_pg))))
    g_w = math.ceil(g_l / g_tile)
    o_run = min(256, max(8, int(n_l * o_eb // max(1, pn))))
    is_narrow = eff_sh.fp8 or eff_sh.fp4 or a_eb <= 1.0
    s_ords = ("k_inner", "n_inner") if (pk > 1 and pn > 1) else ("k_inner",)

    for s_ord in s_ords:
        cuts = split_cuts(cl, sl, ctag, eff_c, tcut, tag_io, slice_order=s_ord)
        so_t, s0_eff = ("_ni", 1) if s_ord == "n_inner" else ("", pk)
        kb_t = "_kb" if (pk >= 16 and pk > pn and s_ord == "k_inner") else ""
        for (tr, lock), stat, buf, (a_sp, o_sp) in itertools.product(
            tr_locks, ("act", "wei"), (1, 2), _SP_PAIRS
        ):
            er, mw, pad_sk, r_mult = moe_row_block_law(m_l, g_l, tr, stat, lockstep=lock)
            base_tw = math.ceil(g_l / min(g_l, lock)) * mw if lock > 1 else mw * g_w
            if buf == 2 and base_tw < 2:
                continue
            in_t, out_t = make_io_templates(
                op,
                (a_sp, o_sp, w_hbm),
                (a_dt, w_dt, o_dt),
                (m_c, k_c, n_c),
                (a_b, w_b, o_b),
                cuts,
                (act_sl, o_act, o_run),
            )
            for kt, nt, trf, vrf in kn_tiles(
                er, k_l, n_l, sl, (a_eb, o_eb), stat, w_pg, g_tile, machine
            ):
                tw = base_tw * kt * nt
                tb0 = er * ((k_l / kt) * a_eb + (n_l / nt) * o_eb) / max(1, act_sl)
                b_p1, _ = ppc_bank_penalty_us(machine, k_l, a_eb, pk, tw, is_narrow, 1)
                for ppc in (1, 2) if b_p1 > 0.0 else (1,):
                    b_us_p, tb_m = ppc_bank_penalty_us(machine, k_l, a_eb, pk, tw, is_narrow, ppc)
                    sram = max(
                        1, buf * math.ceil(tb0 * tb_m / machine.sram_page_bytes) + int(w_hbm)
                    )
                    if sram > machine.sram_pages:
                        continue
                    mt = "rt" if pm == 1 else f"pm{pm}"
                    lt = f"_e{lock}" if lock > 1 else ""
                    pp_t = f"_p{ppc}" if ppc > 1 else ""
                    pkey = (
                        f"{stat}_{mt}_k{pk}_n{pn}{kb_t}{so_t}_c{cl_ax}_t{tr}{lt}"
                        f"{pp_t}{p_tag}_b{buf}_{a_sp.lower()}_{o_sp.lower()}_{ctag}"
                    )
                    kn_t = (f"_kt{kt}" if kt > 1 else "") + (f"_nt{nt}" if nt > 1 else "")
                    cn = f"{pkey}{kn_t}_r{er}"
                    if cn in seen:
                        continue
                    seen.add(cn)
                    flits = max(
                        1,
                        math.ceil((er * (n_l / nt) * o_eb) / max(1, pm * pn * machine.flit_bytes)),
                    )
                    ru = k_reduction_us(
                        machine, pk, cl_ax, cl_f, flits, tw, pn=pn, slice_order=s_ord
                    )
                    use_tdma = False
                    if n_repl > 1 and a_b > 0 and (stat == "act" or a_sp == Space.DM):
                        fb = min(machine.flit_bytes, max(1, int((k_l * a_eb) // max(1, pk))))
                        b_us = act_broadcast_us(
                            machine,
                            a_eb,
                            er,
                            k_l,
                            sl,
                            cl,
                            mw * nt,
                            fetch_bytes=fb,
                            slice_order=s_ord,
                        )
                        if a_sp == Space.HBM and prefer_tdma_broadcast(
                            machine, b_us, a_b, n_repl, slice0=s0_eff, fetch_bytes=fb
                        ):
                            use_tdma = True
                        else:
                            ru += b_us
                    st, oi = build_contraction_steps(
                        machine,
                        eff_sh,
                        (g_c, m_comp, k_c, n_c),
                        (a_b, w_b, o_b),
                        (act_sl, o_act, o_run, mw, tw, rest, n_repl),
                        (stat, buf, a_sp, o_sp, w_hbm, tr, ru, skew * pad_sk),
                        use_tdma_bcast=use_tdma,
                        rest_mult=r_mult,
                        extra_main_us=b_us_p + q_us,
                    )
                    base_st = st
                    if eff_c >= 2 and tcut is None and ctag == "tp_k":
                        st, oi = monolithic_allreduce_steps(machine, base_st, o_b, eff_c)
                    cand = CutCandidate(
                        cn,
                        op.name,
                        in_t,
                        out_t,
                        st,
                        tuple(oi for _ in out_t),
                        sram,
                        trf,
                        vrf,
                        er,
                        buf,
                        pkey,
                        topo_n or ctag,
                    )
                    cands.append(cand)
                    if eff_c >= 2 and tcut is None:
                        sp_meta[cn] = (base_st, ctag, a_b, o_b, n_c)
