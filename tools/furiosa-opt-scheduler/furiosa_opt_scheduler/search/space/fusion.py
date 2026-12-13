"""Structural DM fusion discovery (add+norm, norm+quant+proj) and GDN state geometry."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from ...ir.program import (
    AxisCut,
    Engine,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
    dtype_bytes,
)
from ...machine import kernel_laws as kl, laws
from ...machine.spec import Machine
from . import dm_layout as dml
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl
from .stage_modes import residual_dm_modes
from .topology import TopoMap


class FusableOps(NamedTuple):
    norms: frozenset[str]
    quants: frozenset[str]


class IoCuts(NamedTuple):
    in_cuts: tuple[ShapeTemplate, ...]
    out_cuts: tuple[ShapeTemplate, ...]


def detect_fusable_ops(program: Program) -> FusableOps:
    ops = program.all_ops()
    prod = {v: o for o in ops for v in o.outputs}
    cons: dict[int, list[Op]] = {}
    for o in ops:
        for v in o.inputs:
            cons.setdefault(v, []).append(o)
    norms, quants = set(), set()
    for o in ops:
        p = prod.get(o.inputs[0]) if o.inputs else None
        if p is None or not dml.fused_vrf_legal(p, o, program):
            continue
        if o.role == OpRole.NORM and p.role == OpRole.ADD:
            norms.add(o.name)
        elif o.role == OpRole.QUANT and o.outputs and p.role == OpRole.NORM:
            if any(c.role in (OpRole.PROJ, OpRole.PCIE) for c in cons.get(o.outputs[0], ())):
                quants.add(o.name)
    return FusableOps(frozenset(norms), frozenset(quants))


def detect_lowrank_ops(program: Program) -> frozenset[str]:
    ops = program.all_ops()
    prod = {v: o for o in ops for v in o.outputs}
    out: set[str] = set()
    for o in ops:
        p = prod.get(o.inputs[0]) if o.inputs else None
        sh, psh = o.shape, (p.shape if p is not None else None)
        if o.role == OpRole.PROJ and p and p.role == OpRole.PROJ and sh and psh:
            if sh.groups == 1 == psh.groups and sh.k <= 512 and sh.n >= max(2048, 4 * sh.k):
                if psh.k == sh.n and psh.n == sh.k:
                    out.add(o.name)
    return frozenset(out)


def hypermix_candidate(op: Op, prog: Program, m: Machine) -> CutCandidate | None:
    """Emit a DM-resident fused low-rank residual mix candidate avoiding cross-DMN bounce."""
    sh = op.shape
    if sh is None or sh.groups != 1:
        return None
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    w_t = ins[1] if len(ins) > 1 else None
    web = dtype_bytes(w_t.dtype) if w_t else (1.0 if sh.fp8 else 2.0)
    wb = w_t.weight_bytes if (w_t and w_t.weight_bytes > 0) else math.ceil(sh.k * sh.n * web)
    whbm, waves = (w_t is None or w_t.space == Space.HBM), max(1, math.ceil(sh.m / 64))
    psl = max(1, math.ceil((sh.m * sh.n) / m.slices_per_chip))
    main_u = laws.mac(m, sh.m * sh.k * sh.n, fp8=(sh.fp8 or sh.fp4), fp32=sh.fp32, tu_cmds=waves)
    main_u += laws.ve(m, psl, tu_cmds=waves) * 0.5
    sto_u = laws.sto_trf(m, max(0.05, (wb / m.slices_per_chip) / m.slab_bytes), stationary=True)
    w_dma = laws.gather(m, wb) if (whbm and wb > 0) else 0.0
    ic = tuple(make_tpl(t, Space.HBM if (i == 1 and whbm) else Space.DM) for i, t in enumerate(ins))
    oc = tuple(make_tpl(t, Space.DM) for t in outs) or (make_tpl(None, Space.DM),)
    if w_dma > 0.0 and waves >= 2:
        f0, f1, b0 = 1.0 / waves, (waves - 1.0) / waves, math.ceil(wb / waves)
        st = (
            Step("hm_wdma_pro", Engine.DMA, w_dma * f0, (), (1,), 0, b0),
            Step("hm_wdma_body", Engine.DMA, w_dma * f1, (0,), (1,), 0, max(0, wb - b0)),
            Step("hm_sto", Engine.SUB, sto_u, (0,), (1,)),
            Step("hm_body", Engine.MAIN, main_u * f1, (0,), (0, 1)),
            Step("hm_tail", Engine.MAIN, main_u * f0, (1, 3), (0, 1)),
        )
        return make_candidate("hypermix_dm", op, ic, oc, st, 6, 32.0, 8.0, min(sh.m, 64), 2)
    st_l = [Step("hm_wdma", Engine.DMA, w_dma, (), (1,), 0, wb)] if w_dma > 0.0 else []
    d0, mp = ((0,) if st_l else ()), ((0, 1) if len(ins) > 1 else (0,))
    st_l.extend(
        (Step("hm_sto", Engine.SUB, sto_u, d0, (1,)), Step("hm_main", Engine.MAIN, main_u, d0, mp))
    )
    return make_candidate("hypermix_dm", op, ic, oc, tuple(st_l), 6, 32.0, 8.0, min(sh.m, 64), 1)


def build_io_cuts(
    op: Op,
    ins: list[TensorSpec | None],
    outs: list[TensorSpec | None],
    sp: Space,
    cut: AxisCut | None = None,
    tagged: frozenset[int] = frozenset(),
) -> IoCuts:
    res = (Space.TRF, Space.VRF)
    ic = tuple(
        make_tpl(
            t, t.space if (t and t.space in res) else sp, (cut,) if (cut and v in tagged) else ()
        )
        for v, t in zip(op.inputs, ins, strict=True)
    )
    oc = tuple(
        make_tpl(
            t, t.space if (t and t.space in res) else sp, (cut,) if (cut and v in tagged) else ()
        )
        for v, t in zip(op.outputs, outs, strict=True)
    )
    return IoCuts(ic, oc or (make_tpl(None, sp),))


def ve_norm_candidates(
    op: Op, prog: Program, m: Machine, tmap: TopoMap, *, eff_c: int, has_coll: bool, fusable: bool
) -> tuple[CutCandidate, ...]:
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip = tuple(range(len(op.inputs)))
    ot = outs[0] if outs else (ins[0] if ins else None)
    eb = dtype_bytes(ot.dtype) if ot else 2.0
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=4096)
    in_b, out_b = (
        max((t.nbytes for t in ins if t), default=0),
        max((t.nbytes for t in outs if t), default=0),
    )
    rows, w_ve = infer_rows(ot), max(1, math.ceil(infer_rows(ot) / 64))
    psl = max(1, math.ceil(nb / (m.slices_per_chip * max(0.5, eb))))
    n_add = (
        laws.custom_broadcast(m, max(64, psl * 2), ring_size=64) * 0.25 + m.sync_us * w_ve
        if op.role == OpRole.NORM
        else (
            kl.reduction_axis_placement_us(
                m, out_b, min(8, max(2, in_b // max(1, out_b))), waves=w_ve
            )
            if (op.role == OpRole.VE and out_b > 0 and in_b >= out_b * 8)
            else 0.0
        )
    )
    is_narrow_int = bool(ot and ot.dtype.lower() in ("u8", "i8", "i32", "u32", "int32"))
    ve_base = (
        laws.ve_i32_intra_reduce_us(m, psl, lane_width=1) + m.core_sync_us
        if (op.role == OpRole.VE and is_narrow_int)
        else laws.ve(m, psl)
    )
    vrf_p = dml.ve_vrf_passes(op, prog)
    mu, tr = ve_base * vrf_p + n_add, min(rows, 64)
    tms = tmap.op_modes.get(op.name)
    specs = [(tm.name, f"_{tm.tag}", tm.cut) for tm in tms] if tms else [("", "", None)]
    res: list[CutCandidate] = []

    part_dm = dml.uses_partitioned_dm(prog)
    dm_vars = dml.ve_dm_variants(
        op.role == OpRole.NORM, op.role == OpRole.QUANT, ot, tr, has_topo=bool(tms), part_dm=part_dm
    )

    def add(nm: str, io: IoCuts, st: Sequence[Step], sr: int, tp: str) -> None:
        if op.role == OpRole.NORM and io.in_cuts and io.in_cuts[0].space == Space.DM:
            if not dml.norm_dm_vrf_fits(io.in_cuts[0], tr):
                return
        res.append(
            make_candidate(nm, op, io.in_cuts, io.out_cuts, tuple(st), sr, 0.0, 2.0, tr, 1, nm, tp)
        )

    def add_dm(stem: str, st: Sequence[Step], sr: int, out_sp: Space = Space.DM) -> None:
        for tp, sfx, cut in specs:
            fb_i = build_io_cuts(op, ins, outs, Space.DM, cut, tmap.tagged_vids).in_cuts
            fb_o = build_io_cuts(op, ins, outs, out_sp, cut, tmap.tagged_vids).out_cuts
            for ti in dml.expand_ve_dm_ios(dm_vars, ins, outs, fb_i, fb_o, out_sp=out_sp):
                io = IoCuts(tuple(ti.in_cuts), tuple(ti.out_cuts))
                add(f"{stem}{sfx}{ti.suffix}", io, st, sr, tp)

    add_dm(f"{op.role.value}_dm", (Step("ve_main", Engine.MAIN, mu, (), ip),), 2)
    hbm_st = (
        (
            Step("ve_load", Engine.DMA, laws.gather(m, nb), (), ip, 0, nb),
            Step("ve_main", Engine.MAIN, mu, (0,), ip),
            Step(
                "ve_store", Engine.DMA, laws.store(m, nb, 256, active_slices=512), (1,), (), 0, nb
            ),
        )
        if nb > 0
        else (Step("ve_main", Engine.MAIN, mu, (), ip),)
    )
    for tp, sfx, cut in specs:
        add(
            f"{op.role.value}_hbm{sfx}",
            build_io_cuts(op, ins, outs, Space.HBM, cut, tmap.tagged_vids),
            hbm_st,
            1,
            tp,
        )
    if nb > 0 and op.role in (OpRole.ADD, OpRole.VE, OpRole.NORM):
        st_dh = (
            Step("ve_main", Engine.MAIN, mu, (), ip),
            Step(
                "ve_store", Engine.DMA, laws.store(m, nb, 256, active_slices=512), (0,), (), 0, nb
            ),
        )
        add_dm(f"{op.role.value}_dm_hbm", st_dh, 2, Space.HBM)

    sfu = op.role in (OpRole.NORM, OpRole.ACT)
    sub_u = laws.ve(m, psl if sfu else math.ceil(psl * eb), sub=True, sfu=sfu) * vrf_p
    if op.role == OpRole.VE and is_narrow_int:
        sub_u = max(sub_u, ve_base * vrf_p)
    if op.role == OpRole.NORM:
        sub_u += (
            laws.custom_broadcast(m, max(64, psl * 2), ring_size=64) * 0.25 * m.sub_switch_parity
            + m.sync_us
        )
    add_dm(
        f"{op.role.value}_sub_dm",
        (Step("ve_sub", Engine.SUB, sub_u, (), ip, switch_active=op.role == OpRole.NORM),),
        2,
    )

    if bool(op.attrs.get("in_dm_fold", False)):
        wb_sl = max(1, math.ceil(nb / m.slices_per_chip))
        fc = laws.in_dm_substep_fold_choice(m, nb, mu, working_bytes_per_slice=wb_sl)
        if fc.fold_in_dm:
            add_dm(
                f"{op.role.value}_in_dm_fold",
                (Step("ve_fold", Engine.MAIN, fc.folded_us, (), ip),),
                1,
            )

    can_fuse = fusable and dml.ve_vrf_legal(op, prog)

    def fused_u(el: int, base: float) -> float:
        if op.role == OpRole.QUANT:
            return max(0.05, 0.5 * el / (1000.0 * m.main_values_ns))
        return max(0.1, base - m.tu_start_us)

    if can_fuse:
        st_f = (Step("ve_fused", Engine.MAIN, fused_u(psl, mu), (), ip),)
        add_dm(f"{op.role.value}_fused_dm", st_f, 1)
    residual_dm_modes(op, ip, nb, m, add_dm)

    if eff_c >= 2 and not tms and not has_coll:
        sc = (AxisCut("Rows", eff_c, "chip"),)
        sp_io = IoCuts(
            tuple(make_tpl(t, Space.DM, sc) for t in ins),
            tuple(make_tpl(t, Space.DM, sc) for t in outs) or (make_tpl(None, Space.DM, sc),),
        )
        psp = max(1, math.ceil(psl / eff_c))
        ns = (
            (laws.custom_broadcast(m, max(64, psp * 2), ring_size=64) * 0.25 + m.sync_us)
            if op.role == OpRole.NORM
            else 0.0
        )
        msp = laws.ve(m, psp) * vrf_p + ns
        add(f"{op.role.value}_sp_dm", sp_io, (Step("ve_sp", Engine.MAIN, msp, (), ip),), 2, "sp")
        if can_fuse:
            add(
                f"{op.role.value}_sp_fused_dm",
                sp_io,
                (Step("ve_sp_fused", Engine.MAIN, fused_u(psp, msp), (), ip),),
                1,
                "sp",
            )
    return tuple(res)
