"""Structural DM fusion discovery (add+norm, norm+quant+proj) and GDN state geometry."""

from __future__ import annotations

import math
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
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl
from .topology import TopoMap


class FusableOps(NamedTuple):
    norms: frozenset[str]
    quants: frozenset[str]


class GdnGeometry(NamedTuple):
    heads: int
    head_dim: int
    state_bytes: int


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
        if o.role == OpRole.NORM and p and p.role == OpRole.ADD:
            norms.add(o.name)
        elif o.role == OpRole.QUANT and o.outputs and p and p.role == OpRole.NORM:
            if any(c.role in (OpRole.PROJ, OpRole.PCIE) for c in cons.get(o.outputs[0], ())):
                quants.add(o.name)
    return FusableOps(frozenset(norms), frozenset(quants))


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
            t,
            t.space if (t is not None and t.space in res) else sp,
            (cut,) if (cut and v in tagged) else (),
        )
        for v, t in zip(op.inputs, ins, strict=True)
    )
    oc = tuple(
        make_tpl(
            t,
            t.space if (t is not None and t.space in res) else sp,
            (cut,) if (cut and v in tagged) else (),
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
    in_b = max((t.nbytes for t in ins if t), default=0)
    out_b = max((t.nbytes for t in outs if t), default=0)
    rows = infer_rows(ot)
    w_ve = max(1, math.ceil(rows / 64))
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
    mu, tr = ve_base + n_add, min(rows, 64)
    tms = tmap.op_modes.get(op.name)
    specs = [(tm.name, f"_{tm.tag}", tm.cut) for tm in tms] if tms else [("", "", None)]
    res: list[CutCandidate] = []

    def add(nm: str, io: IoCuts, st: tuple[Step, ...], sr: int, tp: str) -> None:
        res.append(make_candidate(nm, op, io.in_cuts, io.out_cuts, st, sr, 0.0, 2.0, tr, 1, nm, tp))

    for sp in (Space.DM, Space.HBM):
        st = (
            [Step("ve_load", Engine.DMA, laws.gather(m, nb), (), ip, 0, nb)]
            if (sp == Space.HBM and nb > 0)
            else []
        )
        st.append(Step("ve_main", Engine.MAIN, mu, (0,) if st else (), ip))
        if sp == Space.HBM and nb > 0:
            st.append(
                Step(
                    "ve_store",
                    Engine.DMA,
                    laws.store(m, nb, 256, active_slices=512),
                    (len(st) - 1,),
                    (),
                    0,
                    nb,
                )
            )
        for tp, sfx, cut in specs:
            io = build_io_cuts(op, ins, outs, sp, cut, tmap.tagged_vids)
            add(
                f"{op.role.value}_{sp.lower()}{sfx}", io, tuple(st), 1 if sp == Space.HBM else 2, tp
            )
    if nb > 0 and op.role in (OpRole.ADD, OpRole.VE, OpRole.NORM):
        st_dh = (
            Step("ve_main", Engine.MAIN, mu, (), ip),
            Step(
                "ve_store", Engine.DMA, laws.store(m, nb, 256, active_slices=512), (0,), (), 0, nb
            ),
        )
        for tp, sfx, cut in specs:
            ic = build_io_cuts(op, ins, outs, Space.DM, cut, tmap.tagged_vids).in_cuts
            oc = build_io_cuts(op, ins, outs, Space.HBM, cut, tmap.tagged_vids).out_cuts
            add(f"{op.role.value}_dm_hbm{sfx}", IoCuts(ic, oc), st_dh, 2, tp)

    sfu = op.role in (OpRole.NORM, OpRole.ACT)
    sub_u = laws.ve(m, psl if sfu else math.ceil(psl * eb), sub=True, sfu=sfu)
    if op.role == OpRole.VE and is_narrow_int:
        sub_u = max(sub_u, ve_base)
    if op.role == OpRole.NORM:
        sub_u += (
            laws.custom_broadcast(m, max(64, psl * 2), ring_size=64) * 0.25 * m.sub_switch_parity
            + m.sync_us
        )
    for tp, sfx, cut in specs:
        io = build_io_cuts(op, ins, outs, Space.DM, cut, tmap.tagged_vids)
        add(f"{op.role.value}_sub_dm{sfx}", io, (Step("ve_sub", Engine.SUB, sub_u, (), ip),), 2, tp)

    if bool(op.attrs.get("in_dm_fold", False)):
        fold_c = laws.in_dm_substep_fold_choice(
            m, nb, mu, working_bytes_per_slice=max(1, math.ceil(nb / m.slices_per_chip))
        )
        if fold_c.fold_in_dm:
            for tp, sfx, cut in specs:
                io = build_io_cuts(op, ins, outs, Space.DM, cut, tmap.tagged_vids)
                add(
                    f"{op.role.value}_in_dm_fold{sfx}",
                    io,
                    (Step("ve_fold", Engine.MAIN, fold_c.folded_us, (), ip),),
                    1,
                    tp,
                )

    if fusable:
        fmu = (
            max(0.05, 0.5 * psl / (1000.0 * m.main_values_ns))
            if op.role == OpRole.QUANT
            else max(0.1, mu - m.tu_start_us)
        )
        for tp, sfx, cut in specs:
            io = build_io_cuts(op, ins, outs, Space.DM, cut, tmap.tagged_vids)
            add(
                f"{op.role.value}_fused_dm{sfx}",
                io,
                (Step("ve_fused", Engine.MAIN, fmu, (), ip),),
                1,
                tp,
            )

    if eff_c >= 2 and not tms and not has_coll:
        sc = (AxisCut("Rows", eff_c, "chip"),)
        sp_io = IoCuts(
            tuple(make_tpl(t, Space.DM, sc) for t in ins),
            tuple(make_tpl(t, Space.DM, sc) for t in outs) or (make_tpl(None, Space.DM, sc),),
        )
        psp = max(1, math.ceil(psl / eff_c))
        ns = (
            laws.custom_broadcast(m, max(64, psp * 2), ring_size=64) * 0.25 + m.sync_us
            if op.role == OpRole.NORM
            else 0.0
        )
        msp = laws.ve(m, psp) + ns
        add(f"{op.role.value}_sp_dm", sp_io, (Step("ve_sp", Engine.MAIN, msp, (), ip),), 2, "sp")
        if fusable:
            fsp = (
                max(0.05, 0.5 * psp / (1000.0 * m.main_values_ns))
                if op.role == OpRole.QUANT
                else max(0.1, msp - m.tu_start_us)
            )
            add(
                f"{op.role.value}_sp_fused_dm",
                sp_io,
                (Step("ve_sp_fused", Engine.MAIN, fsp, (), ip),),
                1,
                "sp",
            )
    return tuple(res)
