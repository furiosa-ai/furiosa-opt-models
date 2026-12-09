"""Structural DM fusion discovery (add+norm, norm+quant+proj) and GDN state geometry."""

from __future__ import annotations

import math

from ...ir import program as pr
from ...ir.program import AxisCut, Engine, Op, OpRole, Program, ShapeTemplate, Space, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step
from .layout import infer_rows, make_candidate as _mk, make_tpl
from .topology import TopoMap


def detect_fusable_ops(program: Program) -> tuple[frozenset[str], frozenset[str]]:
    """Return (fused_norm_ops, fused_quant_ops) eligible for in-DM VRF fusion."""
    ops = program.all_ops()
    prod: dict[int, Op] = {v: o for o in ops for v in o.outputs}
    cons: dict[int, list[Op]] = {}
    for o in ops:
        for v in o.inputs:
            cons.setdefault(v, []).append(o)

    fused_norms: set[str] = set()
    fused_quants: set[str] = set()
    for o in ops:
        if o.role == OpRole.NORM and o.inputs:
            p = prod.get(o.inputs[0])
            if p is not None and p.role == OpRole.ADD:
                fused_norms.add(o.name)
        elif o.role == OpRole.QUANT and o.inputs and o.outputs:
            p = prod.get(o.inputs[0])
            dn = cons.get(o.outputs[0], ())
            if (
                p is not None
                and p.role == OpRole.NORM
                and any(c.role in (OpRole.PROJ, OpRole.PCIE) for c in dn)
            ):
                fused_quants.add(o.name)
    return frozenset(fused_norms), frozenset(fused_quants)


def infer_gdn_geom(st_t: TensorSpec | None, rows: int) -> tuple[int, int, int]:
    """Infer (heads, head_dim, state_bytes) for rank-4 [B,H,D,D] and rank-3 [B,H,D*D] state."""
    if st_t is None:
        return 12, 128, rows * 12 * 128 * 128 * 4
    vals = list(st_t.axes.values())
    heads = st_t.axes.get("V") or st_t.axes.get("Heads") or (vals[1] if len(vals) >= 3 else 12)
    head_dim = 128
    if len(vals) >= 4:
        head_dim = max(1, vals[-1])
    elif len(vals) == 3:
        last = vals[-1]
        root = math.isqrt(last)
        if last > 256 and root * root == last:
            head_dim = root
        elif last > 0:
            head_dim = last
    elif "D" in st_t.axes and st_t.axes["D"] > 0:
        head_dim = st_t.axes["D"]
    st_b = st_t.nbytes if st_t.nbytes > 0 else rows * heads * head_dim * head_dim * 4
    return max(1, heads), max(1, head_dim), st_b


def _ioc(
    op: Op,
    ins: list[TensorSpec | None],
    outs: list[TensorSpec | None],
    sp: Space,
    cut: AxisCut | None = None,
    tagged: frozenset[int] = frozenset(),
) -> tuple[tuple[ShapeTemplate, ...], tuple[ShapeTemplate, ...]]:
    ic = tuple(
        make_tpl(t, sp, (cut,) if (cut is not None and v in tagged) else ())
        for v, t in zip(op.inputs, ins, strict=True)
    )
    oc = tuple(
        make_tpl(t, sp, (cut,) if (cut is not None and v in tagged) else ())
        for v, t in zip(op.outputs, outs, strict=True)
    ) or (make_tpl(None, sp),)
    return ic, oc


def ve_norm_candidates(
    op: Op,
    prog: Program,
    m: Machine,
    tmap: TopoMap,
    *,
    eff_c: int,
    has_coll: bool,
    fusable: bool,
) -> tuple[CutCandidate, ...]:
    """Generate VE, norm, add, act, and quant cuts including DM fusion and SP variants."""
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ip = tuple(range(len(op.inputs)))
    o_t = outs[0] if outs else (ins[0] if ins else None)
    eb = pr.dtype_bytes(o_t.dtype) if o_t else 2.0
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=4096)
    psl = max(1, math.ceil(nb / (m.slices_per_chip * max(0.5, eb))))
    mu = laws.ve(m, psl, tu_cmds=1)
    if op.role == OpRole.NORM:
        mu += laws.custom_broadcast(m, max(64, psl * 2), ring_size=64) * 0.25 + m.sync_us
    rows = infer_rows(o_t)
    tmodes = tmap.op_modes.get(op.name)
    specs: list[tuple[str, str, AxisCut | None]] = (
        [(tm.name, f"_{tm.tag}", tm.cut) for tm in tmodes] if tmodes else [("", "", None)]
    )
    res: list[CutCandidate] = []
    for sp in (Space.DM, Space.HBM):
        st = (
            [Step("ve_load", Engine.DMA, laws.gather(m, nb), (), ip, hbm_bytes=nb)]
            if (sp == Space.HBM and nb > 0)
            else []
        )
        st.append(Step("ve_main", Engine.MAIN, mu, (0,) if st else (), ip))
        if sp == Space.HBM and nb > 0:
            su = laws.store(m, nb, 256, active_slices=512)
            st.append(Step("ve_store", Engine.DMA, su, (len(st) - 1,), (), hbm_bytes=nb))
        sram = 1 if sp == Space.HBM else 2
        for topo, sfx, cut in specs:
            nm = f"{op.role.value}_{sp.lower()}{sfx}"
            io = _ioc(op, ins, outs, sp, cut, tmap.tagged_vids)
            res.append(_mk(nm, op, io, tuple(st), sram, (0.0, 2.0), (min(rows, 64), 1), (nm, topo)))
    is_sfu = op.role in (OpRole.NORM, OpRole.ACT)
    sub_u = laws.ve(m, psl if is_sfu else math.ceil(psl * eb), sub=True, sfu=is_sfu, tu_cmds=1)
    if op.role == OpRole.NORM:
        sub_u += (
            laws.custom_broadcast(m, max(64, psl * 2), ring_size=64) * 0.25 * m.sub_switch_slowdown
            + m.sync_us
        )
    for topo, sfx, cut in specs:
        snm = f"{op.role.value}_sub_dm{sfx}"
        io = _ioc(op, ins, outs, Space.DM, cut, tmap.tagged_vids)
        res.append(
            _mk(
                snm,
                op,
                io,
                (Step("ve_sub", Engine.SUB, sub_u, (), ip),),
                2,
                (0.0, 2.0),
                (min(rows, 64), 1),
                (snm, topo),
            )
        )
    if fusable:
        f_mu = (
            max(0.05, 0.5 * psl / (1000.0 * m.main_values_ns))
            if op.role == OpRole.QUANT
            else max(0.1, mu - m.tu_start_us)
        )
        for topo, sfx, cut in specs:
            fnm = f"{op.role.value}_fused_dm{sfx}"
            io = _ioc(op, ins, outs, Space.DM, cut, tmap.tagged_vids)
            res.append(
                _mk(
                    fnm,
                    op,
                    io,
                    (Step("ve_fused", Engine.MAIN, f_mu, (), ip),),
                    1,
                    (0.0, 2.0),
                    (min(rows, 64), 1),
                    (fnm, topo),
                )
            )
    if eff_c >= 2 and not tmodes and not has_coll:
        sp_cut = (AxisCut("Rows", eff_c, "chip"),)
        sp_io = (
            tuple(make_tpl(t, Space.DM, sp_cut) for t in ins),
            tuple(make_tpl(t, Space.DM, sp_cut) for t in outs)
            or (make_tpl(None, Space.DM, sp_cut),),
        )
        psl_sp = max(1, math.ceil(psl / eff_c))
        mu_sp = laws.ve(m, psl_sp, tu_cmds=1) + (
            laws.custom_broadcast(m, max(64, psl_sp * 2), ring_size=64) * 0.25 + m.sync_us
            if op.role == OpRole.NORM
            else 0.0
        )
        sp_nm = f"{op.role.value}_sp_dm"
        res.append(
            _mk(
                sp_nm,
                op,
                sp_io,
                (Step("ve_sp", Engine.MAIN, mu_sp, (), ip),),
                2,
                (0.0, 2.0),
                (min(rows, 64), 1),
                (sp_nm, "sp"),
            )
        )
        if fusable:
            f_sp = (
                max(0.05, 0.5 * psl_sp / (1000.0 * m.main_values_ns))
                if op.role == OpRole.QUANT
                else max(0.1, mu_sp - m.tu_start_us)
            )
            fsp_nm = f"{op.role.value}_sp_fused_dm"
            res.append(
                _mk(
                    fsp_nm,
                    op,
                    sp_io,
                    (Step("ve_sp_fused", Engine.MAIN, f_sp, (), ip),),
                    1,
                    (0.0, 2.0),
                    (min(rows, 64), 1),
                    (fsp_nm, "sp"),
                )
            )
    return tuple(res)
