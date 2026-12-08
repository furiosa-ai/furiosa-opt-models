"""Non-contraction op cut generators: GDN decode, attention, VE, TDMA, and collectives."""

from __future__ import annotations

import math

from ...ir import program as pr
from ...ir.program import Engine, Op, OpRole, Program, ShapeTemplate, Space, SsaError, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .contraction import contraction_candidates
from .cuts import CutCandidate, DominanceWitness, Step, prune_dominated


def _tpl(ts: TensorSpec | None, sp: Space) -> ShapeTemplate:
    if ts is None:
        return ShapeTemplate(sp, "bf16", (), (), 512, 256)
    nb = ts.nbytes if ts.nbytes > 0 else None
    return ShapeTemplate(sp, ts.dtype, tuple(ts.axes.items()), (), 512, 256, nbytes_override=nb)


def _io(
    op: Op, prog: Program
) -> tuple[list[TensorSpec | None], list[TensorSpec | None], tuple[int, ...]]:
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    return ins, outs, tuple(range(len(op.inputs)))


def _ioc(
    ins: list[TensorSpec | None], outs: list[TensorSpec | None], sp: Space
) -> tuple[tuple[ShapeTemplate, ...], tuple[ShapeTemplate, ...]]:
    ic = tuple(_tpl(t, sp) for t in ins)
    oc = tuple(_tpl(t, sp) for t in outs) or (_tpl(None, sp),)
    return ic, oc


def _mk(
    name: str,
    op: Op,
    io: tuple[tuple[ShapeTemplate, ...], tuple[ShapeTemplate, ...]],
    steps: tuple[Step, ...],
    sram: int = 2,
    regs: tuple[float, float] = (0.0, 0.0),
    tile: tuple[int, int] = (64, 1),
    tags: tuple[str, str] = ("", ""),
) -> CutCandidate:
    oi = max(0, len(steps) - 1)
    out_s = tuple(oi for _ in io[1])
    pk, tp = tags
    return CutCandidate(
        name,
        op.name,
        io[0],
        io[1],
        steps,
        out_s,
        sram,
        regs[0],
        regs[1],
        tile[0],
        tile[1],
        pk or name,
        tp,
    )


def _rows(ts: TensorSpec | None) -> int:
    if ts is None or not ts.axes:
        return 64
    for k in ("Rows", "B", "M", "D0"):
        if k in ts.axes:
            return max(1, ts.axes[k])
    return max(1, next(iter(ts.axes.values())))


def _gdn(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
    st_t = max(ins, key=lambda t: t.nbytes if t else 0, default=None)
    rows = _rows(outs[0] if outs else st_t)
    heads = (st_t.axes.get("V") or st_t.axes.get("Heads") or 12) if st_t else 12
    st_b = st_t.nbytes if (st_t and st_t.nbytes > 0) else rows * heads * 128 * 128 * 4
    if st_b <= 1_048_576:
        us = laws.wy_chunk_recurrence(m, rows, heads=heads, head_dim=128)
        st = (Step("wy_chunk", Engine.MAIN, us, (), ip),)
        return (
            _mk(
                "wy_chunk_dm", op, _ioc(ins, outs, Space.DM), st, 4, (32.0, 8.0), (min(rows, 64), 1)
            ),
        )
    ic = tuple(_tpl(t, Space.HBM if t is st_t else Space.DM) for t in ins)
    oc = tuple(_tpl(t, Space.DM) for t in outs) or (_tpl(None, Space.DM),)
    res: list[CutCandidate] = []
    for mode, tr in (("tile32", min(rows, 32)), ("fullpair", min(rows, 64))):
        w = max(1, math.ceil(rows / tr))
        du, mu = laws.gdn_decode_step(m, st_b, rows, heads=heads, waves=w)
        st = (
            Step("state_dma", Engine.DMA, du, (), ip, hbm_bytes=st_b * 2),
            Step("gdn_rec", Engine.MAIN, mu, (0,), ip),
        )
        nm = f"gdn_decode_{mode}_b2"
        res.append(_mk(nm, op, (ic, oc), st, 8, (32.0, 8.0), (tr, 2), (f"gdn_{mode}_b2", "")))
    return tuple(res)


def _attend(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
    o_t = outs[0] if outs else None
    rows = _rows(o_t or (ins[0] if ins else None))
    kv_b = sum(t.nbytes for t in ins if t and t.space == Space.HBM)
    ops_c = o_t.macs if (o_t and o_t.macs > 0) else max(1, rows * 4096 * 512)
    rest = o_t.restore_elems if o_t else 0
    ic = tuple(_tpl(t, Space.HBM if (t and t.space == Space.HBM) else Space.DM) for t in ins)
    res: list[CutCandidate] = []
    for tr in (32, 64):
        w = max(1, math.ceil(rows / tr))
        du = laws.gather(m, kv_b, rows, trusted=True) if kv_b > 0 else 0.0
        mu = laws.mac(m, ops_c, fp8=bool(o_t and o_t.fp8), tu_cmds=w) + laws.fp4_restore(m, rest)
        for sp in (Space.DM, Space.HBM):
            st = [Step("kv_gather", Engine.DMA, du, (), ip, hbm_bytes=kv_b)] if du > 0 else []
            st.append(Step("attend_tu", Engine.MAIN, mu, (0,) if st else (), ip))
            if sp == Space.HBM and o_t and o_t.nbytes > 0:
                su = laws.store(m, o_t.nbytes, 256, active_slices=512)
                st.append(
                    Step("attend_store", Engine.DMA, su, (len(st) - 1,), (), hbm_bytes=o_t.nbytes)
                )
            oc = tuple(_tpl(t, sp) for t in outs) or (_tpl(None, sp),)
            tile = (min(rows, tr), 2 if w > 1 else 1)
            res.append(
                _mk(f"attend_t{tr}_{sp.lower()}", op, (ic, oc), tuple(st), 4, (32.0, 8.0), tile)
            )
    return tuple(res)


def _pcie(op: Op, prog: Program, m: Machine, eff_c: int) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
    pay_b = max((t.nbytes for t in (*ins, *outs) if t), default=0)
    o_t = outs[0] if outs else None
    comm = o_t.comm_chips if (o_t and o_t.comm_chips is not None) else eff_c
    modes = (
        (("2xTP2", "2xtp2"), ("TP4", "tp4"), ("EP4", "ep4")) if comm >= 4 else (("2xTP2", "pair"),)
    )
    res: list[CutCandidate] = []
    for topo, tag in modes:
        for sp in (Space.HBM, Space.DM):
            hbm = sp == Space.HBM
            if comm >= 4:
                us = laws.collective_topology_us(m, pay_b, topo, to_hbm=hbm)  # type: ignore[arg-type]
            else:
                us = laws.pcie_pair(m, pay_b) if hbm else laws.pcie_p2p(m, pay_b, to_hbm=False)
            cn = f"pcie_{tag}_{sp.lower()}"
            st = (Step(cn, Engine.COLLECTIVE, us, (), ip, pcie_bytes=pay_b),)
            res.append(_mk(cn, op, _ioc(ins, outs, sp), st, 1, (0.0, 0.0), (64, 1), (cn, topo)))
    return tuple(res)


def _ve_norm(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
    o_t = outs[0] if outs else (ins[0] if ins else None)
    eb = pr.dtype_bytes(o_t.dtype) if o_t else 2.0
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=4096)
    psl = max(1, math.ceil(nb / (m.slices_per_chip * max(0.5, eb))))
    mu = laws.ve(m, psl, tu_cmds=1)
    if op.role == OpRole.NORM:
        mu += laws.custom_broadcast(m, max(64, psl * 2), ring_size=64) * 0.25 + m.sync_us
    rows = _rows(o_t)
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
        nm = f"{op.role.value}_{sp.lower()}"
        res.append(
            _mk(
                nm,
                op,
                _ioc(ins, outs, sp),
                tuple(st),
                1 if sp == Space.HBM else 2,
                (0.0, 2.0),
                (min(rows, 64), 1),
            )
        )
    return tuple(res)


def _misc(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=4096)
    if op.role == OpRole.MULTICAST:
        us = laws.tdma(m, max(64, math.ceil(nb / m.slices_per_chip)), run_bytes=64)
        st = (Step("tdma", Engine.DMA, us, (), ip),)
        return (_mk("multicast_tdma", op, _ioc(ins, outs, Space.DM), st),)
    if op.role == OpRole.GATHER:
        us = laws.gather(m, nb) if nb > 0 else m.gather_start_us
        ic = tuple(_tpl(t, Space.HBM) for t in ins)
        res = []
        for sp in (Space.HBM, Space.DM):
            nm = f"gather_{sp.lower()}"
            st = (Step(nm, Engine.DMA, us, (), ip, hbm_bytes=nb),)
            res.append(_mk(nm, op, (ic, _ioc(ins, outs, sp)[1]), st, 1 if sp == Space.HBM else 2))
        return tuple(res)
    eng, us = (Engine.SYNC, m.sync_us) if op.role == OpRole.SYNC else (Engine.MAIN, m.tu_start_us)
    st = (Step(op.role.value, eng, us, (), ip),)
    return (_mk(f"{op.role.value}_dm", op, _ioc(ins, outs, Space.DM), st, 1),)


def populate_all(
    program: Program, machine: Machine, *, chips: int | None = None
) -> tuple[
    dict[str, tuple[CutCandidate, ...]],
    dict[str, tuple[CutCandidate, ...]],
    tuple[DominanceWitness, ...],
]:
    """Return (pruned_domains, raw_domains, dominance_witnesses) for every op."""
    if program.is_rlir_unshaped():
        raise SsaError("rlir lacks logical contraction shapes; pass --visa/--ssa or estimate/bound")
    eff_c = chips if chips is not None else max(1, machine.chips, program.chips_hint)
    ops = program.all_ops()
    has_coll = any(op.role == OpRole.PCIE for op in ops)
    pruned: dict[str, tuple[CutCandidate, ...]] = {}
    raw_map: dict[str, tuple[CutCandidate, ...]] = {}
    witnesses: list[DominanceWitness] = []
    ve_r = {OpRole.VE, OpRole.NORM, OpRole.ACT, OpRole.ADD, OpRole.QUANT}
    for op in ops:
        t = program.tensors
        if op.role == OpRole.PROJ and op.shape is not None:
            a_t = t.get(op.inputs[0]) if op.inputs else None
            w_t = t.get(op.inputs[1]) if len(op.inputs) > 1 else None
            o_t = t.get(op.outputs[0]) if op.outputs else None
            raw = contraction_candidates(
                op,
                op.shape,
                machine,
                a_ts=a_t,
                w_ts=w_t,
                o_ts=o_t,
                chips=eff_c,
                has_explicit_collectives=has_coll,
            )
        elif op.role == OpRole.WY:
            raw = _gdn(op, program, machine)
        elif op.role == OpRole.ATTEND:
            raw = _attend(op, program, machine)
        elif op.role == OpRole.PCIE:
            raw = _pcie(op, program, machine, eff_c)
        else:
            raw = _ve_norm(op, program, machine) if op.role in ve_r else _misc(op, program, machine)
        kept, wits = prune_dominated(raw)
        if not kept:
            raise SsaError(f"zero legal cut candidates generated for op {op.name!r}")
        raw_map[op.name] = raw
        pruned[op.name] = kept
        witnesses.extend(wits)
    return pruned, raw_map, tuple(witnesses)


def populate_with_witnesses(
    program: Program, machine: Machine, *, chips: int | None = None
) -> tuple[dict[str, tuple[CutCandidate, ...]], tuple[DominanceWitness, ...]]:
    pruned, _, wits = populate_all(program, machine, chips=chips)
    return pruned, wits


def populate_candidates(
    program: Program, machine: Machine, *, chips: int | None = None
) -> dict[str, tuple[CutCandidate, ...]]:
    return populate_all(program, machine, chips=chips)[0]
