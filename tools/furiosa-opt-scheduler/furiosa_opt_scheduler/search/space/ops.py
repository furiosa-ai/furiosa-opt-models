"""Non-contraction op cut generators: GDN decode, attention, VE, TDMA, and collectives."""

from __future__ import annotations

import math

from ...ir import program as pr
from ...ir.program import (
    AxisCut,
    Engine,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    SsaError,
    TensorSpec,
)
from ...machine import laws
from ...machine.spec import Machine
from .attend import attend_candidates
from .contraction import contraction_candidates
from .cuts import CutCandidate, DominanceWitness, Step, prune_dominated
from .layout import infer_rows, make_candidate as _mk, make_tpl
from .topology import TopoMap, detect_moe_topologies


def _io(
    op: Op, prog: Program
) -> tuple[list[TensorSpec | None], list[TensorSpec | None], tuple[int, ...]]:
    return (
        [prog.tensors.get(v) for v in op.inputs],
        [prog.tensors.get(v) for v in op.outputs],
        tuple(range(len(op.inputs))),
    )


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


def _gdn(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
    st_t = max(ins, key=lambda t: t.nbytes if t else 0, default=None)
    rows = infer_rows(outs[0] if outs else st_t)
    heads = (st_t.axes.get("V") or st_t.axes.get("Heads") or 12) if st_t else 12
    st_b = st_t.nbytes if (st_t and st_t.nbytes > 0) else rows * heads * 128 * 128 * 4
    if st_b <= 1_048_576:
        st = (
            Step("wy_chunk", Engine.MAIN, laws.wy_chunk_recurrence(m, rows, heads=heads), (), ip),
        )
        io = _ioc(op, ins, outs, Space.DM)
        return (_mk("wy_chunk_dm", op, io, st, 4, (32.0, 8.0), (min(rows, 64), 1)),)
    ic = tuple(make_tpl(t, Space.HBM if t is st_t else Space.DM) for t in ins)
    oc = tuple(make_tpl(t, Space.DM) for t in outs) or (make_tpl(None, Space.DM),)
    res: list[CutCandidate] = []
    for mode, tr in (("tile32", min(rows, 32)), ("fullpair", min(rows, 64))):
        du, mu = laws.gdn_decode_step(
            m, st_b, rows, heads=heads, waves=max(1, math.ceil(rows / tr))
        )
        st = (
            Step("state_dma", Engine.DMA, du, (), ip, hbm_bytes=st_b * 2),
            Step("gdn_rec", Engine.MAIN, mu, (0,), ip),
        )
        res.append(
            _mk(
                f"gdn_decode_{mode}_b2",
                op,
                (ic, oc),
                st,
                8,
                (32.0, 8.0),
                (tr, 2),
                (f"gdn_{mode}_b2", ""),
            )
        )
    return tuple(res)


def _pcie(op: Op, prog: Program, m: Machine, eff_c: int, tmap: TopoMap) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
    pay_b = max((t.nbytes for t in (*ins, *outs) if t), default=0)
    o_t = outs[0] if outs else None
    tmodes = tmap.op_modes.get(op.name)
    comm = 4 if tmodes else (o_t.comm_chips if (o_t and o_t.comm_chips is not None) else eff_c)
    specs: list[tuple[str, str, AxisCut | None]] = (
        [(tm.name, tm.tag, tm.cut) for tm in tmodes]
        if tmodes
        else (
            [("2xTP2", "2xtp2", None), ("TP4", "tp4", None), ("EP4", "ep4", None)]
            if comm >= 4
            else [("2xTP2", "pair", None)]
        )
    )
    res: list[CutCandidate] = []
    for topo, tag, cut in specs:
        for sp in (Space.HBM, Space.DM):
            hbm = sp == Space.HBM
            if comm >= 4:
                us = laws.collective_topology_us(m, pay_b, topo, to_hbm=hbm)  # type: ignore[arg-type]
            else:
                us = laws.pcie_pair(m, pay_b) if hbm else laws.pcie_p2p(m, pay_b, to_hbm=False)
            cn = f"pcie_{tag}_{sp.lower()}"
            io = _ioc(op, ins, outs, sp, cut, tmap.tagged_vids)
            st = (Step(cn, Engine.COLLECTIVE, us, (), ip, pcie_bytes=pay_b),)
            res.append(_mk(cn, op, io, st, 1, (0.0, 0.0), (64, 1), (cn, topo)))
    return tuple(res)


def _ve_norm(op: Op, prog: Program, m: Machine, tmap: TopoMap) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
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
    return tuple(res)


def _misc(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs, ip = _io(op, prog)
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=4096)
    if op.role == OpRole.MULTICAST:
        us = laws.tdma(m, max(64, math.ceil(nb / m.slices_per_chip)), run_bytes=64)
        return (
            _mk(
                "multicast_tdma",
                op,
                _ioc(op, ins, outs, Space.DM),
                (Step("tdma", Engine.DMA, us, (), ip),),
            ),
        )
    if op.role == OpRole.GATHER:
        us = laws.gather(m, nb) if nb > 0 else m.gather_start_us
        ic = tuple(make_tpl(t, Space.HBM) for t in ins)
        return tuple(
            _mk(
                f"gather_{sp.lower()}",
                op,
                (ic, _ioc(op, ins, outs, sp)[1]),
                (Step(f"gather_{sp.lower()}", Engine.DMA, us, (), ip, hbm_bytes=nb),),
                1 if sp == Space.HBM else 2,
            )
            for sp in (Space.HBM, Space.DM)
        )
    eng, us = (Engine.SYNC, m.sync_us) if op.role == OpRole.SYNC else (Engine.MAIN, m.tu_start_us)
    return (
        _mk(
            f"{op.role.value}_dm",
            op,
            _ioc(op, ins, outs, Space.DM),
            (Step(op.role.value, eng, us, (), ip),),
            1,
        ),
    )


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
    tmap = detect_moe_topologies(program, eff_c)
    pruned: dict[str, tuple[CutCandidate, ...]] = {}
    raw_map: dict[str, tuple[CutCandidate, ...]] = {}
    witnesses: list[DominanceWitness] = []
    ve_r = {OpRole.VE, OpRole.NORM, OpRole.ACT, OpRole.ADD, OpRole.QUANT}
    for op in ops:
        t = program.tensors
        if op.role == OpRole.PROJ and op.shape is not None:
            raw = contraction_candidates(
                op,
                op.shape,
                machine,
                a_ts=t.get(op.inputs[0]) if op.inputs else None,
                w_ts=t.get(op.inputs[1]) if len(op.inputs) > 1 else None,
                o_ts=t.get(op.outputs[0]) if op.outputs else None,
                chips=eff_c,
                has_explicit_collectives=has_coll,
                topo_modes=tmap.op_modes.get(op.name, ()),
                tagged_vids=tmap.tagged_vids,
            )
        elif op.role == OpRole.WY:
            raw = _gdn(op, program, machine)
        elif op.role == OpRole.ATTEND:
            raw = attend_candidates(op, program, machine)
        elif op.role == OpRole.PCIE:
            raw = _pcie(op, program, machine, eff_c, tmap)
        else:
            raw = (
                _ve_norm(op, program, machine, tmap)
                if op.role in ve_r
                else _misc(op, program, machine)
            )
        kept, wits = prune_dominated(raw)
        if not kept:
            raise SsaError(f"zero legal cut candidates generated for op {op.name!r}")
        raw_map[op.name], pruned[op.name] = raw, kept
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
