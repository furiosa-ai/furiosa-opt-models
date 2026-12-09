"""Non-contraction op cut generators: GDN decode, attention, VE, TDMA, and collectives."""

from __future__ import annotations

import math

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
from .fusion import detect_fusable_ops, infer_gdn_geom, ve_norm_candidates
from .layout import infer_rows, make_candidate as _mk, make_tpl
from .loop_fusion import add_loop_fused_candidates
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
    heads, hdim, st_b = infer_gdn_geom(st_t, rows)
    if st_b <= 1_048_576:
        u = laws.wy_chunk_recurrence(m, rows, heads=heads, head_dim=hdim)
        st = (Step("wy_chunk", Engine.MAIN, u, (), ip),)
        return (
            _mk(
                "wy_chunk_dm",
                op,
                _ioc(op, ins, outs, Space.DM),
                st,
                4,
                (32.0, 8.0),
                (min(rows, 64), 1),
            ),
        )
    ic = tuple(make_tpl(t, Space.HBM if t is st_t else Space.DM) for t in ins)
    oc = tuple(make_tpl(t, Space.DM) for t in outs) or (make_tpl(None, Space.DM),)
    res: list[CutCandidate] = []
    for mode, tr in (("tile32", min(rows, 32)), ("fullpair", min(rows, 64))):
        du, mu = laws.gdn_decode_step(
            m, st_b, rows, heads=heads, head_dim=hdim, waves=max(1, math.ceil(rows / tr))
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
    coll_kind = str(op.attrs.get("collective", ""))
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
            if not tmodes and coll_kind in ("reduce_scatter", "all_gather") and comm >= 2:
                inn = min(comm, m.pair_chips)
                us = laws.chip_reduce(m, pay_b, inn, max(1, comm // inn), scatter=True)
            elif comm >= 4:
                us = laws.collective_topology_us(m, pay_b, topo, to_hbm=hbm)  # type: ignore[arg-type]
            else:
                us = laws.pcie_pair(m, pay_b) if hbm else laws.pcie_p2p(m, pay_b, to_hbm=False)
            cn = f"pcie_{tag}_{sp.lower()}"
            io = _ioc(op, ins, outs, sp, cut, tmap.tagged_vids)
            st = (Step(cn, Engine.COLLECTIVE, us, (), ip, pcie_bytes=pay_b),)
            res.append(_mk(cn, op, io, st, 1, (0.0, 0.0), (64, 1), (cn, topo)))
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
    out = [
        _mk(
            f"{op.role.value}_dm",
            op,
            _ioc(op, ins, outs, Space.DM),
            (Step(op.role.value, eng, us, (), ip),),
            1,
        )
    ]
    if op.role == OpRole.OTHER:
        psl = max(1, math.ceil(nb / m.slices_per_chip))
        out.append(
            _mk(
                f"{op.role.value}_sub_dm",
                op,
                _ioc(op, ins, outs, Space.DM),
                (Step(f"{op.role.value}_sub", Engine.SUB, laws.ve(m, psl, sub=True), (), ip),),
                1,
            )
        )
    return tuple(out)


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
    fused_norms, fused_quants = detect_fusable_ops(program)
    fusable_ops = fused_norms | fused_quants
    raw_lists: dict[str, list[CutCandidate]] = {}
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
                ve_norm_candidates(
                    op,
                    program,
                    machine,
                    tmap,
                    eff_c=eff_c,
                    has_coll=has_coll,
                    fusable=op.name in fusable_ops,
                )
                if op.role in ve_r
                else _misc(op, program, machine)
            )
        raw_lists[op.name] = list(raw)
    add_loop_fused_candidates(program, raw_lists, machine)
    pruned: dict[str, tuple[CutCandidate, ...]] = {}
    raw_map: dict[str, tuple[CutCandidate, ...]] = {}
    witnesses: list[DominanceWitness] = []
    for op in ops:
        raw_t = tuple(raw_lists[op.name])
        kept, wits = prune_dominated(raw_t)
        if not kept:
            raise SsaError(f"zero legal cut candidates generated for op {op.name!r}")
        raw_map[op.name], pruned[op.name] = raw_t, kept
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
