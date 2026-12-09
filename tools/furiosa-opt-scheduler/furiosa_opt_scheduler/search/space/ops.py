"""Unified op cut population: contractions, GDN decode, attention, VE, TDMA, and collectives."""

from __future__ import annotations

import math
from typing import NamedTuple

from ...ir.program import AxisCut, Engine, Op, OpRole, Program, Space, SsaError, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .attend import attend_candidates
from .contraction import contraction_candidates
from .cuts import (
    CutCandidate,
    DominanceWitness,
    Step,
    infer_rows,
    make_candidate,
    make_tpl,
    prune_dominated,
)
from .fusion import build_io_cuts, detect_fusable_ops, infer_gdn_geom, ve_norm_candidates
from .loop_fusion import add_loop_fused_candidates
from .topology import TopoMap, detect_moe_topologies


class DomainPack(NamedTuple):
    pruned: dict[str, tuple[CutCandidate, ...]]
    raw: dict[str, tuple[CutCandidate, ...]]
    witnesses: tuple[DominanceWitness, ...]


class DomainWithWitnesses(NamedTuple):
    pruned: dict[str, tuple[CutCandidate, ...]]
    witnesses: tuple[DominanceWitness, ...]


def select_state_tensor(ins: list[TensorSpec | None]) -> TensorSpec | None:
    valid = [t for t in ins if t is not None]
    if not valid:
        return None
    ranked = [
        t
        for t in valid
        if len(t.axes) >= 4
        or "state" in t.name.lower()
        or (len(t.axes) == 3 and ("V" in t.axes or "Heads" in t.axes))
    ]
    return max(ranked or valid, key=lambda t: (len(t.axes) >= 4, t.nbytes))


def gdn_candidates(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip = tuple(range(len(op.inputs)))
    st_t = select_state_tensor(ins)
    rows = infer_rows(outs[0] if outs else st_t)
    g = infer_gdn_geom(st_t, rows)
    if g.state_bytes <= 1_048_576:
        u = laws.wy_chunk_recurrence(m, rows, heads=g.heads, head_dim=g.head_dim)
        io = build_io_cuts(op, ins, outs, Space.DM)
        st = (Step("wy_chunk", Engine.MAIN, u, (), ip),)
        return (
            make_candidate(
                "wy_chunk_dm", op, io.in_cuts, io.out_cuts, st, 4, 32.0, 8.0, min(rows, 64)
            ),
        )
    ic = tuple(make_tpl(t, Space.HBM if t is st_t else Space.DM) for t in ins)
    oc = tuple(
        make_tpl(
            t,
            Space.HBM
            if (t is not None and t.space == Space.HBM and t.nbytes >= g.state_bytes)
            else Space.DM,
        )
        for t in outs
    ) or (make_tpl(None, Space.DM),)
    fp32 = st_t is not None and st_t.dtype in ("f32", "fp32")
    g_us = laws.gather(m, g.state_bytes, rows * g.heads)
    s_us = laws.store(m, g.state_bytes, 256, active_slices=m.slices_per_chip)
    res = []
    for mode, tr in (
        ("tile16", min(rows, 16)),
        ("tile32", min(rows, 32)),
        ("fullpair", min(rows, 64)),
    ):
        w = max(1, math.ceil(rows / max(1, tr)))
        c = laws.gdn_decode_step(
            m, g.state_bytes, rows, heads=g.heads, head_dim=g.head_dim, waves=w, fp32=fp32
        )
        if w >= 2:
            b_wave = math.ceil(g.state_bytes / w)
            b_body = max(0, g.state_bytes * 2 - 2 * b_wave)
            st = (
                Step("state_gather_pro", Engine.DMA, g_us / w, (), ip, 0, b_wave),
                Step(
                    "state_dma_body", Engine.DMA, (g_us + s_us) * (w - 1) / w, (0,), ip, 0, b_body
                ),
                Step("gdn_rec", Engine.MAIN, c.main_us, (0,), ip),
                Step("state_store_tail", Engine.DMA, s_us / w, (1, 2), ip, 0, b_wave),
            )
        else:
            st = (
                Step("state_gather", Engine.DMA, g_us, (), ip, 0, g.state_bytes),
                Step("gdn_rec", Engine.MAIN, c.main_us, (0,), ip),
                Step("state_store", Engine.DMA, s_us, (1,), ip, 0, g.state_bytes),
            )
        res.append(
            make_candidate(
                f"gdn_decode_{mode}_b2", op, ic, oc, st, 8, 32.0, 8.0, tr, 2, f"gdn_{mode}_b2"
            )
        )
    return tuple(res)


def pcie_candidates(
    op: Op, prog: Program, m: Machine, eff_c: int, tmap: TopoMap
) -> tuple[CutCandidate, ...]:
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip, pay = tuple(range(len(op.inputs))), max((t.nbytes for t in (*ins, *outs) if t), default=0)
    ot, tms = (outs[0] if outs else None), tmap.op_modes.get(op.name)
    comm = 4 if tms else (ot.comm_chips if (ot and ot.comm_chips is not None) else eff_c)
    ck = str(op.attrs.get("collective", ""))
    if tms:
        specs: list[tuple[str, str, AxisCut | None]] = [(t.name, t.tag, t.cut) for t in tms]
    elif comm >= 4:
        specs = [("2xTP2", "2xtp2", None), ("TP4", "tp4", None), ("EP4", "ep4", None)]
    else:
        specs = [("2xTP2", "pair", None)]
    res = []
    for topo, tag, cut in specs:
        for sp in (Space.HBM, Space.DM):
            hbm = sp == Space.HBM
            if not tms and ck in ("reduce_scatter", "all_gather") and comm >= 2:
                inn = min(comm, m.pair_chips)
                us = laws.chip_reduce(m, pay, inn, max(1, comm // inn), scatter=True)
            elif comm >= 4:
                us = laws.collective_topology_us(m, pay, topo, to_hbm=hbm)  # type: ignore[arg-type]
            else:
                us = laws.pcie_pair(m, pay) if hbm else laws.pcie_p2p(m, pay, to_hbm=False)
            cn = f"pcie_{tag}_{sp.lower()}"
            io = build_io_cuts(op, ins, outs, sp, cut, tmap.tagged_vids)
            st = (Step(cn, Engine.COLLECTIVE, us, (), ip, pay),)
            res.append(
                make_candidate(cn, op, io.in_cuts, io.out_cuts, st, 1, 0.0, 0.0, 64, 1, cn, topo)
            )
    return tuple(res)


def misc_candidates(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip, nb = tuple(range(len(op.inputs))), max((t.nbytes for t in (*ins, *outs) if t), default=4096)
    if op.role == OpRole.MULTICAST:
        io = build_io_cuts(op, ins, outs, Space.DM)
        us = laws.tdma(m, max(64, math.ceil(nb / m.slices_per_chip)), run_bytes=64)
        return (
            make_candidate(
                "multicast_tdma",
                op,
                io.in_cuts,
                io.out_cuts,
                (Step("tdma", Engine.DMA, us, (), ip),),
            ),
        )
    if op.role == OpRole.GATHER:
        us = laws.gather(m, nb) if nb > 0 else m.gather_start_us
        ic = tuple(make_tpl(t, Space.HBM) for t in ins)
        out_g = []
        for sp in (Space.HBM, Space.DM):
            oc = build_io_cuts(op, ins, outs, sp).out_cuts
            st = (Step(f"gather_{sp.lower()}", Engine.DMA, us, (), ip, 0, nb),)
            out_g.append(
                make_candidate(f"gather_{sp.lower()}", op, ic, oc, st, 1 if sp == Space.HBM else 2)
            )
        return tuple(out_g)
    eng, us = (Engine.SYNC, m.sync_us) if op.role == OpRole.SYNC else (Engine.MAIN, m.tu_start_us)
    io = build_io_cuts(op, ins, outs, Space.DM)
    out = [
        make_candidate(
            f"{op.role.value}_dm",
            op,
            io.in_cuts,
            io.out_cuts,
            (Step(op.role.value, eng, us, (), ip),),
            1,
        )
    ]
    if op.role == OpRole.OTHER:
        psl = max(1, math.ceil(nb / m.slices_per_chip))
        st = (Step(f"{op.role.value}_sub", Engine.SUB, laws.ve(m, psl, sub=True), (), ip),)
        out.append(make_candidate(f"{op.role.value}_sub_dm", op, io.in_cuts, io.out_cuts, st, 1))
    return tuple(out)


def populate_all(program: Program, machine: Machine, *, chips: int | None = None) -> DomainPack:
    if program.is_rlir_unshaped():
        raise SsaError("rlir lacks logical contraction shapes; pass --visa/--ssa or estimate/bound")
    eff_c = chips if chips is not None else max(1, machine.chips, program.chips_hint)
    ops = program.all_ops()
    has_c, tmap = any(op.role == OpRole.PCIE for op in ops), detect_moe_topologies(program, eff_c)
    f = detect_fusable_ops(program)
    f_ops, raw_l, t = f.norms | f.quants, {}, program.tensors
    ve_r = {OpRole.VE, OpRole.NORM, OpRole.ACT, OpRole.ADD, OpRole.QUANT}
    for op in ops:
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
                has_explicit_collectives=has_c,
                topo_modes=tmap.op_modes.get(op.name, ()),
                tagged_vids=tmap.tagged_vids,
            )
        elif op.role == OpRole.WY:
            raw = gdn_candidates(op, program, machine)
        elif op.role == OpRole.ATTEND:
            raw = attend_candidates(op, program, machine)
        elif op.role == OpRole.PCIE:
            raw = pcie_candidates(op, program, machine, eff_c, tmap)
        elif op.role in ve_r:
            raw = ve_norm_candidates(
                op, program, machine, tmap, eff_c=eff_c, has_coll=has_c, fusable=op.name in f_ops
            )
        else:
            raw = misc_candidates(op, program, machine)
        raw_l[op.name] = list(raw)
    add_loop_fused_candidates(program, raw_l, machine)
    pruned, raw_m, wits = {}, {}, []
    p_cache: dict[object, tuple[tuple[int, ...], tuple[tuple[str, str, tuple[int, ...]], ...]]] = {}
    for op in ops:
        rt = tuple(raw_l[op.name])
        sig = tuple(
            (c.name, c.boundary_key(), c.steps, c.output_steps, c.sram_pages, c.trf_kib, c.vrf_kib)
            for c in rt
        )
        if sig in p_cache:
            k_ix, w_tpl = p_cache[sig]
            kept = tuple(rt[i] for i in k_ix)
            w_op = [DominanceWitness(op.name, ls, wn, sm) for ls, wn, sm in w_tpl]
        else:
            res = prune_dominated(rt)
            by_nm = {c.name: i for i, c in enumerate(rt)}
            p_cache[sig] = (
                tuple(by_nm[c.name] for c in res.kept),
                tuple((w.loser, w.winner, w.step_map) for w in res.witnesses),
            )
            kept, w_op = res.kept, list(res.witnesses)
        if not kept:
            raise SsaError(f"zero legal cut candidates generated for op {op.name!r}")
        raw_m[op.name], pruned[op.name] = rt, kept
        wits.extend(w_op)
    return DomainPack(pruned, raw_m, tuple(wits))


def populate_with_witnesses(
    program: Program, machine: Machine, *, chips: int | None = None
) -> DomainWithWitnesses:
    p = populate_all(program, machine, chips=chips)
    return DomainWithWitnesses(p.pruned, p.witnesses)


def populate_candidates(
    program: Program, machine: Machine, *, chips: int | None = None
) -> dict[str, tuple[CutCandidate, ...]]:
    return populate_all(program, machine, chips=chips).pruned
