"""Unified op cut population: contractions, GDN decode, attention, VE, TDMA, and collectives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import NamedTuple

from ...ir.program import Engine, Op, OpRole, Program, Space, SsaError, dtype_bytes
from ...machine import laws
from ...machine.routing_laws import contiguous_dma_us
from ...machine.spec import Machine
from .active_modes import multicast_candidates, unaligned_store_candidates, ve_div_candidates
from .attend import attend_candidates
from .attend_shared import wave_pad_attend, wave_pad_gather
from .collective import pcie_candidates
from .contraction import contraction_candidates
from .conv_modes import conv1d_modes
from .cuts import CutCandidate, DominanceWitness, Step, make_candidate, make_tpl, prune_dominated
from .dma_modes import dma_hw_modes, gather_hw_modes
from .fusion import (
    build_io_cuts,
    detect_fusable_ops,
    detect_lowrank_ops,
    hypermix_candidate,
    ve_norm_candidates,
)
from .loop_fusion import add_loop_fused_candidates
from .loop_mapping import add_loop_mapping_candidates
from .loop_steps import select_weight_spec
from .moe_leaves import moe_leaf_cands
from .recurrent import gdn_candidates as gdn_candidates
from .topology import detect_moe_topologies, sp_local
from .transfer_modes import other_candidates


class DomainPack(NamedTuple):
    pruned: dict[str, tuple[CutCandidate, ...]]
    raw: dict[str, tuple[CutCandidate, ...]]
    witnesses: tuple[DominanceWitness, ...]


class PopulateCacheEntry(NamedTuple):
    program: Program
    pack: DomainPack


POPULATE_CACHE: dict[object, PopulateCacheEntry] = {}


def misc_candidates(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip, nb = tuple(range(len(op.inputs))), max((t.nbytes for t in (*ins, *outs) if t), default=4096)
    if op.role == OpRole.MULTICAST:
        return tuple(multicast_candidates(op, ins, outs, ip, nb, m))
    if op.role == OpRole.GATHER:
        if op.op_type == "dmascatter":
            upd_b = (
                int(op.attrs["transfer_nbytes"])
                if "transfer_nbytes" in op.attrs
                else (ins[0].nbytes if (ins and ins[0]) else 0)
            )
            if (
                rmw := unaligned_store_candidates(
                    op, ins, outs, ip, upd_b, m, prefix="scatter", scatter_layout=True
                )
            ) is not None:
                return tuple(rmw)
            us = laws.store(m, upd_b, 256, active_slices=512) if upd_b > 0 else m.store_launch_us
            st = (Step("dma_scatter", Engine.DMA, us, (), ip, 0, upd_b),)
            oc = build_io_cuts(op, ins, outs, Space.HBM).out_cuts
            return tuple(
                make_candidate(
                    f"scatter_{sp.lower()}",
                    op,
                    (make_tpl(ins[0], sp), *(make_tpl(t, Space.HBM) for t in ins[1:]))
                    if ins
                    else (),
                    oc,
                    st,
                    1,
                )
                for sp in (Space.DM, Space.HBM)
            )
        if op.op_type == "dma" or bool(op.attrs.get("contiguous_dma")):
            tb = int(op.attrs["transfer_nbytes"]) if "transfer_nbytes" in op.attrs else nb
            in_sp = (
                ins[0].space if (ins and ins[0] and ins[0].space != Space.UNKNOWN) else Space.HBM
            )
            if (hw := dma_hw_modes(op, ins, outs, ip, tb, m)) is not None:
                return tuple(hw)
            if in_sp == Space.DM and (
                rmw := unaligned_store_candidates(
                    op, ins, outs, ip, tb, m, prefix="dma", scatter_layout=False
                )
            ):
                return tuple(rmw)
            us = contiguous_dma_us(m, tb) if tb > 0 else m.store_launch_us
            isps = (in_sp,) if in_sp == Space.HBM else (in_sp, Space.HBM)
            st = (Step("dma_contig", Engine.DMA, us, (), ip, 0, tb),)
            return tuple(
                make_candidate(
                    f"dma_{isp.lower()}_{osp.lower()}",
                    op,
                    build_io_cuts(op, ins, outs, isp).in_cuts,
                    build_io_cuts(op, ins, outs, osp).out_cuts,
                    st,
                    1 if osp == Space.HBM else 2,
                )
                for isp in isps
                for osp in (Space.HBM, Space.DM)
            )
        out_b = outs[0].nbytes if (outs and outs[0]) else nb
        if op.op_type == "dmagather":
            out_b = int(op.attrs["transfer_nbytes"]) if "transfer_nbytes" in op.attrs else out_b
        gb = out_b if op.op_type == "dmagather" else nb
        if ghw := wave_pad_gather(op, prog, m) or gather_hw_modes(op, ins, outs, ip, gb, m):
            return tuple(ghw)
        us = (laws.gather(m, gb) + m.gather_issuer_hold_us) if gb > 0 else m.gather_start_us
        ic = tuple(make_tpl(t, Space.HBM) for t in ins)
        out_g = []
        for sp in (Space.HBM, Space.DM):
            oc = build_io_cuts(op, ins, outs, sp).out_cuts
            st_u = (
                laws.store(m, out_b, 256, active_slices=512)
                if (sp == Space.HBM and out_b > 0)
                else 0.0
            )
            st = (
                (
                    Step("gather_hbm", Engine.DMA, us, (), ip, 0, gb),
                    Step("gather_store", Engine.DMA, st_u, (0,), (), 0, out_b),
                )
                if st_u > 0.0
                else (Step(f"gather_{sp.lower()}", Engine.DMA, us, (), ip, 0, gb),)
            )
            out_g.append(
                make_candidate(f"gather_{sp.lower()}", op, ic, oc, st, 1 if sp == Space.HBM else 2)
            )
        return tuple(out_g)
    return tuple(other_candidates(op, ins, outs, ip, nb, m))


def populate_raw(
    program: Program,
    machine: Machine,
    *,
    chips: int | None = None,
    target_by_op: Mapping[str, frozenset[str]] | None = None,
    only_ops: frozenset[str] | None = None,
) -> dict[str, list[CutCandidate]]:
    if program.is_rlir_unshaped():
        raise SsaError("rlir lacks logical contraction shapes; pass --visa/--ssa or estimate/bound")
    eff_c = chips if chips is not None else max(1, machine.chips, program.chips_hint)
    ops = program.all_ops()
    has_c, tmap = any(op.role == OpRole.PCIE for op in ops), detect_moe_topologies(program, eff_c)
    f, lowrank = detect_fusable_ops(program), detect_lowrank_ops(program)
    f_ops, raw_l, t = f.norms | f.quants, {}, program.tensors
    ve_r = {OpRole.VE, OpRole.NORM, OpRole.ACT, OpRole.ADD, OpRole.QUANT}
    for op in ops:
        if only_ops is not None and op.name not in only_ops:
            continue
        op_c = 1 if sp_local(op) else eff_c
        if ml := moe_leaf_cands(op, program, machine, eff_c):
            raw = ml
        elif cv := conv1d_modes(op, program, machine):
            raw = cv
        elif op.role == OpRole.PROJ and op.shape is not None:
            in_ts = [t.get(v) for v in op.inputs]
            a_t, w_t = (in_ts[0] if in_ts else None), select_weight_spec(in_ts)
            o_t = t.get(op.outputs[0]) if op.outputs else None
            if op.op_type == "tu" and not (op.shape.k == 1 == op.shape.n and op.shape.groups > 1):
                g, m_r, k_d, n_d = op.shape.groups, op.shape.m, op.shape.k, op.shape.n
                if a_t and a_t.nbytes > (ab := max(1, int(g * m_r * k_d * dtype_bytes(a_t.dtype)))):
                    a_t = replace(a_t, nbytes=ab)
                if o_t and o_t.nbytes > (ob := max(1, int(g * m_r * n_d * dtype_bytes(o_t.dtype)))):
                    o_t = replace(o_t, nbytes=ob)
            tnames = target_by_op.get(op.name, frozenset()) if target_by_op is not None else None
            exp_c = has_c or (program.source_kind == "visa" and op.shape.sharded)
            raw = contraction_candidates(
                op,
                op.shape,
                machine,
                a_ts=a_t,
                w_ts=w_t,
                o_ts=o_t,
                chips=op_c,
                has_explicit_collectives=exp_c,
                topo_modes=tmap.op_modes.get(op.name, ()),
                tagged_vids=tmap.tagged_vids,
                in_specs=in_ts,
                target_names=tnames,
            )
        elif op.role == OpRole.WY:
            raw = gdn_candidates(op, program, machine)
        elif op.role == OpRole.ATTEND:
            raw = tuple(wave_pad_attend(op, program, machine)) or attend_candidates(
                op, program, machine
            )
        elif op.role == OpRole.PCIE:
            raw = pcie_candidates(op, program, machine, eff_c, tmap)
        elif op.role in ve_r:
            raw = ve_div_candidates(op, program, machine) or ve_norm_candidates(
                op, program, machine, tmap, eff_c=op_c, has_coll=has_c, fusable=op.name in f_ops
            )
        else:
            raw = misc_candidates(op, program, machine)
        raw_l[op.name] = list(raw)
        if op.name in lowrank and (hm := hypermix_candidate(op, program, machine)) is not None:
            raw_l[op.name].append(hm)
    if only_ops is None:
        add_loop_fused_candidates(program, raw_l, machine)
        add_loop_mapping_candidates(program, raw_l, machine)
    return raw_l


def populate_all(program: Program, machine: Machine, *, chips: int | None = None) -> DomainPack:
    eff_c = chips if chips is not None else max(1, machine.chips, program.chips_hint)
    ckey = (id(program), machine, eff_c)
    if (hit := POPULATE_CACHE.get(ckey)) is not None and hit.program is program:
        return hit.pack
    raw_l = populate_raw(program, machine, chips=chips)
    ops = program.all_ops()
    pruned, raw_m, wits = {}, {}, []
    p_cache: dict[object, tuple[tuple[int, ...], tuple[tuple[str, str, tuple[int, ...]], ...]]] = {}
    for op in ops:
        rt = tuple(raw_l[op.name])
        sig = tuple(
            (
                c.name,
                c.boundary_key(),
                c.steps,
                c.output_steps,
                c.sram_pages,
                c.trf_kib,
                c.vrf_kib,
                c.code_bytes,
            )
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
    pack = DomainPack(pruned, raw_m, tuple(wits))
    if len(POPULATE_CACHE) > 16:
        POPULATE_CACHE.clear()
    POPULATE_CACHE[ckey] = PopulateCacheEntry(program, pack)
    return pack


def populate_candidates(
    program: Program, machine: Machine, *, chips: int | None = None
) -> dict[str, tuple[CutCandidate, ...]]:
    return populate_all(program, machine, chips=chips).pruned
