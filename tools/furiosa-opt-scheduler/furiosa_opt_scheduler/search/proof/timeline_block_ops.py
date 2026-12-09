"""Helper routines for concurrent-block TCB timeline lower bound (ZERO solver imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir.program import Op, TensorSpec
from ...machine.spec import Machine
from ..space import bridge as br
from .timeline_state import (
    BridgeSteps,
    CutGroup,
    CutKey,
    LoadedMap,
    PortRes,
    ReadyMap,
    compile_bridge,
    eval_internal_port,
)


def precache_block_ext(
    blk: list[int],
    unrolled: Sequence[tuple[Op, str]],
    op_groups: Mapping[str, list[CutGroup]],
    internal: set[int],
    ext_outs: tuple[int, ...],
    u_tensors: Mapping[int, TensorSpec],
    machine: Machine,
) -> tuple[
    list[dict[tuple[CutKey, ...], dict[tuple[int, CutKey], BridgeSteps] | None]],
    list[dict[tuple[CutKey, ...], tuple[tuple[int, BridgeSteps], ...] | None]],
]:
    """Pre-compute external input/output bridges for every op in block blk once."""
    op_ext_in: list[dict[tuple[CutKey, ...], dict[tuple[int, CutKey], BridgeSteps] | None]] = []
    op_ext_out: list[dict[tuple[CutKey, ...], tuple[tuple[int, BridgeSteps], ...] | None]] = []
    for idx in blk:
        op, oname = unrolled[idx]
        out_pos = {ov: oi for oi, ov in enumerate(op.outputs)}
        ec_i: dict[tuple[CutKey, ...], dict[tuple[int, CutKey], BridgeSteps] | None] = {}
        ec_o: dict[tuple[CutKey, ...], tuple[tuple[int, BridgeSteps], ...] | None] = {}
        for g in op_groups.get(oname, ()):
            if g.in_k not in ec_i:
                ein = br.dedup_external_input_bridges(op, g.in_c, internal, u_tensors, machine)
                ec_i[g.in_k] = (
                    None
                    if ein is None
                    else {(v, g.in_k[p]): compile_bridge(b.steps) for p, v, b in ein}
                )
            if g.out_k not in ec_o:
                eout = br.dedup_external_output_bridges(op, g.out_c, ext_outs, u_tensors, machine)
                ec_o[g.out_k] = (
                    None
                    if eout is None
                    else tuple((out_pos[v], compile_bridge(b.steps)) for _, v, b in eout)
                )
        op_ext_in.append(ec_i)
        op_ext_out.append(ec_o)
    return op_ext_in, op_ext_out


def eval_group_inputs(
    op: Op,
    g: CutGroup,
    t_in: tuple[float, ...],
    t_anc: tuple[float, ...],
    r_data: ReadyMap,
    l_in: LoadedMap,
    l_out: LoadedMap,
    ein_m: Mapping[tuple[int, CutKey], BridgeSteps],
    blk_ext_cnt: Mapping[int, int],
    max_idx: int,
    last_use: Mapping[int, int],
    machine: Machine,
    br_cache: dict[tuple[CutKey, CutKey], BridgeSteps | None],
    port_cache: dict[tuple[int, CutKey], PortRes | None],
) -> tuple[dict[int, float], list[float], list[float], list[float]] | None:
    """Compute data-only input ready times and per-engine bridge stats for one CutGroup."""
    p_ready: dict[int, float] = {}
    br_w, br_r, br_end = [0.0] * 5, [float("inf")] * 5, [0.0] * 5
    local_ext: set[tuple[int, CutKey]] = set()
    for p, vid in enumerate(op.inputs):
        if p >= len(g.in_c):
            continue
        dk = g.in_k[p]
        if vid in r_data:
            pk = (p, dk)
            if pk not in port_cache:
                port_cache[pk] = eval_internal_port(
                    r_data[vid], g.in_c[p], dk, t_anc, machine, br_cache
                )
            res = port_cache[pk]
            if res is None:
                return None
            p_ready[p] = res[0]
            eb_w, eb_r, eb_e = res[1], res[2], res[3]
            for e in range(5):
                if eb_w[e] > 0.0:
                    br_w[e] += eb_w[e]
                    if eb_r[e] < br_r[e]:
                        br_r[e] = eb_r[e]
                    if eb_e[e] > br_end[e]:
                        br_end[e] = eb_e[e]
        else:
            ek = (vid, dk)
            if ek in l_in:
                p_ready[p] = l_in[ek]
            elif ek in ein_m:
                uniq_vid = blk_ext_cnt.get(vid, 0) == 1
                t_tmp, dep = list(t_anc if uniq_vid else t_in), 0.0
                uniq = ek not in local_ext and uniq_vid
                for ei, us in ein_m[ek]:
                    rd = t_tmp[ei] if t_tmp[ei] > dep else dep
                    end = rd + us
                    t_tmp[ei] = dep = end
                    if uniq and us > 0.0:
                        br_w[ei] += us
                        if rd < br_r[ei]:
                            br_r[ei] = rd
                        if end > br_end[ei]:
                            br_end[ei] = end
                local_ext.add(ek)
                p_ready[p] = dep
                if last_use.get(vid, -1) > max_idx:
                    l_out[ek] = 0.0
    return p_ready, br_w, br_r, br_end
