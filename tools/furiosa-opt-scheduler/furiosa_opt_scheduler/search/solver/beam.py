"""Per-topology forward concrete beam search for tight legal primal seeds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir.program import Op, Program, ShapeTemplate
from ...machine.spec import Machine
from ..proof.timeline_state import (
    ENG_IDX,
    BridgeSteps,
    CutKey,
    StepSpec,
    compile_bridge,
    run_bridge,
)
from ..space import bridge as br
from ..space.cuts import CutCandidate

_BeamItem = tuple[
    tuple[float, ...],
    dict[int, tuple[float, ShapeTemplate]],
    dict[tuple[int, CutKey], float],
    dict[str, str],
]
_CandGroup = tuple[
    tuple[CutKey, ...],
    tuple[CutKey, ...],
    str,
    tuple[ShapeTemplate, ...],
    tuple[ShapeTemplate, ...],
    tuple[int, ...],
    list[tuple[str, tuple[StepSpec, ...], tuple[int, ...]]],
]


def _compile_op_groups(
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    topo: str,
) -> dict[str, list[_CandGroup]]:
    out: dict[str, list[_CandGroup]] = {}
    for op in ops:
        cs = [
            c
            for c in domains[op.name]
            if (not topo or c.topology in ("", "repl", topo))
            and c.trf_kib <= machine.trf_total_kib + 1e-6
            and c.vrf_kib <= machine.vrf_kib + 1e-6
            and c.sram_pages <= machine.sram_pages
        ]
        if not cs:
            cs = list(domains[op.name])
        grps: dict[tuple[tuple[CutKey, ...], tuple[CutKey, ...], str], _CandGroup] = {}
        for c in cs:
            in_k = tuple(ic.canonical_key() for ic in c.in_cuts)
            out_k = tuple(oc.canonical_key() for oc in c.out_cuts)
            gk = (in_k, out_k, c.topology)
            st = tuple(
                (
                    ENG_IDX[s.engine],
                    max(0.0, s.us),
                    tuple(d for d in s.deps if 0 <= d < si),
                    s.input_ports if s.input_ports else (() if s.deps else (0,)),
                )
                for si, s in enumerate(c.steps)
            )
            if gk not in grps:
                pg = tuple(br.tensor_sram_pages(oc, machine) for oc in c.out_cuts)
                grps[gk] = (in_k, out_k, c.topology, c.in_cuts, c.out_cuts, pg, [])
            grps[gk][6].append((c.name, st, c.output_steps))
        for g in grps.values():
            ms = g[6]
            if len(ms) > 4:
                picks = [
                    min(ms, key=lambda m: (sum(s[1] for s in m[1]), m[0])),
                    min(ms, key=lambda m: (sum(s[1] for s in m[1] if s[0] == 0), m[0])),
                    min(ms, key=lambda m: (sum(s[1] for s in m[1] if s[0] == 1), m[0])),
                    min(ms, key=lambda m: (sum(s[1] for s in m[1] if s[0] == 2), m[0])),
                ]
                seen_n: set[str] = set()
                ms[:] = [x for x in picks if not (x[0] in seen_n or seen_n.add(x[0]))]
        out[op.name] = list(grps.values())
    return out


def _beam_for_topo(
    program: Program,
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    topo: str,
    carry_limits: Mapping[int, int],
    width: int,
) -> list[dict[str, str]]:
    internal = {v for o in ops for v in o.outputs}
    groups = _compile_op_groups(ops, domains, machine, topo)
    br_cache: dict[tuple[CutKey, CutKey], BridgeSteps | None] = {}
    beam: list[_BeamItem] = [((0.0, 0.0, 0.0, 0.0, 0.0), {}, {}, {})]

    for op in ops:
        op_carry = [
            (oi, carry_limits[ov]) for oi, ov in enumerate(op.outputs) if ov in carry_limits
        ]
        out_pos = {ov: oi for oi, ov in enumerate(op.outputs)}
        ein_c: dict[tuple[CutKey, ...], dict[tuple[int, CutKey], BridgeSteps] | None] = {}
        eout_c: dict[tuple[CutKey, ...], tuple[tuple[int, BridgeSteps], ...] | None] = {}
        nxt: dict[tuple[tuple[CutKey, ...], str, int], tuple[tuple[float, float], _BeamItem]] = {}

        for t_in, r_in, l_in, ch_in in beam:
            for in_k, out_k, gtopo, in_c, out_c, out_pg, members in groups[op.name]:
                if op_carry and any(oi < len(out_pg) and out_pg[oi] > lim for oi, lim in op_carry):
                    continue
                if in_k not in ein_c:
                    ein = br.dedup_external_input_bridges(
                        op, in_c, internal, program.tensors, machine
                    )
                    ein_c[in_k] = (
                        None
                        if ein is None
                        else {(v, in_k[p]): compile_bridge(b.steps) for p, v, b in ein}
                    )
                if out_k not in eout_c:
                    eout = br.dedup_external_output_bridges(
                        op, out_c, program.outputs, program.tensors, machine
                    )
                    eout_c[out_k] = (
                        None
                        if eout is None
                        else tuple((out_pos[v], compile_bridge(b.steps)) for _, v, b in eout)
                    )
                ein_m, eout_m = ein_c[in_k], eout_c[out_k]
                if ein_m is None or eout_m is None:
                    continue

                base_t, p_ready, cur_l, ok = list(t_in), {}, dict(l_in), True
                for p, vid in enumerate(op.inputs):
                    if p >= len(in_c):
                        continue
                    dst, dk = in_c[p], in_k[p]
                    if vid in r_in:
                        rt, sc = r_in[vid]
                        ck = (sc.canonical_key(), dk)
                        if ck not in br_cache:
                            bc = br.price_bridge(sc, dst, machine)
                            br_cache[ck] = None if bc is None else compile_bridge(bc.steps)
                        bsteps = br_cache[ck]
                        if bsteps is None:
                            ok = False
                            break
                        p_ready[p] = run_bridge(base_t, rt, bsteps) if bsteps else rt
                    else:
                        ek = (vid, dk)
                        if ek in cur_l:
                            p_ready[p] = cur_l[ek]
                        elif ek in ein_m:
                            cur_l[ek] = p_ready[p] = run_bridge(base_t, 0.0, ein_m[ek])
                if not ok:
                    continue

                for cname, st_comp, out_steps in members:
                    cur_t, s_ends = list(base_t), []
                    for ei, us, deps, ports in st_comp:
                        rd = cur_t[ei]
                        for d in deps:
                            if s_ends[d] > rd:
                                rd = s_ends[d]
                        for p in ports:
                            pr = p_ready.get(p)
                            if pr is not None and pr > rd:
                                rd = pr
                        cur_t[ei] = rd + us
                        s_ends.append(cur_t[ei])
                    for oi, bsteps in eout_m:
                        run_bridge(cur_t, s_ends[out_steps[oi]] if st_comp else 0.0, bsteps)
                    kb = (out_k, gtopo, int(round(cur_t[1])))
                    score = (max(cur_t), sum(cur_t))
                    prev = nxt.get(kb)
                    if prev is None or score < prev[0]:
                        cur_r = dict(r_in)
                        for oi, ov in enumerate(op.outputs):
                            if oi < len(out_c):
                                rt = s_ends[out_steps[oi]] if st_comp else 0.0
                                cur_r[ov] = (rt, out_c[oi])
                        nxt[kb] = (score, (tuple(cur_t), cur_r, cur_l, {**ch_in, op.name: cname}))

        if not nxt:
            return []
        beam = [item for _, item in sorted(nxt.values(), key=lambda x: x[0])[:width]]

    return [ch for _, _, _, ch in beam[:4]]


def beam_seeds(
    program: Program,
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    carry_limits: Mapping[int, int] | None = None,
    width: int = 24,
    op_order: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Generate legal concrete schedule seeds across all present chip topologies."""
    if not ops:
        return []
    if op_order is not None:
        rank = {nm: i for i, nm in enumerate(op_order)}
        ops = sorted(ops, key=lambda o: rank.get(o.name, 10**9))
    clim = carry_limits or {}
    topos = sorted(
        {c.topology for o in ops for c in domains[o.name] if c.topology in ("TP4", "2xTP2", "EP4")}
    ) or [""]
    seeds: list[dict[str, str]] = []
    for topo in topos:
        seeds.extend(_beam_for_topo(program, ops, domains, machine, topo, clim, width))
    return seeds
