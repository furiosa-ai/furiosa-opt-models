"""Algebraic dual checkers (engine sum, critical-path potential, and B&B leaf cover)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from ...ir.dag import DagPoset, EdgeSpec
from ...ir.program import Engine, Op, Program, ShapeTemplate
from ...machine.spec import Machine
from ..space import bridge as br, translayout
from ..space.cuts import CutCandidate
from . import cert as ct

LB_TOL = 1e-4
INF = float("inf")


class DualCheck(NamedTuple):
    ok: bool
    lower_bound_us: float
    message: str


def verify_leaf_cover(
    leaves: Sequence[ct.LeafRecord],
    op_order: Sequence[str],
    domains: Mapping[str, Sequence[CutCandidate]],
    claimed_lb: float,
    tol: float = LB_TOL,
) -> str:
    if not leaves:
        return ""
    dom_n = {op: {c.name for c in domains[op]} for op in op_order}
    trie, kids = {}, {}
    for lf in leaves:
        if lf.status != "infeasible" and lf.lb_us + tol < claimed_lb:
            return f"leaf {lf.prefix} lb {lf.lb_us:.4f} < {claimed_lb:.4f}"
        if lf.prefix in trie:
            return f"duplicate B&B leaf {lf.prefix}"
        trie[lf.prefix] = lf
        for k, (ok_op, ck) in enumerate(lf.prefix):
            if k >= len(op_order) or ok_op != op_order[k] or ck not in dom_n[ok_op]:
                return f"invalid B&B branch {(ok_op, ck)}"
            kids.setdefault(lf.prefix[:k], set()).add(ck)

    def covered(pref: tuple[tuple[str, str], ...]) -> bool:
        if pref in trie:
            return True
        if len(pref) >= len(op_order):
            return False
        op_k = op_order[len(pref)]
        return kids.get(pref, set()) == dom_n[op_k] and all(
            covered((*pref, (op_k, c))) for c in dom_n[op_k]
        )

    return "" if covered(()) else "incomplete B&B leaf cover"


def multi_engine_dual_sum(
    engs: tuple[Engine, ...],
    prog: Program,
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    m: Machine,
    edges: Sequence[EdgeSpec],
    internal: set[int],
    ext_c: Mapping[int, int],
    pots: Mapping[tuple[str, str], Mapping[str, float]] = {},
) -> tuple[list[float], str]:
    ne = len(engs)
    tots = [0.0] * ne
    for o in ops:
        bs = [INF] * ne
        in_c: dict[tuple[ShapeTemplate, ...], tuple[float, ...] | None] = {}
        out_c: dict[tuple[ShapeTemplate, ...], tuple[float, ...] | None] = {}
        for c in domains[o.name]:
            if c.in_cuts not in in_c:
                ein = br.dedup_external_input_bridges(o, c.in_cuts, internal, prog.tensors, m)
                in_c[c.in_cuts] = (
                    None
                    if ein is None
                    else tuple(
                        sum(eb.option.engine_us(e) for eb in ein if ext_c.get(eb.vid, 0) == 1)
                        for e in engs
                    )
                )
            if c.out_cuts not in out_c:
                eo = br.dedup_external_output_bridges(o, c.out_cuts, prog.outputs, prog.tensors, m)
                out_c[c.out_cuts] = (
                    None
                    if eo is None
                    else tuple(sum(eb.option.engine_us(e) for eb in eo) for e in engs)
                )
            iv, ov = in_c[c.in_cuts], out_c[c.out_cuts]
            if iv is None or ov is None:
                continue
            pv = (
                sum(phi.get(c.name, 0.0) for (_, vn), phi in pots.items() if vn == o.name)
                if pots
                else 0.0
            )
            for ei, eng in enumerate(engs):
                v = c.engine_us(eng) + iv[ei] + ov[ei] - pv
                if v < bs[ei]:
                    bs[ei] = v
        if bs[0] == INF:
            return [0.0] * ne, f"dual {engs[0].value}: empty domain on {o.name}"
        for ei in range(ne):
            tots[ei] += bs[ei]
    for e in edges:
        phi = pots.get((e.src_op, e.dst_op), {})
        uc = {cu.out_cuts[e.src_port] for cu in domains[e.src_op] if e.src_port < len(cu.out_cuts)}
        vc: dict[ShapeTemplate, float] = {}
        for cv in domains[e.dst_op]:
            if e.dst_port < len(cv.in_cuts):
                ic, pv = cv.in_cuts[e.dst_port], phi.get(cv.name, 0.0)
                if ic not in vc or pv < vc[ic]:
                    vc[ic] = pv
        bs = [INF] * ne
        for u_c in uc:
            for v_c, pv in vc.items():
                for opt in translayout.options(u_c, v_c, m):
                    for ei, eng in enumerate(engs):
                        if (vt := opt.engine_us(eng) + pv) < bs[ei]:
                            bs[ei] = vt
        if bs[0] == INF:
            return [0.0] * ne, f"dual {engs[0].value}: infeasible edge {e.src_op}->{e.dst_op}"
        for ei in range(ne):
            tots[ei] += bs[ei]
    return [max(0.0, t) for t in tots], ""


def engine_dual_sum(
    eng: Engine,
    prog: Program,
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    m: Machine,
    edges: Sequence[EdgeSpec],
    internal: set[int],
    ext_c: Mapping[int, int],
    pots: Mapping[tuple[str, str], Mapping[str, float]] = {},
) -> tuple[float, str]:
    vals, err = multi_engine_dual_sum((eng,), prog, ops, domains, m, edges, internal, ext_c, pots)
    return vals[0], err


def compute_engine_lbs(
    prog: Program, ops: Sequence[Op], domains: Mapping[str, Sequence[CutCandidate]], m: Machine
) -> dict[str, float]:
    dag, internal = DagPoset.from_ops(ops), {v for o in ops for v in o.outputs}
    ec: dict[int, int] = {}
    for o in ops:
        for v in set(o.inputs) - internal:
            ec[v] = ec.get(v, 0) + 1
    engs = (Engine.MAIN, Engine.DMA, Engine.COLLECTIVE)
    vals, _ = multi_engine_dual_sum(engs, prog, ops, domains, m, dag.edges, internal, ec)
    return {e.value: vals[i] for i, e in enumerate(engs)}


def verify_cp_dual(
    dual: ct.DualProof,
    op_map: Mapping[str, Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    prog: Program,
    m: Machine,
    e_keys: set[tuple[str, int, str, int]],
    internal: set[int],
) -> DualCheck:
    if not dual.path_ops or len(dual.path_ops) != len(dual.path_ports):
        return DualCheck(False, 0.0, "cp dual missing path_ops/path_ports")
    pots, total, n_p = {(u, v): mp for u, v, mp in dual.potentials}, 0.0, len(dual.path_ops)
    for idx, (nm, (pin, pout)) in enumerate(zip(dual.path_ops, dual.path_ports, strict=True)):
        if (o := op_map.get(nm)) is None:
            return DualCheck(False, 0.0, f"cp dual unknown op {nm}")
        best = INF
        for c in domains[nm]:
            ein = br.dedup_external_input_bridges(o, c.in_cuts, internal, prog.tensors, m)
            eo = br.dedup_external_output_bridges(o, c.out_cuts, prog.outputs, prog.tensors, m)
            if ein is None or eo is None:
                continue
            if n_p == 1:
                em = {eb.port: eb.option.cp_us for eb in ein}
                it = max(
                    (em.get(p, 0.0) + c.tail_delay(p) for p in range(len(o.inputs))), default=0.0
                )
                ot = max((c.source_to_out(eb.port) + eb.option.cp_us for eb in eo), default=0.0)
                val = max(c.cp_us(), it, ot)
            elif idx == 0:
                iv = max(
                    (eb.option.cp_us + c.io_delay(pin, pout) for eb in ein if eb.port == pin),
                    default=0.0,
                )
                val = max(c.source_to_out(pout), iv)
            elif idx == n_p - 1:
                ov = max((c.io_delay(pin, eb.port) + eb.option.cp_us for eb in eo), default=0.0)
                val = max(c.tail_delay(pin), ov)
            else:
                val = c.io_delay(pin, pout)
            if idx > 0:
                val -= pots.get((dual.path_ops[idx - 1], nm), {}).get(c.name, 0.0)
            best = min(best, val)
        if best == INF:
            return DualCheck(False, 0.0, f"cp dual empty domain on {nm}")
        total += best
    for i in range(n_p - 1):
        u, v = dual.path_ops[i], dual.path_ops[i + 1]
        po, pi = dual.path_ports[i][1], dual.path_ports[i + 1][0]
        if (u, po, v, pi) not in e_keys:
            return DualCheck(False, 0.0, f"cp dual edge {u}:{po}->{v}:{pi} not in DAG")
        phi = pots.get((u, v), {})
        be = min(
            (
                opt.cp_us + phi.get(cv.name, 0.0)
                for cu in domains[u]
                for cv in domains[v]
                for opt in translayout.options(cu.out_cuts[po], cv.in_cuts[pi], m)
            ),
            default=INF,
        )
        if be == INF:
            return DualCheck(False, 0.0, f"cp dual infeasible edge {u}->{v}")
        total += be
    ok = total + LB_TOL >= dual.claimed_lb_us
    return DualCheck(
        ok, total, "" if ok else f"cp dual claimed {dual.claimed_lb_us:.4f} > {total:.4f}"
    )
