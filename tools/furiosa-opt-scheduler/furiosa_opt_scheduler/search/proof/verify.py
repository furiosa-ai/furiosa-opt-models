"""Independent TCB dual, dominance, leaf-cover, and certificate verifier (ZERO solver imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir.program import Engine, Op, Program
from ...machine.spec import Machine
from ..space import bridge as br
from ..space.cuts import CutCandidate, check_pointwise_dominance
from . import cert as ct
from .replay import check_duplicate_names, replay_program_primal
from .timeline_lb import compute_timeline_lb, verify_timeline_dual

_TOL = 1e-4


def _verify_engine_dual(
    dual: ct.DualProof,
    ops: Sequence[Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    program: Program,
    machine: Machine,
    edges: Sequence[tuple[str, int, str, int]],
    internal: set[int],
    ext_c: Mapping[int, int],
) -> tuple[bool, float, str]:
    eng = Engine(dual.mode)
    pots: dict[tuple[str, str], Mapping[str, float]] = {(u, v): m for u, v, m in dual.potentials}
    total = 0.0
    for o in ops:
        best = float("inf")
        for c in domains[o.name]:
            ein = br.dedup_external_input_bridges(o, c.in_cuts, internal, program.tensors, machine)
            eout = br.dedup_external_output_bridges(
                o, c.out_cuts, program.outputs, program.tensors, machine
            )
            if ein is None or eout is None:
                continue
            val = c.engine_us(eng) + sum(
                bc.engine_us(eng) for _, v, bc in ein if ext_c.get(v, 0) == 1
            )
            val += sum(bc.engine_us(eng) for _, _, bc in eout)
            val -= sum(phi.get(c.name, 0.0) for (_, v), phi in pots.items() if v == o.name)
            best = min(best, val)
        if best == float("inf"):
            return False, 0.0, f"dual {dual.mode}: empty domain on {o.name}"
        total += best
    for u, po, v, pi in edges:
        phi, best_e = pots.get((u, v), {}), float("inf")
        for cu in domains[u]:
            if po >= len(cu.out_cuts):
                continue
            for cv in domains[v]:
                if pi < len(cv.in_cuts):
                    bc = br.price_bridge(cu.out_cuts[po], cv.in_cuts[pi], machine)
                    if bc is not None:
                        best_e = min(best_e, bc.engine_us(eng) + phi.get(cv.name, 0.0))
        if best_e == float("inf"):
            return False, 0.0, f"dual {dual.mode}: infeasible edge {u}->{v}"
        total += best_e
    ok = total + _TOL >= dual.claimed_lb_us
    msg = "" if ok else f"dual {dual.mode} claimed {dual.claimed_lb_us:.4f} > {total:.4f}"
    return ok, total, msg


def _verify_cp_dual(
    dual: ct.DualProof,
    op_map: Mapping[str, Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    program: Program,
    machine: Machine,
    edge_set: set[tuple[str, int, str, int]],
    internal: set[int],
) -> tuple[bool, float, str]:
    if not dual.path_ops or len(dual.path_ops) != len(dual.path_ports):
        return False, 0.0, "cp dual missing path_ops/path_ports"
    pots: dict[tuple[str, str], Mapping[str, float]] = {(u, v): m for u, v, m in dual.potentials}
    total, n_p = 0.0, len(dual.path_ops)
    for idx, (oname, (pin, pout)) in enumerate(zip(dual.path_ops, dual.path_ports, strict=True)):
        if oname not in op_map:
            return False, 0.0, f"cp dual unknown op {oname}"
        o, best = op_map[oname], float("inf")
        for c in domains[oname]:
            ein = br.dedup_external_input_bridges(o, c.in_cuts, internal, program.tensors, machine)
            eout = br.dedup_external_output_bridges(
                o, c.out_cuts, program.outputs, program.tensors, machine
            )
            if ein is None or eout is None:
                continue
            if n_p == 1:
                em = {p: bc.cp_us for p, _, bc in ein}
                it = max(
                    (em.get(p, 0.0) + c.tail_delay(p) for p in range(len(o.inputs))), default=0.0
                )
                ot = max((c.source_to_out(p) + bc.cp_us for p, _, bc in eout), default=0.0)
                val = max(c.cp_us(), it, ot)
            elif idx == 0:
                val = max(
                    c.source_to_out(pout),
                    max(
                        (bc.cp_us + c.io_delay(pin, pout) for p, _, bc in ein if p == pin),
                        default=0.0,
                    ),
                )
            elif idx == n_p - 1:
                val = max(
                    c.tail_delay(pin),
                    max((c.io_delay(pin, p) + bc.cp_us for p, _, bc in eout), default=0.0),
                )
            else:
                val = c.io_delay(pin, pout)
            if idx > 0:
                val -= pots.get((dual.path_ops[idx - 1], oname), {}).get(c.name, 0.0)
            best = min(best, val)
        if best == float("inf"):
            return False, 0.0, f"cp dual empty domain on {oname}"
        total += best
    for i in range(n_p - 1):
        u, v = dual.path_ops[i], dual.path_ops[i + 1]
        po, pi = dual.path_ports[i][1], dual.path_ports[i + 1][0]
        if (u, po, v, pi) not in edge_set:
            return False, 0.0, f"cp dual edge {u}:{po}->{v}:{pi} not in DAG"
        phi, best_e = pots.get((u, v), {}), float("inf")
        for cu in domains[u]:
            for cv in domains[v]:
                bc = br.price_bridge(cu.out_cuts[po], cv.in_cuts[pi], machine)
                if bc is not None:
                    best_e = min(best_e, bc.cp_us + phi.get(cv.name, 0.0))
        if best_e == float("inf"):
            return False, 0.0, f"cp dual infeasible edge {u}->{v}"
        total += best_e
    ok = total + _TOL >= dual.claimed_lb_us
    return ok, total, "" if ok else f"cp dual claimed {dual.claimed_lb_us:.4f} > {total:.4f}"


def _verify_leaf_cover(
    leaves: Sequence[ct.LeafRecord],
    op_order: Sequence[str],
    domains: Mapping[str, Sequence[CutCandidate]],
    claimed_lb: float,
) -> tuple[bool, str]:
    if not leaves:
        return True, ""
    dom_names = {op: {c.name for c in domains[op]} for op in op_order}
    trie: dict[tuple[tuple[str, str], ...], ct.LeafRecord] = {}
    children: dict[tuple[tuple[str, str], ...], set[str]] = {}
    for lf in leaves:
        if lf.status != "infeasible" and lf.lb_us + _TOL < claimed_lb:
            return False, f"leaf {lf.prefix} lb {lf.lb_us:.4f} < {claimed_lb:.4f}"
        if lf.prefix in trie:
            return False, f"duplicate B&B leaf {lf.prefix}"
        trie[lf.prefix] = lf
        for k, (op_k, cand_k) in enumerate(lf.prefix):
            if k >= len(op_order) or op_k != op_order[k] or cand_k not in dom_names[op_k]:
                return False, f"invalid B&B branch {(op_k, cand_k)}"
            children.setdefault(lf.prefix[:k], set()).add(cand_k)

    def _cov(pref: tuple[tuple[str, str], ...]) -> bool:
        if pref in trie:
            return True
        if len(pref) >= len(op_order):
            return False
        op_k = op_order[len(pref)]
        kids = dom_names[op_k]
        return children.get(pref, set()) == kids and all(_cov((*pref, (op_k, c))) for c in kids)

    return (True, "") if _cov(()) else (False, "incomplete B&B leaf cover")


def verify_certificate(
    program: Program,
    cert: ct.ProofCertificate | ct.HierarchicalCertificate,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    raw_domains: Mapping[str, Sequence[CutCandidate]] | None = None,
) -> ct.Verdict:
    """Independently check primal legality, dominance witnesses, dual cancellation, and cover."""
    reasons = check_duplicate_names(domains)
    if cert.domain_bounded:
        reasons.append("certificate rejected: domain_bounded=True")
    by_op = {op: {c.name: c for c in cs} for op, cs in (raw_domains or domains).items()}
    for w in cert.dominance_witnesses:
        wc, lc = by_op.get(w.op_name, {}).get(w.winner), by_op.get(w.op_name, {}).get(w.loser)
        if wc is None or lc is None or check_pointwise_dominance(wc, lc, w.step_map) is None:
            reasons.append(f"invalid dominance witness {w.winner} <= {w.loser} on {w.op_name}")
    tl, _, p_errs = replay_program_primal(program, cert.chosen, domains, machine)
    reasons.extend(p_errs)
    ub = tl.makespan_us if tl is not None else float("inf")
    if tl is not None and abs(ub - cert.upper_bound_us) > max(1e-3, 1e-4 * ub):
        reasons.append(f"primal UB mismatch: cert={cert.upper_bound_us:.4f} vs replay={ub:.4f}")

    verified_lb = 0.0
    if isinstance(cert, ct.ProofCertificate):
        ops = program.all_ops()
        op_map = {o.name: o for o in ops}
        prod = {v: (o.name, oi) for o in ops for oi, v in enumerate(o.outputs)}
        internal = set(prod)
        ext_c: dict[int, int] = {}
        for o in ops:
            for v in set(o.inputs) - internal:
                ext_c[v] = ext_c.get(v, 0) + 1
        edges = [
            (prod[v][0], prod[v][1], o.name, pi)
            for o in ops
            for pi, v in enumerate(o.inputs)
            if v in prod
        ]
        e_set = set(edges)
        for dp in cert.dual_proofs:
            if dp.mode == "cp":
                ok, d_lb, msg = _verify_cp_dual(
                    dp, op_map, domains, program, machine, e_set, internal
                )
            elif dp.mode in ("Main", "DMA", "Collective"):
                ok, d_lb, msg = _verify_engine_dual(
                    dp, ops, domains, program, machine, edges, internal, ext_c
                )
            elif dp.mode == "timeline":
                ok, d_lb, msg = verify_timeline_dual(dp, program, domains, machine)
            else:
                ok, d_lb, msg = False, 0.0, f"unsupported dual mode: {dp.mode!r}"
            if ok:
                verified_lb = max(verified_lb, d_lb)
            else:
                reasons.append(msg)
        ok_c, cov_m = _verify_leaf_cover(
            cert.leaves, [o.name for o in ops], domains, cert.lower_bound_us
        )
        if not ok_c:
            reasons.append(cov_m)
        elif cert.leaves:
            f_lbs = [lf.lb_us for lf in cert.leaves if lf.status != "infeasible"]
            verified_lb = max(verified_lb, min(f_lbs) if f_lbs else verified_lb)
        if cert.lower_bound_us > verified_lb + max(1e-3, 1e-4 * max(1.0, verified_lb)):
            reasons.append(f"claimed LB {cert.lower_bound_us:.4f} > verified LB {verified_lb:.4f}")
    else:
        engs = ("Main", "DMA", "Collective")
        verified_lb = max(
            compute_timeline_lb(program, domains, machine),
            *(sum(r.cert.engine_lbs.get(e, 0.0) * r.count for r in cert.regions) for e in engs),
        )
        if cert.lower_bound_us > verified_lb + max(1e-3, 1e-4 * max(1.0, verified_lb)):
            reasons.append(
                f"hierarchical LB {cert.lower_bound_us:.4f} > outer LB {verified_lb:.4f}"
            )

    lb = cert.lower_bound_us
    if reasons:
        return ct.Verdict(ct.VerdictStatus.INVALID, False, lb, ub, float("inf"), tuple(reasons))
    if lb > ub + 1e-4:
        return ct.Verdict(
            ct.VerdictStatus.CONTRADICTION, False, lb, ub, ub / max(1e-9, lb), ("L > U",)
        )
    gap = ub / lb if lb > 1e-12 else 1.0
    opt = abs(ub - lb) <= max(1e-4, 1e-4 * max(1.0, ub))
    st = ct.VerdictStatus.PROVEN_OPTIMAL if opt else ct.VerdictStatus.VALID_GAP
    return ct.Verdict(st, True, lb, ub, gap)
