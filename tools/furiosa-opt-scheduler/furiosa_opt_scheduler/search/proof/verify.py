"""Independent TCB certificate verifier (ZERO solver imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir.dag import DagPoset
from ...ir.program import Engine, Program
from ...machine.spec import Machine
from ..space.cuts import CutCandidate, check_pointwise_dominance
from . import cert as ct
from .bound import compute_timeline_lb
from .dual import LB_TOL, DualCheck, engine_dual_sum, verify_cp_dual, verify_leaf_cover
from .replay import check_duplicate_names, replay_program_primal
from .verify_bounds import verify_leaves_tcb, verify_regions_tcb

__all__ = ["DualCheck", "verify_certificate", "verify_cp_dual", "verify_leaf_cover"]


def verify_certificate(
    program: Program,
    cert: ct.ProofCertificate | ct.HierarchicalCertificate,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    raw_domains: Mapping[str, Sequence[CutCandidate]] | None = None,
) -> ct.Verdict:
    reasons = check_duplicate_names(domains)
    if cert.domain_bounded:
        reasons.append("certificate rejected: domain_bounded=True")
    by_op = {op: {c.name: c for c in cs} for op, cs in (raw_domains or domains).items()}
    for w in cert.dominance_witnesses:
        wc, lc = by_op.get(w.op_name, {}).get(w.winner), by_op.get(w.op_name, {}).get(w.loser)
        if wc is None or lc is None or check_pointwise_dominance(wc, lc, w.step_map) is None:
            reasons.append(f"invalid dominance witness {w.winner} <= {w.loser} on {w.op_name}")
    if cert.order_mode == "fixed" and cert.op_order is not None:
        if cert.op_order != tuple(dict.fromkeys(o.name for o in program.all_ops())):
            reasons.append("fixed order_mode certificate cannot reorder op_order")

    out = replay_program_primal(
        program,
        cert.chosen,
        domains,
        machine,
        op_order=cert.op_order,
        edge_bridges=cert.edge_bridges,
    )
    reasons.extend(out.errors)
    ub = out.timeline.makespan_us if out.timeline is not None else float("inf")
    if out.timeline is not None and abs(ub - cert.upper_bound_us) > max(1e-3, 1e-4 * ub):
        reasons.append(f"primal UB mismatch: cert={cert.upper_bound_us:.4f} vs replay={ub:.4f}")
    if out.timeline is not None and cert.active_lower_bound_us > ub + max(
        1e-3, 1e-4 * max(1.0, ub)
    ):
        reasons.append(f"active LB {cert.active_lower_bound_us:.4f} > primal UB {ub:.4f}")

    vlb = 0.0
    if isinstance(cert, ct.ProofCertificate):
        ops = program.all_ops()
        dag, op_map = DagPoset.from_ops(ops), {o.name: o for o in ops}
        internal = {v for o in ops for v in o.outputs}
        ext_c: dict[int, int] = {}
        for o in ops:
            for v in set(o.inputs) - internal:
                ext_c[v] = ext_c.get(v, 0) + 1
        ek = {(e.src_op, e.src_port, e.dst_op, e.dst_port) for e in dag.edges}
        for dp in cert.dual_proofs:
            if dp.mode == "cp":
                chk = verify_cp_dual(dp, op_map, domains, program, machine, ek, internal)
            elif dp.mode in ("Main", "DMA", "Collective"):
                pots = {(u, v): mp for u, v, mp in dp.potentials}
                tot, err = engine_dual_sum(
                    Engine(dp.mode),
                    program,
                    ops,
                    domains,
                    machine,
                    dag.edges,
                    internal,
                    ext_c,
                    pots,
                )
                ok = not err and tot + LB_TOL >= dp.claimed_lb_us
                msg = err or (
                    "" if ok else f"dual {dp.mode} claimed {dp.claimed_lb_us:.4f} > {tot:.4f}"
                )
                chk = DualCheck(ok, tot, msg)
            elif dp.mode in ("timeline", "timeline_fixed"):
                if cert.order_mode == "dag" and dp.mode == "timeline_fixed":
                    chk = DualCheck(False, 0.0, "dag certificate cannot use fixed timeline dual")
                else:
                    md = (
                        "fixed"
                        if (dp.mode == "timeline_fixed" or cert.order_mode == "fixed")
                        else "dag"
                    )
                    tlb = compute_timeline_lb(program, domains, machine, order_mode=md)
                    ok = tlb + LB_TOL >= dp.claimed_lb_us
                    chk = DualCheck(
                        ok, tlb, "" if ok else f"timeline dual {dp.claimed_lb_us:.4f} > {tlb:.4f}"
                    )
            else:
                chk = DualCheck(False, 0.0, f"unsupported dual mode: {dp.mode!r}")
            vlb = max(vlb, chk.lower_bound_us) if chk.ok else vlb
            if not chk.ok:
                reasons.append(chk.message)
        lchk = verify_leaves_tcb(
            program,
            ops,
            cert,
            domains,
            machine,
            vlb,
            out.timeline is not None and not out.errors,
        )
        if not lchk.ok:
            reasons.append(lchk.message)
        else:
            vlb = max(vlb, lchk.lower_bound_us)
        if cert.lower_bound_us > vlb + max(1e-3, 1e-4 * max(1.0, vlb)):
            reasons.append(f"claimed LB {cert.lower_bound_us:.4f} > verified LB {vlb:.4f}")
    else:
        reasons.extend(verify_regions_tcb(program, cert, domains, machine))
        vlb = compute_timeline_lb(program, domains, machine, order_mode=cert.order_mode)
        if cert.lower_bound_us > vlb + max(1e-3, 1e-4 * max(1.0, vlb)):
            reasons.append(f"hierarchical LB {cert.lower_bound_us:.4f} > outer LB {vlb:.4f}")

    lb = cert.lower_bound_us
    if reasons:
        return ct.Verdict(ct.VerdictStatus.INVALID, False, lb, ub, float("inf"), tuple(reasons))
    if lb > ub + LB_TOL:
        return ct.Verdict(
            ct.VerdictStatus.CONTRADICTION, False, lb, ub, ub / max(1e-9, lb), ("L > U",)
        )
    gap = ub / lb if lb > 1e-12 else (float("inf") if ub > 1e-12 else 1.0)
    st = (
        ct.VerdictStatus.PROVEN_OPTIMAL
        if abs(ub - lb) <= max(LB_TOL, LB_TOL * max(1.0, ub))
        else ct.VerdictStatus.VALID_GAP
    )
    return ct.Verdict(st, True, lb, ub, gap)
