"""Independent TCB leaf-bound and hierarchical region verification (ZERO solver imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from ...ir import program as pr
from ...ir.dag import DagPoset
from ...ir.program import Engine, Program
from ...machine.spec import Machine
from ..space.cuts import CutCandidate
from . import cert as ct
from .bound import compute_timeline_lb
from .dual import LB_TOL, DualCheck, compute_engine_lbs, multi_engine_dual_sum, verify_leaf_cover
from .replay import replay_program_primal


class AstRegion(NamedTuple):
    kind: str
    trips: int
    active_arm: int | None
    fops: Sequence[pr.Op]
    sub: Program


def extract_ast_regions(program: Program) -> list[AstRegion]:
    """Independently derive expected top-level AST regions inside TCB."""
    out: list[AstRegion] = []
    top_ops: list[pr.Op] = []
    meta = (program.tensors, program.counts, program.source_kind, program.chips_hint)

    def push(
        rname: str,
        kind: str,
        cnt: int,
        arm: int | None,
        nodes: Sequence[pr.Node],
        ins: Sequence[int],
        outs: Sequence[int],
    ) -> None:
        if fops := pr.collect_ops(nodes):
            sub = Program(rname, tuple(ins), tuple(outs), tuple(fops), *meta)
            out.append(AstRegion(kind, cnt, arm, fops, sub))

    def flush(tag: int) -> None:
        if top_ops:
            push(
                f"{program.name}.seq_{tag}",
                "seq",
                1,
                None,
                top_ops,
                top_ops[0].inputs,
                top_ops[-1].outputs,
            )
            top_ops.clear()

    for idx, node in enumerate(program.nodes):
        if isinstance(node, pr.Op):
            top_ops.append(node)
            continue
        flush(idx)
        if isinstance(node, pr.Fold):
            cnt = 0 if node.dynamic_bound else node.count
            if any(not isinstance(b, pr.Op) for b in node.body):
                if fops := pr.collect_ops(node.body):
                    sub = Program(node.name, node.carry_in, node.carry_out, node.body, *meta)
                    out.append(AstRegion("fold", cnt, None, fops, sub))
            else:
                push(node.name, "fold", cnt, None, node.body, node.carry_in, node.carry_out)
        elif isinstance(node, pr.Branch):
            arms = node.arms
            if node.active_arm is not None:
                ai, cnt = node.active_arm, 1
            else:
                act_i = [i for i, a in enumerate(arms) if a.active] or [0]
                non_e = [i for i in act_i if pr.collect_ops(arms[i].body)]
                ai = max(act_i, key=lambda i: len(pr.collect_ops(arms[i].body)))
                cnt = 1 if (bool(node.attrs.get("non_empty")) and len(non_e) == 1) else 0
            arm_n = arms[ai]
            push(f"{node.name}.{arm_n.name}", "branch", cnt, ai, arm_n.body, (), arm_n.outputs)
        elif isinstance(node, pr.Window):
            wb = (*node.prologue, *node.body, *node.epilogue)
            push(node.name, "window", 1, None, wb, (), node.outputs)
    flush(len(program.nodes))
    return out


def verify_leaves_tcb(
    program: Program,
    ops: Sequence[pr.Op],
    cert: ct.ProofCertificate,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    base_vlb: float,
    primal_ok: bool,
) -> DualCheck:
    """Independently verify leaf cover and every leaf's claimed LB/infeasibility via TCB."""
    if cov := verify_leaf_cover(
        cert.leaves, [o.name for o in ops], domains, cert.lower_bound_us, LB_TOL
    ):
        return DualCheck(False, base_vlb, cov)
    if not cert.leaves:
        return DualCheck(True, base_vlb, "")
    cand_map = {op: {c.name: c for c in cs} for op, cs in domains.items()}
    dag = DagPoset.from_ops(ops)
    internal = {v for o in ops for v in o.outputs}
    ext_c: dict[int, int] = {}
    for o in ops:
        for v in set(o.inputs) - internal:
            ext_c[v] = ext_c.get(v, 0) + 1
    engs = (Engine.MAIN, Engine.DMA, Engine.COLLECTIVE)
    leaf_lbs: list[float] = []
    for lf in cert.leaves:
        if not lf.prefix:
            if lf.status == "infeasible":
                if primal_ok:
                    return DualCheck(False, base_vlb, "forged infeasible root leaf")
                continue
            root_lb = base_vlb
            if lf.lb_us > root_lb + max(1e-3, 1e-4 * max(1.0, root_lb)):
                tlb = compute_timeline_lb(program, domains, machine, order_mode=cert.order_mode)
                elbs, err_e = multi_engine_dual_sum(
                    engs, program, ops, domains, machine, dag.edges, internal, ext_c
                )
                root_lb = max(root_lb, tlb, *(elbs if not err_e else ()))
            if lf.lb_us > root_lb + max(1e-3, 1e-4 * max(1.0, root_lb)):
                return DualCheck(
                    False, base_vlb, f"leaf () claimed lb {lf.lb_us:.4f} > TCB lb {root_lb:.4f}"
                )
            leaf_lbs.append(min(lf.lb_us, root_lb))
            continue
        fixed = dict(lf.prefix)
        sub_d = {op: ([cand_map[op][fixed[op]]] if op in fixed else domains[op]) for op in domains}
        if len(lf.prefix) == len(ops):
            sub_out = replay_program_primal(program, fixed, domains, machine)
            is_inf = sub_out.timeline is None or bool(sub_out.errors)
            if lf.status == "infeasible":
                if not is_inf:
                    return DualCheck(False, base_vlb, f"forged infeasible leaf {lf.prefix}")
                continue
            if is_inf or sub_out.timeline is None:
                continue
            if cert.order_mode == "fixed":
                derived = sub_out.timeline.makespan_us
            else:
                elbs, err_e = multi_engine_dual_sum(
                    engs, program, ops, sub_d, machine, dag.edges, internal, ext_c
                )
                tlb_sub = compute_timeline_lb(program, sub_d, machine, order_mode=cert.order_mode)
                derived = max(tlb_sub, *(elbs if not err_e else ()))
            if lf.lb_us > derived + max(1e-3, 1e-4 * max(1.0, derived)):
                return DualCheck(
                    False,
                    base_vlb,
                    f"leaf {lf.prefix} claimed lb {lf.lb_us:.4f} > TCB lb {derived:.4f}",
                )
            leaf_lbs.append(min(lf.lb_us, derived))
            continue
        elbs, err_e = multi_engine_dual_sum(
            engs, program, ops, sub_d, machine, dag.edges, internal, ext_c
        )
        if lf.status == "infeasible":
            if not err_e:
                return DualCheck(False, base_vlb, f"unproven infeasible leaf {lf.prefix}")
            continue
        tlb_sub = compute_timeline_lb(program, sub_d, machine, order_mode=cert.order_mode)
        derived = max(tlb_sub, *(elbs if not err_e else ()))
        if lf.lb_us > derived + max(1e-3, 1e-4 * max(1.0, derived)):
            return DualCheck(
                False,
                base_vlb,
                f"leaf {lf.prefix} claimed lb {lf.lb_us:.4f} > TCB lb {derived:.4f}",
            )
        leaf_lbs.append(min(lf.lb_us, derived))
    return DualCheck(True, max(base_vlb, min(leaf_lbs)) if leaf_lbs else base_vlb, "")


def region_engine_lbs(
    sub: Program,
    fops: Sequence[pr.Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
) -> dict[str, float] | None:
    if not sub.has_hierarchy():
        sub_d = {o.name: domains[o.name] for o in fops if o.name in domains}
        if len(sub_d) != len(fops):
            return None
        return compute_engine_lbs(sub, fops, sub_d, machine)
    tot = {e.value: 0.0 for e in (Engine.MAIN, Engine.DMA, Engine.COLLECTIVE)}
    for child in extract_ast_regions(sub):
        c_elbs = region_engine_lbs(child.sub, child.fops, domains, machine)
        if c_elbs is None:
            return None
        for k in tot:
            tot[k] += c_elbs.get(k, 0.0) * child.trips
    return tot


def verify_regions_tcb(
    program: Program,
    cert: ct.HierarchicalCertificate,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
) -> list[str]:
    """Validate hierarchical region metadata and per-region engine LBs against the AST."""
    errs: list[str] = []
    expected = extract_ast_regions(program)
    if len(cert.regions) != len(expected):
        return [
            f"hierarchical region count mismatch: cert={len(cert.regions)} vs ast={len(expected)}"
        ]
    for reg, exp in zip(cert.regions, expected, strict=True):
        if reg.region_name != exp.sub.name:
            errs.append(
                f"hierarchical region name mismatch: "
                f"cert={reg.region_name!r} vs ast={exp.sub.name!r}"
            )
            continue
        if reg.kind != exp.kind or reg.count < 0 or reg.count > exp.trips:
            errs.append(
                f"hierarchical region {reg.region_name!r} mismatch: "
                f"({reg.kind}, {reg.count}) vs expected ({exp.kind}, <= {exp.trips})"
            )
            continue
        if exp.active_arm is not None and reg.active_arm != exp.active_arm:
            errs.append(
                f"hierarchical region {reg.region_name!r} active_arm "
                f"{reg.active_arm} != {exp.active_arm}"
            )
        exp_elbs = region_engine_lbs(exp.sub, exp.fops, domains, machine)
        if exp_elbs is None:
            errs.append(f"hierarchical region {reg.region_name!r} missing op domains")
            continue
        for eng_k, claimed_v in reg.cert.engine_lbs.items():
            ref_v = exp_elbs.get(eng_k, 0.0)
            if claimed_v > ref_v + max(1e-3, 1e-4 * max(1.0, ref_v)):
                errs.append(
                    f"region {reg.region_name!r} forged {eng_k} LB {claimed_v:.4f} > {ref_v:.4f}"
                )
    return errs
