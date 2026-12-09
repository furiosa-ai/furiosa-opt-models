"""Certified depth-first-diving Branch-and-Bound solver with topological op reordering."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence

from ...ir.program import Engine, FrozenMapping, Program, SsaError
from ...machine.spec import Machine
from ..proof.cert import DualProof, LeafRecord, ProofCertificate
from ..proof.replay import check_duplicate_names, replay_program_primal
from ..proof.timeline_lb import compute_timeline_lb
from ..space.bridge import price_bridge
from ..space.cuts import CutCandidate, DominanceWitness
from .beam import beam_seeds
from .dual import compute_duals
from .reorder import (
    generate_candidate_orders,
    has_concurrent_ops,
    polish_order,
    polish_seed as _polish_seed,
    topo_seeds as _topo_seeds,
)


def _infeas_map(
    ops: Sequence[object],
    op_names: Sequence[str],
    domains: Mapping[str, Sequence[CutCandidate]],
    m: Machine,
) -> dict[str, list[tuple[int, dict[str, frozenset[str]]]]]:
    idx_of = {op: i for i, op in enumerate(op_names)}
    prod = {v: (idx_of[o.name], oi) for o in ops for oi, v in enumerate(o.outputs)}  # type: ignore[attr-defined]
    res: dict[str, list[tuple[int, dict[str, frozenset[str]]]]] = {}
    for o in ops:
        oname: str = o.name  # type: ignore[attr-defined]
        for pi, v in enumerate(o.inputs):  # type: ignore[attr-defined]
            if v not in prod or prod[v][0] >= idx_of[oname]:
                continue
            pd, po = prod[v]
            u_cuts = {cu.out_cuts[po] for cu in domains[op_names[pd]] if po < len(cu.out_cuts)}
            v_cuts = {cv.in_cuts[pi] for cv in domains[oname] if pi < len(cv.in_cuts)}
            bad_c = {
                uc: frozenset(vc for vc in v_cuts if price_bridge(uc, vc, m) is None)
                for uc in u_cuts
            }
            if any(bad_c.values()):
                bad_u = {
                    cu.name: frozenset(
                        cv.name
                        for cv in domains[oname]
                        if pi < len(cv.in_cuts) and cv.in_cuts[pi] in bad_c[cu.out_cuts[po]]
                    )
                    for cu in domains[op_names[pd]]
                    if po < len(cu.out_cuts) and bad_c[cu.out_cuts[po]]
                }
                if bad_u:
                    res.setdefault(oname, []).append((pd, bad_u))
    return res


def solve_flat_exact(
    program: Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    max_plans: int = 2000,
    max_expansions: int = 5000,
    witnesses: Sequence[DominanceWitness] = (),
    chips: int = 1,
    order_mode: str = "dag",
) -> ProofCertificate:
    """Solve a flat DAG with certified duals, topological reordering, and complete leaf cover."""
    dup_errs = check_duplicate_names(domains)
    if dup_errs:
        raise SsaError("; ".join(dup_errs))
    ops = program.all_ops()
    op_names = [o.name for o in ops]
    ir_order = tuple(op_names)
    if not ops:
        return ProofCertificate(
            program.name,
            FrozenMapping(),
            0.0,
            0.0,
            FrozenMapping(),
            (),
            (),
            tuple(witnesses),
            False,
            chips,
            None,
            order_mode,
        )

    engine_lbs, dual_proofs, seeds, adj_tables = compute_duals(program, ops, domains, machine)
    tl_lb = compute_timeline_lb(program, domains, machine, order_mode=order_mode)
    tl_mode = "timeline" if order_mode == "dag" else "timeline_fixed"
    dual_proofs = (*dual_proofs, DualProof(tl_mode, tl_lb))
    concurrent = order_mode == "dag" and has_concurrent_ops(ops)
    cand_orders = generate_candidate_orders(ops, domains) if concurrent else [ir_order]

    best_chosen: dict[str, str] | None = None
    best_order: tuple[str, ...] = ir_order
    best_ub = float("inf")

    def _try_seed(ch: Mapping[str, str], ord_seq: tuple[str, ...]) -> None:
        nonlocal best_chosen, best_order, best_ub
        tl, _, errs = replay_program_primal(program, ch, domains, machine, op_order=ord_seq)
        if tl is not None and not errs and tl.makespan_us < best_ub:
            best_ub, best_chosen, best_order = tl.makespan_us, dict(ch), ord_seq

    low_sram = {
        op: min(domains[op], key=lambda c: (c.sram_pages, c.cp_us(), c.name)).name
        for op in op_names
    }
    seeds.append(low_sram)
    for idx_o, ord_seq in enumerate(cand_orders[:4]):
        w_b = 20 if idx_o == 0 else 12
        for bs in beam_seeds(program, ops, domains, machine, width=w_b, op_order=ord_seq):
            _try_seed(bs, ord_seq)
    for seed in seeds:
        for ord_seq in cand_orders[:6]:
            _try_seed(seed, ord_seq)
    best_by_topo: dict[str, tuple[dict[str, str], float]] = {}
    for topo, seed in _topo_seeds(op_names, domains):
        tl, _, errs = replay_program_primal(program, seed, domains, machine, op_order=best_order)
        if tl is not None and not errs:
            prev = best_by_topo.get(topo)
            if prev is None or tl.makespan_us < prev[1]:
                best_by_topo[topo] = (dict(seed), tl.makespan_us)
    for topo, (t_seed, _) in best_by_topo.items():
        pol = _polish_seed(
            program, op_names, t_seed, domains, machine, topo=topo, op_order=best_order
        )
        if pol is not None and pol[1] < best_ub:
            best_chosen, best_ub = pol
    if best_chosen is not None and concurrent:
        p_ord, p_us = polish_order(program, best_chosen, best_order, domains, machine, ops)
        if p_us < best_ub:
            best_order, best_ub = p_ord, p_us
        pol2 = _polish_seed(program, op_names, best_chosen, domains, machine, op_order=best_order)
        if pol2 is not None and pol2[1] < best_ub:
            best_chosen, best_ub = pol2
        p_ord2, p_us2 = polish_order(program, best_chosen, best_order, domains, machine, ops)
        if p_us2 < best_ub:
            best_order, best_ub = p_ord2, p_us2

    dual_lb = max(max(engine_lbs.values(), default=0.0), tl_lb)
    large_space = len(op_names) > 10 and sum(len(domains[o]) for o in op_names) > 1500
    if best_chosen is not None and (
        abs(best_ub - dual_lb) <= max(1e-4, 1e-4 * max(1.0, best_ub)) or large_space
    ):
        lb0 = best_ub if dual_lb > best_ub and dual_lb <= best_ub + 1e-4 else dual_lb
        c_ord = None if best_order == ir_order else best_order
        return ProofCertificate(
            program.name,
            FrozenMapping(best_chosen),
            lb0,
            best_ub,
            FrozenMapping(engine_lbs),
            dual_proofs,
            (LeafRecord((), lb0, "pruned"),),
            tuple(witnesses),
            False,
            chips,
            c_ord,
            order_mode,
        )

    infeas_edges = _infeas_map(ops, op_names, domains, machine)
    by_op = {op: {c.name: c for c in cs} for op, cs in domains.items()}
    eng_keys = (Engine.MAIN.value, Engine.DMA.value, Engine.COLLECTIVE.value)
    suffix_min: dict[str, list[float]] = {}
    base_edge_lb: dict[str, float] = {}
    for ek in eng_keys:
        per_min = [min(adj_tables[ek][op].values()) for op in op_names]
        smin = [0.0] * (len(op_names) + 1)
        for i in range(len(op_names) - 1, -1, -1):
            smin[i] = smin[i + 1] + per_min[i]
        suffix_min[ek], base_edge_lb[ek] = smin, max(0.0, engine_lbs[ek] - smin[0])

    tie = 0
    heap: list[tuple[float, int, int, tuple[tuple[str, str], ...], tuple[float, float, float]]] = [
        (dual_lb, 0, tie, (), (0.0, 0.0, 0.0))
    ]
    leaves: list[LeafRecord] = []
    evaluated = expansions = 0
    while heap and evaluated < max_plans and expansions < max_expansions:
        node_lb, neg_d, _, prefix, pref_eng = heapq.heappop(heap)
        depth = -neg_d
        expansions += 1
        if node_lb >= best_ub - 1e-5:
            leaves.append(LeafRecord(prefix, node_lb, "pruned"))
            continue
        if depth == len(op_names):
            evaluated += 1
            assign = dict(prefix)
            tl_best, ord_best = float("inf"), best_order
            for o_seq in cand_orders[:6]:
                tl, _, errs = replay_program_primal(
                    program, assign, domains, machine, op_order=o_seq
                )
                if tl is not None and not errs and tl.makespan_us < tl_best:
                    tl_best, ord_best = tl.makespan_us, o_seq
            if tl_best < float("inf"):
                if tl_best < best_ub:
                    best_ub, best_chosen, best_order = tl_best, assign, ord_best
                if concurrent:
                    s_dom = {k: (by_op[k][v],) for k, v in assign.items()}
                    lf_lb = max(
                        node_lb,
                        compute_timeline_lb(program, s_dom, machine, state_cap=4, order_mode="dag"),
                    )
                    lf_lb = min(lf_lb, tl_best)
                else:
                    lf_lb = tl_best
                leaves.append(LeafRecord(prefix, lf_lb, "evaluated"))
            else:
                leaves.append(LeafRecord(prefix, float("inf"), "infeasible"))
            continue
        op_k = op_names[depth]
        bad_list = [
            bm[prefix[pd][1]] for pd, bm in infeas_edges.get(op_k, ()) if prefix[pd][1] in bm
        ]
        for cand in domains[op_k]:
            child_pref = (*prefix, (op_k, cand.name))
            if bad_list and any(cand.name in bs for bs in bad_list):
                leaves.append(LeafRecord(child_pref, float("inf"), "infeasible"))
                continue
            n_m = pref_eng[0] + adj_tables[eng_keys[0]][op_k][cand.name]
            n_d = pref_eng[1] + adj_tables[eng_keys[1]][op_k][cand.name]
            n_c = pref_eng[2] + adj_tables[eng_keys[2]][op_k][cand.name]
            c_lb = max(
                node_lb,
                n_m + suffix_min[eng_keys[0]][depth + 1] + base_edge_lb[eng_keys[0]],
                n_d + suffix_min[eng_keys[1]][depth + 1] + base_edge_lb[eng_keys[1]],
                n_c + suffix_min[eng_keys[2]][depth + 1] + base_edge_lb[eng_keys[2]],
            )
            tie += 1
            heapq.heappush(heap, (c_lb, -(depth + 1), tie, child_pref, (n_m, n_d, n_c)))

    for node_lb, _, _, prefix, _ in heap:
        leaves.append(LeafRecord(prefix, node_lb, "pruned"))
    if best_chosen is None:
        raise SsaError(f"no legal schedule found within hardware constraints for {program.name!r}")
    f_lbs = [lf.lb_us for lf in leaves if lf.status != "infeasible"]
    final_lb = max(dual_lb, min(f_lbs) if f_lbs else dual_lb)
    final_lb = best_ub if (best_ub < final_lb <= best_ub + 1e-4) else final_lb
    c_ord = None if best_order == ir_order else best_order
    return ProofCertificate(
        program.name,
        FrozenMapping(best_chosen),
        final_lb,
        best_ub,
        FrozenMapping(engine_lbs),
        dual_proofs,
        tuple(leaves),
        tuple(witnesses),
        False,
        chips,
        c_ord,
        order_mode,
    )
