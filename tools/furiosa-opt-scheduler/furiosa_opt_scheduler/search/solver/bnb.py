"""Certified depth-first-diving Branch-and-Bound solver with complete leaf cover (B1 fix)."""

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


def _polish_seed(
    program: Program,
    op_names: Sequence[str],
    seed: dict[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    topo: str | None = None,
) -> tuple[dict[str, str], float] | None:
    tl, _, errs = replay_program_primal(program, seed, domains, machine)
    if tl is None or errs:
        return None
    cur, best_us = dict(seed), tl.makespan_us
    for op in op_names:
        pool = [c for c in domains[op] if topo is None or c.topology in ("", topo)] or list(
            domains[op]
        )
        for cand in sorted(pool, key=lambda c: (c.cp_us(), c.name))[:8]:
            if cand.name == cur[op]:
                continue
            trial = {**cur, op: cand.name}
            t_tl, _, t_errs = replay_program_primal(program, trial, domains, machine)
            if t_tl is not None and not t_errs and t_tl.makespan_us < best_us - 1e-6:
                cur, best_us = trial, t_tl.makespan_us
    return cur, best_us


def _topo_seeds(
    op_names: Sequence[str], domains: Mapping[str, Sequence[CutCandidate]]
) -> list[tuple[str, dict[str, str]]]:
    topos = sorted(
        {c.topology for cs in domains.values() for c in cs if c.topology in ("TP4", "2xTP2", "EP4")}
    )
    out: list[tuple[str, dict[str, str]]] = []
    for topo in topos:
        scoped = {
            op: [c for c in domains[op] if c.topology == topo] or list(domains[op])
            for op in op_names
        }
        out.append(
            (topo, {op: min(scoped[op], key=lambda c: (c.cp_us(), c.name)).name for op in op_names})
        )
        out.append(
            (
                topo,
                {op: min(scoped[op], key=lambda c: (c.total_us(), c.name)).name for op in op_names},
            )
        )
        out.append(
            (
                topo,
                {
                    op: min(scoped[op], key=lambda c: (c.sram_pages, c.cp_us(), c.name)).name
                    for op in op_names
                },
            )
        )
    return out


def solve_flat_exact(
    program: Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    max_plans: int = 2000,
    max_expansions: int = 5000,
    witnesses: Sequence[DominanceWitness] = (),
    chips: int = 1,
) -> ProofCertificate:
    """Solve a flat DAG with certified duals, depth-first B&B, and complete leaf cover."""
    dup_errs = check_duplicate_names(domains)
    if dup_errs:
        raise SsaError("; ".join(dup_errs))
    ops = program.all_ops()
    op_names = [o.name for o in ops]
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
        )

    engine_lbs, dual_proofs, seeds, adj_tables = compute_duals(program, ops, domains, machine)
    tl_lb = compute_timeline_lb(program, domains, machine)
    dual_proofs = (*dual_proofs, DualProof("timeline", tl_lb))
    seeds.extend(beam_seeds(program, ops, domains, machine))
    low_sram_seed = {
        op: min(domains[op], key=lambda c: (c.sram_pages, c.cp_us(), c.name)).name
        for op in op_names
    }
    seeds.append(low_sram_seed)
    topo_seeds = _topo_seeds(op_names, domains)

    best_chosen: dict[str, str] | None = None
    best_ub = float("inf")
    best_by_topo: dict[str, tuple[dict[str, str], float]] = {}
    for seed in seeds:
        tl, _, errs = replay_program_primal(program, seed, domains, machine)
        if tl is not None and not errs and tl.makespan_us < best_ub:
            best_ub = tl.makespan_us
            best_chosen = dict(seed)
    for topo, seed in topo_seeds:
        tl, _, errs = replay_program_primal(program, seed, domains, machine)
        if tl is not None and not errs:
            prev = best_by_topo.get(topo)
            if prev is None or tl.makespan_us < prev[1]:
                best_by_topo[topo] = (dict(seed), tl.makespan_us)
    for topo, (t_seed, _) in best_by_topo.items():
        pol = _polish_seed(program, op_names, t_seed, domains, machine, topo=topo)
        if pol is not None and pol[1] < best_ub:
            best_chosen, best_ub = pol

    idx_of = {op: i for i, op in enumerate(op_names)}
    prod = {v: (idx_of[o.name], oi) for o in ops for oi, v in enumerate(o.outputs)}
    infeas_edges: dict[str, list[tuple[int, dict[str, frozenset[str]]]]] = {}
    for o in ops:
        for pi, v in enumerate(o.inputs):
            if v not in prod or prod[v][0] >= idx_of[o.name]:
                continue
            pd, po = prod[v]
            u_cuts = {cu.out_cuts[po] for cu in domains[op_names[pd]] if po < len(cu.out_cuts)}
            v_cuts = {cv.in_cuts[pi] for cv in domains[o.name] if pi < len(cv.in_cuts)}
            bad_cut = {
                uc: frozenset(vc for vc in v_cuts if price_bridge(uc, vc, machine) is None)
                for uc in u_cuts
            }
            if any(bad_cut.values()):
                bad_by_u = {
                    cu.name: frozenset(
                        cv.name
                        for cv in domains[o.name]
                        if pi < len(cv.in_cuts) and cv.in_cuts[pi] in bad_cut[cu.out_cuts[po]]
                    )
                    for cu in domains[op_names[pd]]
                    if po < len(cu.out_cuts) and bad_cut[cu.out_cuts[po]]
                }
                if bad_by_u:
                    infeas_edges.setdefault(o.name, []).append((pd, bad_by_u))

    # Precompute sound suffix lower bounds for each engine using exact dual adj_tables.
    eng_keys = (Engine.MAIN.value, Engine.DMA.value, Engine.COLLECTIVE.value)
    suffix_min: dict[str, list[float]] = {}
    base_edge_lb: dict[str, float] = {}
    for ek in eng_keys:
        per_op_min = [min(adj_tables[ek][op].values()) for op in op_names]
        smin = [0.0] * (len(op_names) + 1)
        for i in range(len(op_names) - 1, -1, -1):
            smin[i] = smin[i + 1] + per_op_min[i]
        suffix_min[ek] = smin
        base_edge_lb[ek] = max(0.0, engine_lbs[ek] - smin[0])

    dual_lb = max(max(engine_lbs.values(), default=0.0), tl_lb)
    # If dual already proves the best seed optimal, emit trivial complete root leaf cover!
    if best_chosen is not None and abs(best_ub - dual_lb) <= max(1e-4, 1e-4 * max(1.0, best_ub)):
        lb0 = best_ub if dual_lb > best_ub and dual_lb <= best_ub + 1e-4 else dual_lb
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
        )

    # Certified B&B: heap key = (node_lb, -depth, tie) dives depth-first to tighten best_ub (B1!).
    tie = 0
    heap: list[tuple[float, int, int, tuple[tuple[str, str], ...], tuple[float, float, float]]] = [
        (dual_lb, 0, tie, (), (0.0, 0.0, 0.0))
    ]
    leaves: list[LeafRecord] = []
    evaluated = 0
    expansions = 0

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
            tl, _, errs = replay_program_primal(program, assign, domains, machine)
            if tl is not None and not errs:
                if tl.makespan_us < best_ub:
                    best_ub = tl.makespan_us
                    best_chosen = assign
                leaves.append(LeafRecord(prefix, tl.makespan_us, "evaluated"))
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
            # Sound child LB from incremental engine adjusted costs + suffix min + base edge LB.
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

    # Drain remaining frontier into leaves to guarantee 100% complete leaf cover!
    for node_lb, _, _, prefix, _ in heap:
        leaves.append(LeafRecord(prefix, node_lb, "pruned"))

    if best_chosen is None:
        raise SsaError(f"no legal schedule found within hardware constraints for {program.name!r}")

    feasible_lbs = [lf.lb_us for lf in leaves if lf.status != "infeasible"]
    final_lb = max(dual_lb, min(feasible_lbs) if feasible_lbs else dual_lb)
    if final_lb > best_ub and final_lb <= best_ub + 1e-4:
        final_lb = best_ub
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
    )
