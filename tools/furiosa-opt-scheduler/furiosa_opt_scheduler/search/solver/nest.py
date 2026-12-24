"""Fair multi-family `LoopNest` & deferred-page B&B solver over Logic-Based Benders."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, replace

from ...cost.events import Shape
from ...cost.floor import floor as cost_floor
from ...ir.schedule import ir as sc
from ...ir.schedule import rewrite as rw
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Compiler, Duration, Machine
from ...optimization import csp
from ...result import Derivation, Err, Ok
from ..certificate import (
    ModelInvalid,
    ProvenInfeasible,
    PrunedCandidate,
    RegionOutcome,
    RegionSolved,
    Target,
    Unknown,
    envelope_bounds,
    resolve_target,
)
from ..check import check_solution
from ..program import BuildConfig, build_program
from ..program.law import Capacity, Constraint, Demand, Guard, Precedence
from ..program.model import (
    EdgeDomain,
    EdgeId,
    MethodSol,
    MethodVars,
    OpKey,
    Parameters,
    Program,
    ShapeCost,
    ShapeTiming,
    Solution,
    TensorSol,
    TensorVars,
    Variables,
)
from ..space.frontier import MAX_ACTIVE, DomainPage, branch_page_split
from ..space.operand import choice_identity
from ..space.proof import Envelope
from ..space.sequence import collect_folds, hoistable_ops, loop_nests
from .derivation import lower_derivation

__all__ = [
    "NestQuery",
    "RegionSolved",
    "code_admitted",
    "code_footprint_bytes",
    "hoist_all_for_floor",
    "project_selected",
    "remap_solution",
    "solve_nests",
    "solve_region",
]


def project_selected(prog: Program, sol: Solution) -> tuple[Program, Solution]:
    """Projects `(prog, sol)` to canonical selected-only singleton domains (ordinals == 0)."""
    vars_p, params = prog.variables, prog.parameters
    seq_v, ten_v, meth_v = vars_p.sequence, vars_p.tensor, vars_p.method
    sel_layouts = {
        oid: (ten_v.layouts[oid][sol.tensor.layouts[int(oid)]],) for oid in vars_p.op_ids
    }
    sel_methods = {
        oid: (meth_v.methods[oid][sol.method.methods[int(oid)]],) for oid in vars_p.op_ids
    }
    sel_edges: list[EdgeDomain] = []
    sel_edge_costs: dict[EdgeId, dict[tuple[int, int, int, int], tuple[ShapeCost, ...]]] = {}
    for ed in ten_v.edges:
        eid = int(ed.id)
        if eid not in sol.tensor.edges:
            continue
        lu = 0 if ed.producer is None else sol.tensor.layouts[int(ed.producer)]
        lw = sol.tensor.layouts[int(ed.consumer)]
        pidx = sol.tensor.edges[eid]
        plan = ed.plans[(lu, lw)][pidx]
        sel_edges.append(
            EdgeDomain(
                ed.id,
                ed.producer,
                ed.consumer,
                ed.val,
                {(0, 0): (plan,)},
                ed.distance,
                ed.scope,
                ed.consumers,
                war=ed.war,
            )
        )
        fid = None if ed.producer is None else seq_v.fold_of.get(ed.producer)
        if fid is None and ed.producer is not None:
            fid = seq_v.fold_of.get(ed.consumer)
        t_val = sol.sequence.tiles.get(fid, 0) if fid is not None else 0
        sel_edge_costs[ed.id] = {(t_val, 0, 0, 0): params.edge_costs[ed.id][(t_val, lu, lw, pidx)]}

    sel_op_costs: dict[sc.OpId, dict[OpKey, tuple[ShapeCost, ...]]] = {}
    for oid in vars_p.op_ids:
        oi = int(oid)
        fid = seq_v.fold_of.get(oid)
        t_val = sol.sequence.tiles.get(fid, 0) if fid is not None else 0
        lu, mu, ho = sol.tensor.layouts[oi], sol.method.methods[oi], sol.sequence.hoists[oi]
        sel_op_costs[oid] = {(t_val, 0, 0, ho): params.op_costs[oid][(t_val, lu, mu, ho)]}

    sel_constraints: list[Constraint] = []
    for c in prog.constraints:
        if isinstance(c, Precedence):
            if c.consumer_layouts is None:
                sel_constraints.append(c)
            elif sol.tensor.layouts[c.consumer] in c.consumer_layouts:
                sel_constraints.append(replace(c, consumer_layouts=frozenset({0})))
        elif isinstance(c, Capacity):
            kept: list[Demand] = []
            for d in c.demands:
                if d.owner is None or d.guard.unconditional:
                    kept.append(d)
                    continue
                oi = d.owner
                fid = seq_v.fold_of.get(sc.OpId(oi))
                t_val = sol.sequence.tiles.get(fid, 0) if fid is not None else 0
                lu, mu, ho = sol.tensor.layouts[oi], sol.method.methods[oi], sol.sequence.hoists[oi]
                g = d.guard
                if (
                    (g.tile is None or g.tile == t_val)
                    and (g.layout is None or g.layout == lu)
                    and (g.method is None or g.method == mu)
                    and (g.hoist is None or g.hoist == ho)
                ):
                    kept.append(replace(d, guard=Guard()))
            sel_constraints.append(replace(c, demands=tuple(kept)))
        else:
            sel_constraints.append(c)

    sel_vars = Variables(
        vars_p.op_ids,
        seq_v,
        TensorVars(sel_layouts, tuple(sel_edges)),
        MethodVars(sel_methods),
    )
    sel_params = Parameters(
        params.shapes,
        sel_op_costs,
        sel_edge_costs,
        params.horizons,
        params.resource_limits,
    )
    sel_prog = Program(
        sel_vars,
        sel_params,
        tuple(sel_constraints),
        prog.objective,
        unresolved_counts=prog.unresolved_counts,
    )
    sel_l = {
        int(oid): sel_layouts[oid][0].out_layout
        for oid in vars_p.op_ids
        if not sel_layouts[oid][0].elided
    }
    sel_ol = {
        int(vid): ovt
        for oid in vars_p.op_ids
        if not sel_layouts[oid][0].elided
        for vid, ovt in sel_layouts[oid][0].out_layouts.items()
    }
    sel_em = {int(ed.id): ed.plans[(0, 0)][0].to_method() for ed in sel_edges}
    sel_m = {int(oid): sel_methods[oid][0] for oid in vars_p.op_ids}
    sel_sol = Solution(
        sol.sequence,
        TensorSol(
            {int(oid): 0 for oid in vars_p.op_ids},
            {int(ed.id): 0 for ed in sel_edges},
            sel_l,
            sel_em,
            sel_ol,
        ),
        MethodSol({int(oid): 0 for oid in vars_p.op_ids}, sel_m),
    )
    return sel_prog, sel_sol


def hoist_all_for_floor(ir: sc.ScheduleIr) -> sc.ScheduleIr:
    """Hoists all loop-invariant ops on a scratch copy so `cost.floor` stays sound."""
    cur = ir
    folds = {f.fold_id: f for f in collect_folds(cur)}
    fold_of = {oid: f.fold_id for f in folds.values() for oid in f.direct_op_ids}
    for oid in sorted(hoistable_ops(cur)):
        if (fid := fold_of.get(oid)) is not None and isinstance(
            nxt := rw.apply(cur, rw.Hoist(oid, folds[fid].axis)), Ok
        ):
            cur = nxt.value
    return cur


@dataclass(frozen=True, slots=True)
class NestQuery:
    """Bundled envelope, target, budget, corner targets, deadline, and optional page budget."""

    envelope: Envelope
    target: Target
    budget: Duration
    corner_targets: tuple[tuple[Shape, Duration], ...] = ()
    deadline: float | None = None
    page_budget: int | None = None


def remap_solution(paged: Program, sol: Solution, full: Program) -> Solution | None:
    """Maps a paged subproblem `Solution` onto canonical indices of the unpaged `full` `Program`."""
    p_ten, f_ten = paged.variables.tensor, full.variables.tensor
    p_m, f_m = paged.variables.method, full.variables.method
    new_l: dict[int, int] = {}
    new_m: dict[int, int] = {}
    for oid in full.variables.op_ids:
        oi = int(oid)
        lu = sol.tensor.layouts.get(oi, 0)
        mu = sol.method.methods.get(oi, 0)
        lc = p_ten.layouts[oid][lu]
        lk = choice_identity(lc)
        f_lu = next(
            (i for i, flc in enumerate(f_ten.layouts[oid]) if choice_identity(flc) == lk),
            None,
        )
        if f_lu is None:
            return None
        mk = p_m.methods[oid][mu].model_dump_json()
        f_mu = next(
            (i for i, fm in enumerate(f_m.methods[oid]) if fm.model_dump_json() == mk),
            None,
        )
        if f_mu is None:
            return None
        new_l[oi] = f_lu
        new_m[oi] = f_mu
    p_edge_by_key = {(e.producer, e.consumer, e.val): e for e in p_ten.edges}
    edge_id_map: dict[int, int] = {}
    new_e: dict[int, int] = {}
    for fe in f_ten.edges:
        pe = p_edge_by_key.get((fe.producer, fe.consumer, fe.val))
        if pe is None:
            continue
        edge_id_map[int(pe.id)] = int(fe.id)
        if int(pe.id) not in sol.tensor.edges:
            continue
        p_lu = 0 if fe.producer is None else sol.tensor.layouts.get(int(fe.producer), 0)
        p_lw = sol.tensor.layouts.get(int(fe.consumer), 0)
        p_pidx = sol.tensor.edges[int(pe.id)]
        p_plans = pe.plans.get((p_lu, p_lw), ())
        if p_pidx >= len(p_plans):
            return None
        pk = p_plans[p_pidx].to_method().model_dump_json()
        f_lu = 0 if fe.producer is None else new_l[int(fe.producer)]
        f_lw = new_l[int(fe.consumer)]
        f_plans = fe.plans.get((f_lu, f_lw), ())
        f_pidx = next(
            (i for i, fp in enumerate(f_plans) if fp.to_method().model_dump_json() == pk),
            None,
        )
        if f_pidx is None:
            return None
        new_e[int(fe.id)] = f_pidx
    new_timings = tuple(
        ShapeTiming(
            tm.shape,
            tm.period,
            tm.starts,
            tm.ends,
            {
                edge_id_map[pe_id]: start_tick
                for pe_id, start_tick in tm.edge_starts.items()
                if pe_id in edge_id_map
            },
        )
        for tm in sol.sequence.timings
    )
    new_er = {
        edge_id_map[pe_id]: rk
        for pe_id, rk in sol.sequence.edge_ranks.items()
        if pe_id in edge_id_map
    }
    new_es = {
        edge_id_map[pe_id]: sh
        for pe_id, sh in sol.sequence.edge_shifts.items()
        if pe_id in edge_id_map
    }
    new_seq = replace(sol.sequence, timings=new_timings, edge_ranks=new_er, edge_shifts=new_es)
    sel_l = {
        int(oid): f_ten.layouts[oid][new_l[int(oid)]].out_layout
        for oid in full.variables.op_ids
        if not f_ten.layouts[oid][new_l[int(oid)]].elided
    }
    sel_m = {int(oid): f_m.methods[oid][new_m[int(oid)]] for oid in full.variables.op_ids}
    sel_em = {
        int(fe.id): fe.plans[
            (0 if fe.producer is None else new_l[int(fe.producer)], new_l[int(fe.consumer)])
        ][new_e[int(fe.id)]].to_method()
        for fe in f_ten.edges
        if int(fe.id) in new_e
    }
    sel_ol = {
        int(vid): ovt
        for oid in full.variables.op_ids
        if not f_ten.layouts[oid][new_l[int(oid)]].elided
        for vid, ovt in f_ten.layouts[oid][new_l[int(oid)]].out_layouts.items()
    }
    return Solution(
        new_seq, TensorSol(new_l, new_e, sel_l, sel_em, sel_ol), MethodSol(new_m, sel_m)
    )


@dataclass(slots=True)
class OpenPageNode:
    """One open `(topology, domain page)` node in the fair best-bound priority queue."""

    nest_idx: int
    deriv: Derivation[sc.ScheduleIr, rw.Rewrite]
    pages: dict[sc.OpId, DomainPage] | None
    prog: Program | None
    has_res: bool
    lower_bound: float
    rank_score: float


def code_footprint_bytes(sched: sc.ScheduleIr, compiler: Compiler) -> int:
    """Computes conservative code-region bytes over all ops and branches (no assumed sharing)."""

    def count_branches(stmts: tuple[sc.Stmt, ...]) -> int:
        tot = 0
        for st in stmts:
            if isinstance(st, sc.Branch):
                tot += 1 + count_branches(st.then_body) + count_branches(st.else_body)
            elif isinstance(st, sc.Fold):
                tot += count_branches(st.body)
        return tot

    return compiler.estimate_code_bytes(len(collect_ops(sched.body)), count_branches(sched.body))


def code_admitted(sched: sc.ScheduleIr, compiler: Compiler) -> bool:
    """Centralized single-task code-budget screen for ops and estimated code-region bytes."""
    if compiler.max_code_ops > 0 and len(collect_ops(sched.body)) > compiler.max_code_ops:
        return False
    return not (
        compiler.code_region_bytes > 0
        and code_footprint_bytes(sched, compiler) > compiler.code_region_bytes
    )


def solve_nests(source: sc.ScheduleIr, visa: VisaIr, query: NestQuery) -> RegionOutcome:
    """Evaluates `loop_nests` via fair multi-family Benders B&B under one monotonic deadline."""
    if isinstance(chk := source.check(), Err):
        return ModelInvalid(f"{chk.error.rule}: {chk.error.reason}")

    machine = query.target.machine
    compiler = query.target.compiler
    shapes = query.envelope.corners()
    bounds = envelope_bounds(query.envelope)
    ct_map = dict(query.corner_targets)
    hoisted_src = hoist_all_for_floor(source)
    targets = tuple(
        ct_map[sh]
        if sh in ct_map
        else cost_floor(hoisted_src, visa, sh, machine, single_period=True).duration
        for sh in shapes
    )
    corner_targets = tuple(zip(shapes, targets, strict=True))

    def floor_rank(nest_ir: sc.ScheduleIr) -> float:
        base_ir = hoist_all_for_floor(nest_ir)
        ratios: list[float] = []
        for sh, tgt in zip(shapes, targets, strict=True):
            nf = cost_floor(base_ir, visa, sh, machine, single_period=True).duration
            ratios.append(nf.nanoseconds / float(max(1, tgt.to_ticks())))
        return max(ratios, default=0.0)

    now0 = time.monotonic()
    total_s = max(0.0, query.budget.microseconds * 1e-6)
    budget_dl = now0 + total_s
    deadline = min(budget_dl, query.deadline) if query.deadline is not None else budget_dl

    nests = loop_nests(source, visa, machine, query.envelope).items

    def family_order(sk: Derivation[sc.ScheduleIr, rw.Rewrite]) -> int:
        if not sk.steps:
            return 0
        if any(isinstance(st, rw.Fission) for st in sk.steps):
            return 1
        return 2

    ranked_nests = sorted(
        ((idx, sk, floor_rank(sk.value)) for idx, sk in enumerate(nests)),
        key=lambda item: (family_order(item[1]), item[2], item[0]),
    )

    best: RegionSolved | None = None
    best_primal = math.inf
    closed_lbs: list[float] = []
    open_lbs: list[float] = []
    any_unknown = False
    pruned: list[PrunedCandidate] = []
    infeas_reasons: list[str] = []
    full_progs: dict[int, Program] = {}
    seen_slices: dict[int, set[tuple[tuple[sc.OpId, int, int], ...]]] = {}
    open_heap: list[tuple[float, float, int, OpenPageNode]] = []
    seq_ctr = 0

    def page_slice_key(pages: dict[sc.OpId, DomainPage]) -> tuple[tuple[sc.OpId, int, int], ...]:
        return tuple(
            (oid, id(pg.active[0]) if pg.active else 0, len(pg.active))
            for oid, pg in sorted(pages.items())
        )

    def push_node(node: OpenPageNode) -> None:
        nonlocal seq_ctr
        seq_ctr += 1
        heapq.heappush(open_heap, (node.lower_bound, node.rank_score, seq_ctr, node))

    def process_node(node: OpenPageNode, slice_budget: float) -> ModelInvalid | None:
        nonlocal best, best_primal, any_unknown
        if best is not None and node.lower_bound >= best_primal - 1e-6:
            closed_lbs.append(node.lower_bound)
            pruned.append(
                PrunedCandidate(
                    f"nest_{node.nest_idx}",
                    "benders_bound_prune",
                    f"{node.lower_bound:.4f}>={best_primal:.4f}",
                )
            )
            return None
        rem_now = deadline - time.monotonic()
        if rem_now <= 0.005:
            any_unknown = True
            open_lbs.append(node.lower_bound)
            return None

        prog = node.prog
        if prog is None:
            if node.pages is not None:
                ov = {oid: pg.active for oid, pg in node.pages.items()}
                sub_cfg = BuildConfig(compiler=compiler, targets=targets, layout_overrides=ov)
                prog = build_program(node.deriv.value, visa, query.envelope, machine, sub_cfg)
            else:
                cfg = BuildConfig(
                    compiler=compiler, targets=targets, page_budget=query.page_budget
                )
                prog = build_program(node.deriv.value, visa, query.envelope, machine, cfg)
                if any(pg.residual for pg in prog.frontier_pages.values()):
                    node.pages = dict(prog.frontier_pages)
                    node.has_res = True
            node.prog = prog

        # Partition all residual axes disjointly into `open_heap` while solving `cur_keep`.
        if node.pages is not None:
            s_key = page_slice_key(node.pages)
            seen_for_nest = seen_slices.setdefault(node.nest_idx, set())
            if s_key in seen_for_nest:
                return None
            seen_for_nest.add(s_key)
            cur_keep = node.pages
            while (
                pivot := next((oid for oid, pg in cur_keep.items() if pg.residual), None)
            ) is not None:
                cur_keep, res_ch = branch_page_split(cur_keep, pivot, budget=MAX_ACTIVE)
                res_lb = max((pg.bound for pg in res_ch.values()), default=0.0)
                push_node(
                    OpenPageNode(
                        nest_idx=node.nest_idx,
                        deriv=node.deriv,
                        pages=res_ch,
                        prog=None,
                        has_res=True,
                        lower_bound=res_lb,
                        rank_score=node.rank_score,
                    )
                )
            node.pages = cur_keep

        rem_solve = deadline - time.monotonic()
        if rem_solve <= 0.005:
            any_unknown = True
            open_lbs.append(node.lower_bound)
            return None
        if best is None and node.nest_idx > 0 and rem_solve < 0.15:
            any_unknown = True
            open_lbs.append(node.lower_bound)
            return None
        alloc = min(slice_budget, rem_solve * 0.75 if open_heap else rem_solve)
        res = csp.solve_program(
            prog,
            budget=alloc,
            deadline=deadline,
            validator=lambda s, p=prog: isinstance(check_solution(p, s), Ok),
        )
        match res:
            case (
                csp.Optimal(solution=sol, dual=d, primal=p)
                | csp.Bounded(solution=sol, dual=d, primal=p)
            ):
                if d > p + 1e-6:
                    return ModelInvalid(f"bound inversion in nest_{node.nest_idx}: {d} > {p}")
                is_opt = isinstance(res, csp.Optimal)
                can_prog, can_sol, can_d, can_p = prog, sol, d, p
                if node.has_res:
                    fp = full_progs.get(node.nest_idx)
                    if fp is None:
                        fp = build_program(
                            node.deriv.value,
                            visa,
                            query.envelope,
                            machine,
                            BuildConfig(compiler=compiler, targets=targets),
                        )
                        full_progs[node.nest_idx] = fp
                    mapped = remap_solution(prog, sol, fp)
                    if mapped is None:
                        any_unknown = True
                        open_lbs.append(0.0)
                        return None
                    if isinstance(check_solution(fp, mapped), Err):
                        rem_fix = deadline - time.monotonic()
                        if rem_fix <= 0.02:
                            any_unknown = True
                            open_lbs.append(d)
                            return None
                        fp_costs = fp.parameters.op_costs
                        fixed_costs = {
                            oid: {
                                k: v
                                for k, v in tbl.items()
                                if k[1] == mapped.tensor.layouts[int(oid)]
                                and k[2] == mapped.method.methods[int(oid)]
                            }
                            for oid, tbl in fp_costs.items()
                        }
                        fixed_p = replace(
                            fp, parameters=replace(fp.parameters, op_costs=fixed_costs)
                        )
                        f_res = csp.solve_program(
                            fixed_p,
                            budget=min(0.5, rem_fix),
                            deadline=deadline,
                            validator=lambda s, p_f=fixed_p: isinstance(check_solution(p_f, s), Ok),
                        )
                        if not isinstance(f_res, csp.Optimal | csp.Bounded):
                            any_unknown = True
                            open_lbs.append(d)
                            return None
                        mapped = f_res.solution
                        can_p = f_res.primal
                        can_d = min(can_d, f_res.dual)
                    can_prog, can_sol = fp, mapped

                match lower_derivation(node.deriv.value, can_prog, can_sol, machine, bounds):
                    case Err(viol):
                        any_unknown = True
                        open_lbs.append(0.0)
                        pruned.append(
                            PrunedCandidate(
                                f"nest_{node.nest_idx}",
                                "derivation_failed",
                                f"{viol.rule}:{viol.reason}",
                            )
                        )
                    case Ok(sol_deriv):
                        if not code_admitted(sol_deriv.value, compiler):
                            any_unknown = True
                            open_lbs.append(0.0)
                            pruned.append(
                                PrunedCandidate(
                                    f"nest_{node.nest_idx}",
                                    "code_region_exceeded",
                                    f"{code_footprint_bytes(sol_deriv.value, compiler)}B",
                                )
                            )
                            return None
                        full_steps = (*node.deriv.steps, *sol_deriv.steps)
                        if can_p < best_primal:
                            best_primal = can_p
                            sel_prog, sel_sol = project_selected(can_prog, can_sol)
                            best = RegionSolved(
                                schedule=sol_deriv.value,
                                nest_schedule=node.deriv.value,
                                derivation=full_steps,
                                program=sel_prog,
                                solution=sel_sol,
                                dual_lower=can_d,
                                primal_upper=can_p,
                                optimal=is_opt,
                                corner_targets=corner_targets,
                            )
                        if is_opt:
                            closed_lbs.append(can_d)
                        else:
                            any_unknown = True
                            open_lbs.append(can_d)
            case csp.ProvenInfeasible(reasons=rs):
                pruned.append(
                    PrunedCandidate(f"nest_{node.nest_idx}", "infeasible", ",".join(rs[:3]))
                )
                infeas_reasons.extend(rs)
            case csp.Unknown(dual=d):
                any_unknown = True
                open_lbs.append(d)
            case csp.ModelInvalid(reason=reason):
                return ModelInvalid(reason)
        return None

    # Screen and solve ranked topologies in order; once an incumbent exists, screen remaining
    # topologies via fast Stage-1 Master first to prune dominated families cleanly.
    n_fam = max(1, len(ranked_nests))
    last_build_s = 0.0
    for fam_pos, (idx, sk, r_score) in enumerate(ranked_nests):
        rem_all = deadline - time.monotonic()
        if rem_all <= 0.01 or (last_build_s > 0.25 and rem_all < last_build_s * 1.2):
            any_unknown = True
            open_lbs.append(0.0)
            pruned.append(PrunedCandidate(f"nest_{idx}", "budget_exhausted", "unvisited"))
            continue
        cfg = BuildConfig(
            compiler=compiler, targets=targets, page_budget=query.page_budget
        )
        t_b0 = time.monotonic()
        prog = build_program(sk.value, visa, query.envelope, machine, cfg)
        last_build_s = time.monotonic() - t_b0
        has_res = any(pg.residual for pg in prog.frontier_pages.values())
        pages = dict(prog.frontier_pages) if has_res else None
        left_fam = max(1, n_fam - fam_pos)
        if best is not None and not has_res:
            m_built = csp.build_master(prog)
            if isinstance(m_built, csp.ModelInvalid):
                return ModelInvalid(m_built.reason)
            if isinstance(m_built, csp.ProvenInfeasible):
                pruned.append(
                    PrunedCandidate(f"nest_{idx}", "infeasible", ",".join(m_built.reasons[:3]))
                )
                infeas_reasons.extend(m_built.reasons)
                continue
            rem_m_wall = deadline - time.monotonic()
            if rem_m_wall <= 0.005:
                any_unknown = True
                open_lbs.append(0.0)
                pruned.append(PrunedCandidate(f"nest_{idx}", "budget_exhausted", "post_build"))
                continue
            rem_m = min(0.5, rem_m_wall * 0.5)
            m_res = csp.solve_master(m_built, rem_m)
            scale = max(1, prog.objective.scale)
            if isinstance(m_res, csp.MasterInvalid):
                return ModelInvalid(m_res.reason)
            if isinstance(m_res, csp.MasterInfeasible):
                pruned.append(
                    PrunedCandidate(f"nest_{idx}", "infeasible", ",".join(m_res.reasons[:3]))
                )
                infeas_reasons.extend(m_res.reasons)
                continue
            m_lb = (
                m_res.dual_z / scale
                if isinstance(m_res, csp.MasterSolved | csp.MasterUnknown)
                else 0.0
            )
            if m_lb >= best_primal - 1e-6:
                closed_lbs.append(m_lb)
                pruned.append(
                    PrunedCandidate(
                        f"nest_{idx}", "benders_bound_prune", f"{m_lb:.4f}>={best_primal:.4f}"
                    )
                )
                continue
            push_node(
                OpenPageNode(
                    nest_idx=idx,
                    deriv=sk,
                    pages=pages,
                    prog=prog,
                    has_res=has_res,
                    lower_bound=m_lb,
                    rank_score=r_score,
                )
            )
            continue
        rem_solve = deadline - time.monotonic()
        if rem_solve <= 0.005:
            any_unknown = True
            open_lbs.append(0.0)
            pruned.append(PrunedCandidate(f"nest_{idx}", "budget_exhausted", "post_build"))
            continue
        share_s = (
            rem_solve
            if left_fam == 1
            else rem_solve * 0.72
            if best is None
            else min(rem_solve, rem_solve / left_fam)
        )
        node0 = OpenPageNode(
            nest_idx=idx,
            deriv=sk,
            pages=pages,
            prog=prog,
            has_res=has_res,
            lower_bound=0.0,
            rank_score=r_score,
        )
        err = process_node(node0, share_s)
        if err is not None:
            return err

    # Phase 2: Best-bound priority queue over open topologies and deferred residual pages.
    while open_heap:
        rem_all = deadline - time.monotonic()
        if rem_all <= 0.01:
            any_unknown = True
            for lb_v, _, _, _ in open_heap:
                open_lbs.append(lb_v)
            open_heap.clear()
            break
        _, _, _, cur_node = heapq.heappop(open_heap)
        if best is not None and cur_node.lower_bound >= best_primal - 1e-6:
            closed_lbs.append(cur_node.lower_bound)
            pruned.append(
                PrunedCandidate(
                    f"nest_{cur_node.nest_idx}",
                    "benders_bound_prune",
                    f"{cur_node.lower_bound:.4f}>={best_primal:.4f}",
                )
            )
            continue
        n_competing = sum(
            1 for lb_v, _, _, _ in open_heap if best is None or lb_v < best_primal - 1e-6
        )
        slice_s = rem_all if n_competing == 0 else rem_all * 0.65
        err = process_node(cur_node, slice_s)
        if err is not None:
            return err

    all_lbs = (*closed_lbs, *open_lbs)
    if best is not None:
        l_global = min(all_lbs) if all_lbs else 0.0
        if l_global > best_primal + 1e-6:
            return ModelInvalid(
                f"bound inversion: global dual {l_global} > primal {best_primal}"
            )
        unresolved_open = [lb for lb in open_lbs if lb <= best_primal + 1e-4]
        is_opt = (
            best.optimal
            and not unresolved_open
            and abs(best_primal - l_global) <= 1e-4
        )
        return replace(
            best,
            dual_lower=l_global,
            primal_upper=best_primal,
            optimal=is_opt,
            pruned=tuple(pruned),
        )
    if any_unknown or open_lbs:
        return Unknown(lower_bound=min(open_lbs) if open_lbs else 0.0)
    return ProvenInfeasible(
        reasons=tuple(dict.fromkeys(infeas_reasons)) or ("all_nests_infeasible",)
    )


def solve_region(
    source: sc.ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    budget: Duration,
) -> RegionOutcome:
    """Solves one single-regime `envelope` over all legal `LoopNest`s via Benders B&B."""
    return solve_nests(source, visa, NestQuery(envelope, resolve_target(target), budget))
