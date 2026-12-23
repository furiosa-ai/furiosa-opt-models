"""Logic-Based Benders Decomposition orchestrator preserving exact `L <= OPT <= U`."""

from __future__ import annotations

import heapq
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from .benders_master import (
    MasterChoice,
    MasterInfeasible,
    MasterInvalid,
    MasterSolved,
    MasterUnknown,
    build_master,
    solve_master,
)
from .benders_sub import (
    Stage2Bounded,
    Stage2Infeasible,
    Stage2Invalid,
    Stage2Optimal,
    Stage2Unknown,
    solve_fixed_timing,
)
from .protocol import ProgramLike
from .schema import (
    Bounded,
    ModelInvalid,
    Optimal,
    Outcome,
    ProvenInfeasible,
    SolvedTiming,
    SolvedWitness,
    Unknown,
)

__all__ = ["BendersStats", "solve_benders"]

OpT = TypeVar("OpT", bound=int)
EdgeT = TypeVar("EdgeT", bound=int)
SolT = TypeVar("SolT")


@dataclass(frozen=True, slots=True)
class BendersStats:
    """Telemetry recorded by one `solve_benders` invocation."""

    iterations: int
    nogood_cuts: int
    opt_cuts: int
    master_s: float
    sub_s: float
    open_nodes: int


def solve_benders(
    program: ProgramLike[OpT, EdgeT, SolT],
    budget: float = 5.0,
    *,
    deadline: float | None = None,
    validator: Callable[[SolT], bool] | None = None,
    stats: list[BendersStats] | None = None,
) -> Outcome[SolT]:
    """Solves `program` via exact Logic-Based Benders Decomposition (`L <= OPT <= U`)."""
    if program.unresolved_counts:
        oob = tuple(
            x for x in program.unresolved_counts if x.startswith("RuntimeCountOutOfBounds:")
        )
        if oob:
            return ModelInvalid(", ".join(oob))
        return ModelInvalid(f"RuntimeCountUnsupported: {', '.join(program.unresolved_counts)}")
    vars_p, params, obj = program.variables, program.parameters, program.objective
    n_shapes = len(params.shapes)
    if n_shapes == 0:
        return ModelInvalid("program has zero corner shapes")
    if len(params.horizons) != n_shapes or len(obj.target_ticks) != n_shapes:
        return ModelInvalid("horizons/targets length mismatch with shapes")
    op_ids = tuple(int(oid) for oid in vars_p.op_ids)
    if not op_ids:
        for c in program.constraints:
            if c.constraint_kind == "capacity":
                load = sum(d.amount for d in c.demands if d.amount > 0 and d.guard.unconditional)
                if load > c.limit:
                    return ProvenInfeasible((f"cap_r{c.resource}_s{c.shape}",))
        timings = tuple(SolvedTiming(s, 0, {}, {}) for s in range(n_shapes))
        sol = program.build_solution(SolvedWitness({}, {}, {}, timings))
        return Optimal(sol, 0.0, 0.0)

    now0 = time.monotonic()
    eff_dl = (
        min(now0 + max(0.0, budget), deadline)
        if deadline is not None
        else now0 + max(0.0, budget)
    )
    scale = max(1, obj.scale)

    t_m0 = time.monotonic()
    built = build_master(program)
    master_s = time.monotonic() - t_m0
    if isinstance(built, ProvenInfeasible | ModelInvalid):
        return built
    master = built

    best_sol: SolT | None = None
    best_u_z: int | None = None
    best_ties_opt = False
    best_tie_key: tuple[int, int] | None = None
    unproved_tie_zs: set[int] = set()
    solved_opt_z: list[int] = []
    open_heap: list[tuple[int, int, MasterChoice]] = []
    master_dual_z = master.analytic_lb_z
    master_exhausted = False
    infeas_reasons: list[str] = []
    seq_ctr = 0
    iterations = 0
    sub_s = 0.0
    tried_base_seed = False
    probed_fast: set[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = set()

    def make_fast_method_choice(ch: MasterChoice) -> MasterChoice | None:
        raw_by = {int(o): o for o in vars_p.op_ids}
        new_m = dict(ch.methods)
        changed = False
        for oid in op_ids:
            fid = master.fold_of[oid]
            tv = ch.tiles[fid] if fid is not None else 0
            lu, ho = ch.layouts[oid], ch.hoists[oid]
            tbl = params.op_costs[raw_by[oid]]
            cur_mu = ch.methods[oid]
            cur_key = (tv, lu, cur_mu, ho)
            if cur_key not in tbl:
                continue
            cur_dur = sum(c.duration_ticks for c in tbl[cur_key])
            cur_sub = int(
                any(rid == 1 and amt > 0 for c in tbl[cur_key] for rid, amt in c.resource_demands)
            )
            best_mu, best_key = cur_mu, (cur_dur, cur_sub, cur_mu)
            for (tk, lk, mk, hk), scs in tbl.items():
                if tk != tv or lk != lu or hk != ho:
                    continue
                d_k = sum(c.duration_ticks for c in scs)
                sub_k = int(
                    any(rid == 1 and amt > 0 for c in scs for rid, amt in c.resource_demands)
                )
                cand_key = (d_k, sub_k, mk)
                if cand_key < best_key:
                    best_mu, best_key = mk, cand_key
            if best_mu != cur_mu:
                new_m[oid] = best_mu
                changed = True
        new_e = dict(ch.edges)
        for ed in vars_p.tensor.edges:
            eid = int(ed.id)
            if eid not in ch.edges:
                continue
            u_i = int(ed.producer) if ed.producer is not None else None
            lu_e = 0 if u_i is None else ch.layouts[u_i]
            lw_e = ch.layouts[int(ed.consumer)]
            plans = ed.plans.get((lu_e, lw_e), ())
            if len(plans) <= 1:
                continue
            fid = None if u_i is None else master.fold_of.get(u_i)
            if fid is None and u_i is not None:
                fid = master.fold_of.get(int(ed.consumer))
            e_tv = ch.tiles[fid] if fid is not None else 0
            ec_map = params.edge_costs.get(ed.id, {})
            cur_pi = ch.edges[eid]
            if (e_tv, lu_e, lw_e, cur_pi) not in ec_map:
                continue
            cur_ec = ec_map[(e_tv, lu_e, lw_e, cur_pi)]
            cur_ed = sum(c.duration_ticks for c in cur_ec)
            cur_es = int(
                any(rid == 1 and amt > 0 for c in cur_ec for rid, amt in c.resource_demands)
            )
            best_pi, best_ek = cur_pi, (cur_ed, cur_es, cur_pi)
            for pi in range(len(plans)):
                if (e_tv, lu_e, lw_e, pi) not in ec_map:
                    continue
                ec_p = ec_map[(e_tv, lu_e, lw_e, pi)]
                ed_p = sum(c.duration_ticks for c in ec_p)
                es_p = int(
                    any(rid == 1 and amt > 0 for c in ec_p for rid, amt in c.resource_demands)
                )
                if (ed_p, es_p, pi) < best_ek:
                    best_pi, best_ek = pi, (ed_p, es_p, pi)
            if best_pi != cur_pi:
                new_e[eid] = best_pi
                changed = True
        return MasterChoice(ch.tiles, ch.layouts, new_m, ch.hoists, new_e) if changed else None

    def try_fast_probe(ch: MasterChoice) -> None:
        nonlocal sub_s, seq_ctr
        fp_key = (tuple(sorted(ch.tiles.items())), tuple(sorted(ch.layouts.items())))
        if fp_key in probed_fast:
            return
        probed_fast.add(fp_key)
        fast_ch = make_fast_method_choice(ch)
        if fast_ch is None:
            return
        rem_f = eff_dl - time.monotonic()
        if rem_f <= 0.5:
            return
        ts_f = time.monotonic()
        sf_res = solve_fixed_timing(program, fast_ch, min(rem_f * 0.45, 7.0), deadline=eff_dl)
        sub_s += time.monotonic() - ts_f
        if isinstance(sf_res, Stage2Optimal | Stage2Bounded) and (
            validator is None or validator(sf_res.solution)
        ):
            update_best(
                sf_res.solution,
                sf_res.z_val,
                isinstance(sf_res, Stage2Optimal) and sf_res.ties_optimal,
                sf_res.tie_key,
            )
            if isinstance(sf_res, Stage2Bounded):
                f_lb = max(master_dual_z, sf_res.dual_z)
                if best_u_z is None or f_lb <= best_u_z:
                    seq_ctr += 1
                    heapq.heappush(open_heap, (f_lb, seq_ctr, fast_ch))

    def update_best(sol: SolT, q_z: int, ties_opt: bool, tie_key: tuple[int, int]) -> None:
        nonlocal best_sol, best_u_z, best_ties_opt, best_tie_key
        if (
            best_u_z is None
            or q_z < best_u_z
            or (
                q_z == best_u_z
                and (
                    best_tie_key is None
                    or tie_key < best_tie_key
                    or (tie_key == best_tie_key and ties_opt and not best_ties_opt)
                )
            )
        ):
            best_u_z, best_sol, best_ties_opt, best_tie_key = q_z, sol, ties_opt, tie_key

    def make_base_choice(tile_order: str = "max") -> MasterChoice | None:
        tiles_b: dict[int, int] = {}
        layouts_b = {oid: 0 for oid in op_ids}
        methods_b = {oid: 0 for oid in op_ids}
        hoists_b = {oid: False for oid in op_ids}
        raw_by = {int(o): o for o in vars_p.op_ids}
        for fid, dom in master.fold_domains.items():
            s_dom = sorted(dom)
            if tile_order == "max":
                ordered_dom = list(reversed(s_dom))
            elif tile_order == "mid":
                mid_i = len(s_dom) // 2
                ordered_dom = [*reversed(s_dom[: mid_i + 1]), *s_dom[mid_i + 1 :]]
            else:
                ordered_dom = s_dom
            picked = next(
                (
                    tv
                    for tv in ordered_dom
                    if all(
                        (tv, 0, 0, False) in params.op_costs[raw_by[oid]]
                        for oid in op_ids
                        if master.fold_of[oid] == fid
                    )
                ),
                None,
            )
            if picked is None:
                return None
            tiles_b[fid] = picked
        for oid in op_ids:
            fid = master.fold_of[oid]
            tv = tiles_b[fid] if fid is not None else 0
            if (tv, 0, 0, False) not in params.op_costs[raw_by[oid]]:
                return None
        for oid in op_ids:
            fid = master.fold_of[oid]
            tv = tiles_b[fid] if fid is not None else 0
            cost_tbl = params.op_costs[raw_by[oid]]
            base_dur = max(c.duration_ticks for c in cost_tbl[(tv, 0, 0, False)])
            if base_dur <= 0 or len(vars_p.tensor.layouts[raw_by[oid]]) <= 1:
                continue
            best_lu, best_tot = 0, base_dur
            for lu in range(1, len(vars_p.tensor.layouts[raw_by[oid]])):
                if (tv, lu, 0, False) not in cost_tbl:
                    continue
                cand_dur = max(c.duration_ticks for c in cost_tbl[(tv, lu, 0, False)])
                if cand_dur * 2 >= base_dur:
                    continue
                edge_add = 0
                ok_lu = True
                for ed in vars_p.tensor.edges:
                    if int(ed.consumer) != oid and (ed.producer is None or int(ed.producer) != oid):
                        continue
                    lu_e = (
                        0
                        if ed.producer is None
                        else (lu if int(ed.producer) == oid else layouts_b[int(ed.producer)])
                    )
                    lw_e = lu if int(ed.consumer) == oid else layouts_b[int(ed.consumer)]
                    if (lu_e, lw_e) not in ed.plans:
                        continue
                    plans = ed.plans[(lu_e, lw_e)]
                    if not plans:
                        ok_lu = False
                        break
                    e_fid = None if ed.producer is None else master.fold_of.get(int(ed.producer))
                    if e_fid is None and ed.producer is not None:
                        e_fid = master.fold_of.get(int(ed.consumer))
                    e_tv = tiles_b[e_fid] if e_fid is not None else 0
                    ec_map = params.edge_costs.get(ed.id, {})
                    min_ed = min(
                        (
                            max(c.duration_ticks for c in ec_map[(e_tv, lu_e, lw_e, pi)])
                            for pi in range(len(plans))
                            if (e_tv, lu_e, lw_e, pi) in ec_map
                        ),
                        default=-1,
                    )
                    if min_ed < 0:
                        ok_lu = False
                        break
                    edge_add += min_ed
                tot = cand_dur + edge_add
                if ok_lu and tot < best_tot and tot * 2 < base_dur:
                    best_lu, best_tot = lu, tot
            layouts_b[oid] = best_lu
        edges_b: dict[int, int] = {}
        for ed in vars_p.tensor.edges:
            lu_e = 0 if ed.producer is None else layouts_b[int(ed.producer)]
            lw_e = layouts_b[int(ed.consumer)]
            if (lu_e, lw_e) in ed.plans:
                plans = ed.plans[(lu_e, lw_e)]
                if not plans:
                    return None
                e_fid = None if ed.producer is None else master.fold_of.get(int(ed.producer))
                if e_fid is None and ed.producer is not None:
                    e_fid = master.fold_of.get(int(ed.consumer))
                e_tv = tiles_b[e_fid] if e_fid is not None else 0
                ec_map = params.edge_costs.get(ed.id, {})
                best_pi = min(
                    (
                        (max(c.duration_ticks for c in ec_map[(e_tv, lu_e, lw_e, pi)]), pi)
                        for pi in range(len(plans))
                        if (e_tv, lu_e, lw_e, pi) in ec_map
                    ),
                    default=(0, 0),
                )[1]
                edges_b[int(ed.id)] = best_pi
        return MasterChoice(tiles_b, layouts_b, methods_b, hoists_b, edges_b)

    def try_seed(choice_skip: MasterChoice | None = None) -> None:
        nonlocal tried_base_seed, sub_s
        if best_sol is not None or tried_base_seed:
            return
        tried_base_seed = True
        seen_t: set[tuple[tuple[int, int], ...]] = set()
        if choice_skip is not None:
            seen_t.add(tuple(sorted(choice_skip.tiles.items())))
        for idx_s, t_order in enumerate(("mid", "max", "min")):
            rem_seed = eff_dl - time.monotonic()
            if rem_seed <= 0.25:
                return
            base_ch = make_base_choice(tile_order=t_order)
            if base_ch is None or base_ch == choice_skip:
                continue
            t_key = tuple(sorted(base_ch.tiles.items()))
            if t_key in seen_t:
                continue
            seen_t.add(t_key)
            cap_s = min(rem_seed * 0.45, 1.5) if idx_s < 2 else min(rem_seed, 2.0)
            ts_b = time.monotonic()
            sb_res = solve_fixed_timing(program, base_ch, cap_s, deadline=eff_dl)
            sub_s += time.monotonic() - ts_b
            if isinstance(sb_res, Stage2Optimal | Stage2Bounded) and (
                validator is None or validator(sb_res.solution)
            ):
                update_best(
                    sb_res.solution,
                    sb_res.z_val,
                    isinstance(sb_res, Stage2Optimal) and sb_res.ties_optimal,
                    sb_res.tie_key,
                )
                return

    def record_stats() -> None:
        if stats is not None:
            stats.append(
                BendersStats(
                    iterations=iterations,
                    nogood_cuts=master.nogood_cuts,
                    opt_cuts=master.opt_cuts,
                    master_s=master_s,
                    sub_s=sub_s,
                    open_nodes=len(open_heap),
                )
            )

    while time.monotonic() < eff_dl - 0.003:
        open_min = open_heap[0][0] if open_heap else None
        master_rem = None if master_exhausted else master_dual_z
        rem_lbs = [x for x in (master_rem, open_min) if x is not None]
        if best_u_z is not None and (not rem_lbs or min(rem_lbs) > best_u_z):
            break
        if master_exhausted and not open_heap:
            break

        iterations += 1
        use_master = (not master_exhausted) and (open_min is None or master_dual_z <= open_min)
        if use_master:
            rem = eff_dl - time.monotonic()
            if rem <= 0.003:
                break
            m_b = min(rem, max(0.01, min(2.5, rem * 0.25)))
            tm = time.monotonic()
            m_res = solve_master(master, m_b)
            master_s += time.monotonic() - tm
            match m_res:
                case MasterInvalid(reason=reason):
                    record_stats()
                    return ModelInvalid(reason)
                case MasterInfeasible(reasons=rs):
                    master_exhausted = True
                    infeas_reasons.extend(rs)
                    continue
                case MasterUnknown(dual_z=dz):
                    master_dual_z = max(master_dual_z, dz)
                    try_seed()
                    break
                case MasterSolved(choice=choice, z_val=z_m, dual_z=dz, optimal=m_opt):
                    if dz > z_m:
                        record_stats()
                        return ModelInvalid(f"master bound inversion: {dz} > {z_m}")
                    choice_lb = z_m if m_opt else dz
                    master_dual_z = max(master_dual_z, dz)
                    if best_u_z is not None and master_dual_z > best_u_z and (
                        open_min is None or open_min > best_u_z
                    ):
                        break
                    rem2 = eff_dl - time.monotonic()
                    if rem2 <= 0.003:
                        break
                    is_unique = len(master.decision_lits(choice)) == 0
                    if is_unique:
                        sub_b = rem2
                    elif best_sol is None:
                        sub_b = min(rem2, max(0.05, min(4.0, rem2 * 0.5)))
                    else:
                        sub_b = min(rem2, max(0.05, rem2 * 0.78))
                    ts = time.monotonic()
                    s_res = solve_fixed_timing(program, choice, sub_b, deadline=eff_dl)
                    sub_s += time.monotonic() - ts
                    match s_res:
                        case Stage2Invalid(reason=reason):
                            record_stats()
                            return ModelInvalid(reason)
                        case Stage2Infeasible(reasons=rs):
                            infeas_reasons.extend(rs)
                            if not master.add_nogood(choice):
                                master_exhausted = True
                        case Stage2Optimal(
                            solution=sol, z_val=q_z, ties_optimal=ties_opt, tie_key=t_key
                        ):
                            if choice_lb > q_z:
                                record_stats()
                                msg = f"master relaxation invalid: {choice_lb} > stage2 opt {q_z}"
                                return ModelInvalid(msg)
                            if validator is not None and not validator(sol):
                                record_stats()
                                return ModelInvalid("stage2 witness failed check_solution")
                            solved_opt_z.append(q_z)
                            if not ties_opt:
                                unproved_tie_zs.add(q_z)
                            update_best(sol, q_z, ties_opt, t_key)
                            try_fast_probe(choice)
                            if not master.add_nogood(choice):
                                master_exhausted = True
                        case Stage2Bounded(
                            solution=sol, z_val=u_z, dual_z=sub_dz, tie_key=t_key
                        ):
                            if sub_dz > u_z:
                                record_stats()
                                return ModelInvalid(f"stage2 bound inversion: {sub_dz} > {u_z}")
                            if choice_lb > u_z:
                                record_stats()
                                msg = f"master relaxation invalid: {choice_lb} > stage2 ub {u_z}"
                                return ModelInvalid(msg)
                            if validator is not None and not validator(sol):
                                record_stats()
                                return ModelInvalid("stage2 witness failed check_solution")
                            update_best(sol, u_z, False, t_key)
                            try_fast_probe(choice)
                            safe_lb = max(choice_lb, sub_dz)
                            if best_u_z is not None and safe_lb > best_u_z:
                                solved_opt_z.append(safe_lb)
                                if not master.add_nogood(choice):
                                    master_exhausted = True
                            elif safe_lb > choice_lb and not is_unique:
                                master.add_optimality_cut(choice, safe_lb)
                            else:
                                seq_ctr += 1
                                heapq.heappush(open_heap, (safe_lb, seq_ctr, choice))
                                if not master.defer_choice(choice):
                                    master_exhausted = True
                        case Stage2Unknown(dual_z=sub_dz):
                            safe_lb = max(choice_lb, sub_dz)
                            seq_ctr += 1
                            heapq.heappush(open_heap, (safe_lb, seq_ctr, choice))
                            if not master.defer_choice(choice):
                                master_exhausted = True
                            try_seed(choice)
        else:
            old_lb, _, choice = heapq.heappop(open_heap)
            if best_u_z is not None and old_lb > best_u_z:
                solved_opt_z.append(old_lb)
                continue
            rem2 = eff_dl - time.monotonic()
            if rem2 <= 0.003:
                seq_ctr += 1
                heapq.heappush(open_heap, (old_lb, seq_ctr, choice))
                break
            ts = time.monotonic()
            s_res = solve_fixed_timing(program, choice, rem2, deadline=eff_dl)
            sub_s += time.monotonic() - ts
            match s_res:
                case Stage2Invalid(reason=reason):
                    record_stats()
                    return ModelInvalid(reason)
                case Stage2Infeasible(reasons=rs):
                    infeas_reasons.extend(rs)
                case Stage2Optimal(
                    solution=sol, z_val=q_z, ties_optimal=ties_opt, tie_key=t_key
                ):
                    if old_lb > q_z:
                        record_stats()
                        return ModelInvalid(f"open bound inversion: {old_lb} > {q_z}")
                    if validator is not None and not validator(sol):
                        record_stats()
                        return ModelInvalid("stage2 witness failed check_solution")
                    solved_opt_z.append(q_z)
                    if not ties_opt:
                        unproved_tie_zs.add(q_z)
                    update_best(sol, q_z, ties_opt, t_key)
                case Stage2Bounded(solution=sol, z_val=u_z, dual_z=sub_dz, tie_key=t_key):
                    if sub_dz > u_z:
                        record_stats()
                        return ModelInvalid(f"stage2 bound inversion: {sub_dz} > {u_z}")
                    if old_lb > u_z:
                        record_stats()
                        return ModelInvalid(f"open bound inversion: {old_lb} > {u_z}")
                    if validator is not None and not validator(sol):
                        record_stats()
                        return ModelInvalid("stage2 witness failed check_solution")
                    update_best(sol, u_z, False, t_key)
                    safe_lb = max(old_lb, sub_dz)
                    if best_u_z is not None and safe_lb > best_u_z:
                        solved_opt_z.append(safe_lb)
                    else:
                        seq_ctr += 1
                        heapq.heappush(open_heap, (safe_lb, seq_ctr, choice))
                case Stage2Unknown(dual_z=sub_dz):
                    seq_ctr += 1
                    heapq.heappush(open_heap, (max(old_lb, sub_dz), seq_ctr, choice))
                    break

    record_stats()
    cover_lbs: list[int] = list(solved_opt_z)
    if not master_exhausted:
        cover_lbs.append(master_dual_z)
    for lb_v, _, _ in open_heap:
        cover_lbs.append(lb_v)

    if best_sol is None or best_u_z is None:
        if master_exhausted and not open_heap:
            return ProvenInfeasible(tuple(dict.fromkeys(infeas_reasons)) or ("benders_infeasible",))
        l_z = min(cover_lbs) if cover_lbs else 0
        return Unknown(l_z / scale)

    l_z = min(cover_lbs) if cover_lbs else 0
    if l_z > best_u_z:
        return ModelInvalid(f"bound inversion: L={l_z / scale} > U={best_u_z / scale}")
    dual = l_z / scale
    primal = best_u_z / scale
    has_unproved_tie = (
        (not master_exhausted and master_dual_z <= best_u_z)
        or any(lb_v <= best_u_z for lb_v, _, _ in open_heap)
        or any(uz <= best_u_z for uz in unproved_tie_zs)
    )
    if l_z == best_u_z and best_ties_opt and not has_unproved_tie:
        return Optimal(best_sol, dual, primal)
    return Bounded(best_sol, dual, primal)
