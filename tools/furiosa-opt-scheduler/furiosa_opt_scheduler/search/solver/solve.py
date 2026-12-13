"""Flat and hierarchical certified solvers delegating search to OR-Tools CP-SAT."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence

from ...ir import program as pr
from ...machine.spec import Machine
from ..proof import cert as ct
from ..proof.bound import compute_engine_lbs, compute_timeline_lb
from ..proof.replay import check_duplicate_names, replay_program_primal
from ..space.cuts import CutCandidate, DominanceWitness
from .cpsat import SolveBudget
from .cpsat_constraints import enforce_global_code_budget
from .polish import polish_region, solve_region_cpsat
from .regions import CarryPair, RegionPlan, build_regions
from .repair import fallback_feasible, repair_sram_liveness
from .seam import FLAT_CHUNK_LIMIT, polish_seams, run_failfast, solve_chunked, wrap_hier_cert


def solve_flat_exact(
    program: pr.Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    max_plans: int = 2000,
    max_expansions: int = 5000,
    witnesses: Sequence[DominanceWitness] = (),
    chips: int = 1,
    order_mode: str = "dag",
    carry_limits: Mapping[int, int] | None = None,
    carry_pairs: Sequence[CarryPair] = (),
    skip_timeline_lb: bool = False,
    time_limit_s: float | None = None,
) -> ct.ProofCertificate:
    _ = (max_plans, max_expansions)
    if errs := check_duplicate_names(domains):
        raise pr.SsaError("; ".join(errs))
    ops = program.all_ops()
    ir_ord = tuple(o.name for o in ops)
    if not ops:
        fm: pr.FrozenMapping[str, str] = pr.FrozenMapping()
        tail0 = (tuple(witnesses), False, chips, None, order_mode)
        return ct.ProofCertificate(program.name, fm, 0.0, 0.0, pr.FrozenMapping(), (), (), *tail0)
    elbs = compute_engine_lbs(program, ops, domains, machine)
    tl_lb = (
        0.0
        if skip_timeline_lb
        else compute_timeline_lb(program, domains, machine, order_mode=order_mode)
    )
    tlm = "timeline" if order_mode == "dag" else "timeline_fixed"
    duals = tuple(ct.DualProof(k, v) for k, v in elbs.items())
    if not skip_timeline_lb:
        duals = (*duals, ct.DualProof(tlm, tl_lb))
    dual_lb = max(max(elbs.values(), default=0.0), tl_lb)
    tl_s = (
        time_limit_s
        if time_limit_s is not None
        else (1.0 if len(ops) > 20 else (0.8 if len(ops) > 8 else 0.5))
    )
    budget = SolveBudget(time_limit_s=tl_s)
    bc, bo, bb, bu = None, ir_ord, {}, float("inf")
    if len(ops) > FLAT_CHUNK_LIMIT:
        bc = solve_chunked(
            program, ops, domains, machine, carry_limits=carry_limits, time_limit_s=tl_s
        )
        res = replay_program_primal(program, bc, domains, machine)
        bu = res.timeline.makespan_us if (res.timeline is not None and not res.errors) else bu
    else:
        for slim in (machine.sram_pages, max(1, machine.sram_pages - 4)):
            out = solve_region_cpsat(
                program,
                ops,
                domains,
                machine,
                order_mode=order_mode,
                carry_limits=carry_limits,
                carry_pairs=carry_pairs,
                budget=budget,
                sram_cap=slim,
            )
            if out is None:
                continue
            res = replay_program_primal(
                program,
                out.chosen,
                domains,
                machine,
                op_order=out.op_order,
                edge_bridges=out.edge_bridges or None,
            )
            if res.timeline is not None and not res.errors and res.timeline.makespan_us < bu:
                bc, bo, bb, bu = (
                    out.chosen,
                    out.op_order,
                    out.edge_bridges,
                    res.timeline.makespan_us,
                )
                break
            if any("peak SRAM liveness" in e for e in res.errors):
                if rep := repair_sram_liveness(
                    program, ops, out.chosen, out.op_order, domains, machine, carry_limits
                ):
                    if rep[1] < bu:
                        bc, bo, bb, bu = rep[0], out.op_order, {}, rep[1]
                        break
        if bc is None:
            bc, bu = fallback_feasible(program, ops, domains, machine, carry_limits)
        bc, bb, bu = polish_region(
            program,
            ops,
            bc,
            bo,
            bb,
            domains,
            machine,
            carry_limits,
            carry_pairs=carry_pairs,
            max_iters=2,
        )
        if carry_pairs:
            res_s = replay_program_primal(
                program, bc, domains, machine, op_order=bo, edge_bridges=bb or None
            )
            if res_s.timeline is not None and not res_s.errors:
                bu = res_s.timeline.makespan_us
    lb0 = bu if dual_lb > bu and dual_lb <= bu + 1e-4 else dual_lb
    co, cb = (None if bo == ir_ord else bo), (pr.FrozenMapping(bb) if bb else None)
    head = (program.name, pr.FrozenMapping(bc), lb0, bu, pr.FrozenMapping(elbs), duals)
    tail = ((ct.LeafRecord((), lb0, "pruned"),), tuple(witnesses), False, chips, co, order_mode, cb)
    return ct.ProofCertificate(*head, *tail, active_lower_bound_us=lb0)


def solve_hierarchical_exact(
    program: pr.Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    max_plans: int = 2000,
    max_expansions: int = 5000,
    witnesses: Sequence[DominanceWitness] = (),
    chips: int = 1,
    order_mode: str = "dag",
    time_limit_s: float | None = None,
) -> ct.HierarchicalCertificate:
    if errs := check_duplicate_names(domains):
        raise pr.SsaError("; ".join(errs))
    multi = len(program.nodes) > 1 or any(
        isinstance(n, pr.Fold) and n.count > 1 for n in program.nodes
    )
    specs, fallbacks = build_regions(program, domains)

    def run_spec(sp: RegionPlan, cancel: threading.Event) -> ct.ProofCertificate:
        if cancel.is_set():
            raise pr.SsaError("cancelled after sibling region failure")
        sub_d = {o.name: domains[o.name] for o in sp.fops}
        if sp.sub.has_hierarchy():
            hc = solve_hierarchical_exact(
                sp.sub,
                sub_d,
                machine,
                max_plans=max_plans,
                max_expansions=max_expansions,
                chips=chips,
                order_mode=order_mode,
                time_limit_s=time_limit_s,
            )
            return wrap_hier_cert(hc, chips, order_mode)
        return solve_flat_exact(
            sp.sub,
            sub_d,
            machine,
            max_plans=max_plans,
            max_expansions=max_expansions,
            chips=chips,
            order_mode=order_mode,
            carry_limits=sp.clim,
            carry_pairs=sp.carry_pairs,
            skip_timeline_lb=multi,
            time_limit_s=time_limit_s,
        )

    certs = run_failfast(run_spec, specs, max_workers=8)

    regions, comb_c, comb_b, ord_p, any_ro = [], {}, {}, [], False
    outer_e = {e.value: 0.0 for e in (pr.Engine.MAIN, pr.Engine.DMA, pr.Engine.COLLECTIVE)}
    active_e = dict(outer_e)
    for sp, c in zip(specs, certs, strict=True):
        regions.append(ct.RegionCertificate(sp.name, sp.kind, sp.trips, sp.arm, c))
        comb_c.update(c.chosen.to_dict())
        if c.edge_bridges:
            comb_b.update(c.edge_bridges.to_dict())
        any_ro = any_ro or (c.op_order is not None)
        ord_p.extend(c.op_order if c.op_order is not None else [o.name for o in sp.fops])
        for k in outer_e:
            outer_e[k] += c.engine_lbs.get(k, 0.0) * sp.trips
            active_e[k] += c.engine_lbs.get(k, 0.0) * sp.active_trips
    for op_nm, cn in fallbacks.items():
        comb_c.setdefault(op_nm, cn)

    c_ord = tuple(dict.fromkeys(ord_p)) if any_ro else None
    c_br = pr.FrozenMapping(comb_b) if comb_b else None
    comb_c = enforce_global_code_budget(
        program.all_ops(), comb_c, domains, machine.pe_code_budget_bytes
    )
    out = replay_program_primal(
        program, comb_c, domains, machine, op_order=c_ord, edge_bridges=c_br
    )
    if (out.timeline is None or out.errors) and (c_ord is not None or c_br is not None):
        fixed_out = replay_program_primal(program, comb_c, domains, machine, edge_bridges=c_br)
        if fixed_out.timeline is not None and not fixed_out.errors:
            c_ord, out = None, fixed_out
        elif c_br is not None:
            no_br = replay_program_primal(program, comb_c, domains, machine)
            if no_br.timeline is not None and not no_br.errors:
                c_ord, c_br, out = None, None, no_br
    if (out.timeline is None or out.errors) and any("peak SRAM liveness" in e for e in out.errors):
        if rep := repair_sram_liveness(
            program, program.all_ops(), comb_c, c_ord, domains, machine, None
        ):
            comb_c, c_br = rep[0], None
            out = replay_program_primal(program, comb_c, domains, machine, op_order=c_ord)
    if out.timeline is None or out.errors:
        c_ord, c_br = None, None
        comb_c, _ = fallback_feasible(program, program.all_ops(), domains, machine)
        out = replay_program_primal(program, comb_c, domains, machine)
        if out.timeline is None or out.errors:
            raise pr.SsaError(
                f"hierarchical primal illegal for {program.name!r}: {'; '.join(out.errors)}"
            )
    if len(specs) > 1:
        seamed = polish_seams(
            program, [sp.fops for sp in specs], comb_c, c_ord, c_br, domains, machine, out
        )
        comb_c, c_br, out = seamed.chosen, seamed.bridges, seamed.outcome
    assert out.timeline is not None

    tl_lb = compute_timeline_lb(program, domains, machine, order_mode=order_mode)
    act_tl = compute_timeline_lb(
        program, domains, machine, order_mode=order_mode, active_guards=True
    )
    ub = out.timeline.makespan_us
    olb = ub if tl_lb > ub and tl_lb <= ub + 1e-4 else tl_lb
    act_lb = max(olb, act_tl, max(active_e.values(), default=0.0))
    if act_lb > ub and act_lb <= ub + 1e-4:
        act_lb = ub
    head = (program.name, pr.FrozenMapping(comb_c), olb, ub)
    tail = (pr.FrozenMapping(outer_e), tuple(regions), tuple(witnesses), False, chips)
    return ct.HierarchicalCertificate(
        *head, *tail, c_ord, order_mode, c_br, active_lower_bound_us=act_lb
    )
