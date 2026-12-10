"""Flat and hierarchical certified solvers delegating search to OR-Tools CP-SAT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ...ir import program as pr
from ...machine.spec import Machine
from ..proof import cert as ct
from ..proof.bound import compute_engine_lbs, compute_timeline_lb
from ..proof.replay import check_duplicate_names, replay_program_primal
from ..space.cuts import CutCandidate, DominanceWitness
from .cpsat import SolveBudget
from .cpsat_constraints import enforce_global_code_budget
from .polish import polish_region, solve_region_cpsat
from .repair import fallback_feasible, repair_sram_liveness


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
    for slim in (machine.sram_pages, max(1, machine.sram_pages - 4)):
        out = solve_region_cpsat(
            program,
            ops,
            domains,
            machine,
            order_mode=order_mode,
            carry_limits=carry_limits,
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
            bc, bo, bb, bu = out.chosen, out.op_order, out.edge_bridges, res.timeline.makespan_us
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
        program, ops, bc, bo, bb, domains, machine, carry_limits, max_iters=2
    )
    lb0 = bu if dual_lb > bu and dual_lb <= bu + 1e-4 else dual_lb
    co, cb = (None if bo == ir_ord else bo), (pr.FrozenMapping(bb) if bb else None)
    head = (program.name, pr.FrozenMapping(bc), lb0, bu, pr.FrozenMapping(elbs), duals)
    tail = ((ct.LeafRecord((), lb0, "pruned"),), tuple(witnesses), False, chips, co, order_mode, cb)
    return ct.ProofCertificate(*head, *tail)


@dataclass(frozen=True, slots=True)
class RegionSpec:
    name: str
    kind: str
    trips: int
    arm: int | None
    fops: Sequence[pr.Op]
    sub: pr.Program
    clim: Mapping[int, int] | None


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
    specs: list[RegionSpec] = []
    fallbacks: dict[str, str] = {}
    top_ops: list[pr.Op] = []
    meta = (program.tensors, program.counts, program.source_kind, program.chips_hint)

    def add(
        rname: str,
        kind: str,
        cnt: int,
        arm: int | None,
        nodes: Sequence[pr.Node],
        ins: Sequence[int],
        outs: Sequence[int],
        clim: Mapping[int, int] | None = None,
    ) -> None:
        if fops := pr.collect_ops(nodes):
            sub = pr.Program(rname, tuple(ins), tuple(outs), tuple(fops), *meta)
            specs.append(RegionSpec(rname, kind, cnt, arm, fops, sub, clim))

    def flush(tag: int) -> None:
        if top_ops:
            add(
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
            cl = (
                dict.fromkeys(node.carry_out, node.max_back_edge_pages) if node.count >= 2 else None
            )
            add(node.name, "fold", node.count, None, node.body, node.carry_in, node.carry_out, cl)
        elif isinstance(node, pr.Branch):
            ai = node.active_arm if node.active_arm is not None else 0
            arm_n = node.arms[ai]
            add(f"{node.name}.{arm_n.name}", "branch", 1, ai, arm_n.body, (), arm_n.outputs)
            for oi, other in enumerate(node.arms):
                if oi != ai:
                    for op in pr.collect_ops(other.body):
                        fallbacks.setdefault(op.name, domains[op.name][0].name)
        elif isinstance(node, pr.Window):
            wb = (*node.prologue, *node.body, *node.epilogue)
            add(node.name, "window", 1, None, wb, (), node.outputs)
    flush(len(program.nodes))

    def run_spec(sp: RegionSpec) -> ct.ProofCertificate:
        sub_d = {o.name: domains[o.name] for o in sp.fops}
        return solve_flat_exact(
            sp.sub,
            sub_d,
            machine,
            max_plans=max_plans,
            max_expansions=max_expansions,
            chips=chips,
            order_mode=order_mode,
            carry_limits=sp.clim,
            skip_timeline_lb=multi,
            time_limit_s=time_limit_s,
        )

    if len(specs) > 1:
        with ThreadPoolExecutor(max_workers=min(len(specs), 8)) as ex:
            certs = list(ex.map(run_spec, specs))
    else:
        certs = [run_spec(sp) for sp in specs]

    regions, comb_c, comb_b, ord_p, any_ro = [], {}, {}, [], False
    outer_e = {e.value: 0.0 for e in (pr.Engine.MAIN, pr.Engine.DMA, pr.Engine.COLLECTIVE)}
    for sp, c in zip(specs, certs, strict=True):
        regions.append(ct.RegionCertificate(sp.name, sp.kind, sp.trips, sp.arm, c))
        comb_c.update(c.chosen.to_dict())
        if c.edge_bridges:
            comb_b.update(c.edge_bridges.to_dict())
        any_ro = any_ro or (c.op_order is not None)
        ord_p.extend(c.op_order if c.op_order is not None else [o.name for o in sp.fops])
        for k in outer_e:
            outer_e[k] += c.engine_lbs.get(k, 0.0) * sp.trips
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
    if (out.timeline is None or out.errors) and c_ord is not None:
        fixed_out = replay_program_primal(program, comb_c, domains, machine, edge_bridges=c_br)
        if fixed_out.timeline is not None and not fixed_out.errors:
            c_ord, out = None, fixed_out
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

    tl_lb = compute_timeline_lb(program, domains, machine, order_mode=order_mode)
    olb = max(max(outer_e.values(), default=0.0), tl_lb)
    if len(regions) == 1 and regions[0].count == 1 and regions[0].kind != "window":
        olb = max(olb, regions[0].cert.lower_bound_us)
    if olb > out.timeline.makespan_us and olb <= out.timeline.makespan_us + 1e-4:
        olb = out.timeline.makespan_us
    head = (program.name, pr.FrozenMapping(comb_c), olb, out.timeline.makespan_us)
    tail = (pr.FrozenMapping(outer_e), tuple(regions), tuple(witnesses), False, chips)
    return ct.HierarchicalCertificate(*head, *tail, c_ord, order_mode, c_br)
