"""Fast TCB-replay local polish and guaranteed-feasible primal fallback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir import program as pr
from ...ir.dag import DagPoset
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space import translayout
from ..space.cuts import CutCandidate
from . import cpsat_flow as cf
from .cpsat import CpSatOutcome, SolveBudget, solve_schedule


def solve_region_cpsat(
    program: pr.Program,
    ops: Sequence[pr.Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    order_mode: str = "dag",
    carry_limits: Mapping[int, int] | None = None,
    budget: SolveBudget | None = None,
    sram_cap: int | None = None,
) -> CpSatOutcome | None:
    if not ops:
        return CpSatOutcome({}, (), {}, "OPTIMAL", 0.0)
    b = budget or SolveBudget()
    eff = machine.sram_pages if sram_cap is None else max(1, sram_cap)
    dag = DagPoset.from_ops(ops)
    found = [
        t
        for t in ("TP4", "2xTP2", "EP4")
        if any(c.topology == t for o in ops for c in domains[o.name])
    ]
    topos = tuple(found) if len(found) > 1 else ("",)
    if len(ops) <= 8:
        best: CpSatOutcome | None = None
        for t in topos:
            pools = [
                cf.select_pool(o, domains[o.name], machine, t, carry_limits, b.pool_cap, False)
                for o in ops
            ]
            if all(pools):
                out = solve_schedule(program, ops, pools, dag, machine, order_mode, b, eff)
                if out is not None and (best is None or out.objective_us < best.objective_us):
                    best = out
        return best
    has_f = any(c.loop_mode != "sequential" for o in ops for c in domains[o.name])
    hits = []
    for t in topos:
        for sq in (False, True) if has_f else (False,):
            pools = [
                cf.select_pool(o, domains[o.name], machine, t, carry_limits, b.pool_cap, sq)
                for o in ops
            ]
            if (
                all(pools)
                and (fl := cf.solve_flow(program, ops, pools, dag, machine, b)) is not None
            ):
                hits.append((fl[0], fl[1], pools))
    hits.sort(key=lambda x: x[0])
    best, seen = None, set()
    for fo, fc, pools in hits:
        if len(seen) >= 3 or (best is not None and fo > hits[0][0] * 1.10):
            break
        if (sig := tuple(sorted(fc.items()))) in seen:
            continue
        seen.add(sig)
        nar: list[tuple[CutCandidate, ...]] = []
        for op, p in zip(ops, pools, strict=True):
            w = next((c for c in p if c.name == fc.get(op.name)), p[0])
            subs = (
                []
                if "_sub_" in w.name
                else [c for c in p if "_sub_" in c.name and c.boundary_key() == w.boundary_key()]
            )
            nar.append((w, min(subs, key=lambda c: c.cp_us())) if subs else (w,))
        out = solve_schedule(program, ops, nar, dag, machine, order_mode, b, eff)
        if out is not None and (best is None or out.objective_us < best.objective_us):
            best = out
    return best


def replay_mini(
    prog: pr.Program,
    ch: Mapping[str, str],
    by_op: Mapping[str, Mapping[str, CutCandidate]],
    m: Machine,
    order: Sequence[str] | None,
    brs: Mapping[str, str] | None,
) -> float:
    mini = {o: (by_op[o][cn],) for o, cn in ch.items() if o in by_op and cn in by_op[o]}
    res = replay_program_primal(prog, ch, mini, m, op_order=order, edge_bridges=brs)
    return res.timeline.makespan_us if res.timeline is not None and not res.errors else float("inf")


def polish_region(
    prog: pr.Program,
    ops: Sequence[pr.Op],
    chosen: dict[str, str],
    order: tuple[str, ...],
    bridges: dict[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    m: Machine,
    clim: Mapping[int, int] | None,
) -> tuple[dict[str, str], dict[str, str], float]:
    cur_c, cur_b = dict(chosen), dict(bridges)
    by_op = {o.name: {c.name: c for c in domains[o.name]} for o in ops}
    best_u = replay_mini(prog, cur_c, by_op, m, order, cur_b or None)
    if best_u == float("inf"):
        return cur_c, cur_b, best_u
    dag = DagPoset.from_ops(ops)
    in_by = {
        o.name: [(e.src_op, e.src_port, e.dst_port) for e in dag.edges if e.dst_op == o.name]
        for o in ops
    }
    out_k = {
        o.name: {f"{e.dst_op}:{e.dst_port}" for e in dag.edges if e.src_op == o.name} for o in ops
    }
    for _ in range(2):
        improved = False
        for op in ops:
            cur_cand = by_op[op.name][cur_c[op.name]]
            elig = [
                c
                for c in domains[op.name]
                if c.name != cur_cand.name
                and c.topology == cur_cand.topology
                and c.sram_pages <= m.sram_pages
                and cf.carry_ok(op, c, clim, m)
            ]
            picks = cf.diverse_picks(elig, ("_b2_", "_pm", "_t256", "_t512", "_sub_"))
            dk = out_k[op.name]
            for cand in picks.values():
                tc = {**cur_c, op.name: cand.name}
                tb = {
                    k: v
                    for k, v in cur_b.items()
                    if not k.startswith(f"{op.name}:") and k not in dk
                }
                if (uv := replay_mini(prog, tc, by_op, m, order, tb or None)) < best_u - 1e-6:
                    cur_c, cur_b, best_u, cur_cand, improved = tc, tb, uv, cand, True
            for u_nm, po, pi in in_by[op.name]:
                cu = by_op[u_nm][cur_c[u_nm]]
                if po >= len(cu.out_cuts) or pi >= len(cur_cand.in_cuts):
                    continue
                opts = translayout.options(cu.out_cuts[po], cur_cand.in_cuts[pi], m)
                if len(opts) <= 1:
                    continue
                ek = f"{op.name}:{pi}"
                for opt in opts:
                    tb = dict(cur_b)
                    tb.pop(ek, None) if opt.mode == "noop" else tb.__setitem__(ek, opt.mode)
                    if (
                        uv := replay_mini(prog, cur_c, by_op, m, order, tb or None)
                    ) < best_u - 1e-6:
                        cur_b, best_u, improved = tb, uv, True
        if not improved:
            break
    return cur_c, cur_b, best_u


def fallback_feasible(
    prog: pr.Program,
    ops: Sequence[pr.Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    m: Machine,
    clim: Mapping[int, int] | None = None,
) -> tuple[dict[str, str], float]:
    for topo in ("", "TP4", "2xTP2", "EP4"):
        ch = {}
        for op in ops:
            ht = bool(topo) and any(c.topology == topo for c in domains[op.name])
            pool = [
                c
                for c in domains[op.name]
                if (not ht or c.topology == topo) and c.loop_mode == "sequential"
            ]
            pool = [
                c for c in (pool or list(domains[op.name])) if cf.carry_ok(op, c, clim, m)
            ] or list(domains[op.name])
            ch[op.name] = min(pool, key=lambda c: (c.sram_pages, c.cp_us(), c.name)).name
        res = replay_program_primal(prog, ch, domains, m)
        if res.timeline is not None and not res.errors:
            return ch, res.timeline.makespan_us
    raise pr.SsaError(f"no legal schedule found for {prog.name!r}")
