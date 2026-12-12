"""Fast TCB-replay local polish and Stage-2 CP-SAT hit orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from ...ir import program as pr
from ...ir.dag import DagPoset
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space import loop_fusion, translayout
from ..space.cuts import CutCandidate
from . import cpsat_carry as cy, cpsat_flow as cf
from .cpsat import CpSatOutcome, SolveBudget, solve_schedule
from .cpsat_constraints import DIVERSE_TAGS
from .regions import CarryPair, resolve_carry_edges


def stage2_pool(winner: CutCandidate, pool: Sequence[CutCandidate]) -> tuple[CutCandidate, ...]:
    wbk = winner.boundary_key()
    out: list[CutCandidate] = [winner]
    if "_sub_" not in winner.name:
        if subs := [c for c in pool if "_sub_" in c.name and c.boundary_key() == wbk]:
            out.append(min(subs, key=lambda c: (c.cp_us(), c.name)))
    if winner.loop_mode == "sequential" and winner.sram_pages > 6:
        if low := [c for c in pool if c.sram_pages < winner.sram_pages and c.boundary_key() == wbk]:
            out.append(min(low, key=lambda c: (c.cp_us(), c.sram_pages, c.name)))
    if winner.code_bytes > 0:
        if slim := [
            c for c in pool if c.code_bytes < winner.code_bytes and c.boundary_key() == wbk
        ]:
            out.append(min(slim, key=lambda c: (c.code_bytes, c.cp_us(), c.name)))
    return tuple(dict.fromkeys(out))


class FlowJob(NamedTuple):
    sq: bool
    pools: Sequence[Sequence[CutCandidate]]


class FlowHit(NamedTuple):
    cost: float
    sq: bool
    chosen: dict[str, str]
    pools: Sequence[Sequence[CutCandidate]]


def solve_region_cpsat(
    program: pr.Program,
    ops: Sequence[pr.Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    order_mode: str = "dag",
    carry_limits: Mapping[int, int] | None = None,
    carry_pairs: Sequence[CarryPair] = (),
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
        for t in ("TP4", "2xTP2", "EP4", "TEP4")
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
                out = solve_schedule(
                    program, ops, pools, dag, machine, order_mode, b, eff, carry_pairs
                )
                if out is not None and (best is None or out.objective_us < best.objective_us):
                    best = out
        return best
    has_f = any(c.loop_mode != "sequential" for o in ops for c in domains[o.name])
    jobs: list[FlowJob] = []
    for t in topos:
        for sq in (False, True) if has_f else (False,):
            pools = [
                cf.select_pool(o, domains[o.name], machine, t, carry_limits, b.pool_cap, sq)
                for o in ops
            ]
            if all(pools):
                jobs.append(FlowJob(sq, pools))

    def run_flow(job: FlowJob) -> FlowHit | None:
        fl = cf.solve_flow(program, ops, job.pools, dag, machine, b, carry_pairs)
        return FlowHit(fl[0], job.sq, fl[1], job.pools) if fl is not None else None

    if len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(len(jobs), 8)) as ex:
            raw_hits = list(ex.map(run_flow, jobs))
    else:
        raw_hits = [run_flow(j) for j in jobs]
    hits = sorted((h for h in raw_hits if h is not None), key=lambda x: x.cost)
    unique_hits: list[FlowHit] = []
    seen: set[object] = set()
    for sq_want, cap_n in ((False, 1), (True, 2)):
        sq_h = [h for h in hits if h.sq == sq_want]
        for h in sq_h[:cap_n]:
            if (
                h.cost <= sq_h[0].cost * 1.15
                and (sig := tuple(sorted(h.chosen.items()))) not in seen
            ):
                seen.add(sig)
                unique_hits.append(h)

    def run_stage2(h: FlowHit) -> CpSatOutcome | None:
        nar = [
            stage2_pool(next((c for c in p if c.name == h.chosen.get(op.name)), p[0]), p)
            for op, p in zip(ops, h.pools, strict=True)
        ]
        out = solve_schedule(program, ops, nar, dag, machine, order_mode, b, eff, carry_pairs)
        if out is None and order_mode == "dag":
            out = solve_schedule(program, ops, nar, dag, machine, "fixed", b, eff, carry_pairs)
        if out is None:
            return None
        pc, pb, pu = polish_region(
            program,
            ops,
            out.chosen,
            out.op_order,
            out.edge_bridges,
            domains,
            machine,
            carry_limits,
            carry_pairs=carry_pairs,
            max_iters=1,
        )
        return CpSatOutcome(pc, out.op_order, pb, out.status_name, pu) if pu < float("inf") else out

    if len(unique_hits) > 1:
        with ThreadPoolExecutor(max_workers=min(len(unique_hits), 4)) as ex:
            s2_outs = list(ex.map(run_stage2, unique_hits))
    else:
        s2_outs = [run_stage2(h) for h in unique_hits]
    best = None
    for cand_out in s2_outs:
        if cand_out is not None and (best is None or cand_out.objective_us < best.objective_us):
            best = cand_out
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


POLISH_TAGS = (*DIVERSE_TAGS, "act_", "_b2_", "_b3_", "_fp8_", "_rot_", "_t64")


def polish_region(
    prog: pr.Program,
    ops: Sequence[pr.Op],
    chosen: dict[str, str],
    order: tuple[str, ...],
    bridges: dict[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    m: Machine,
    clim: Mapping[int, int] | None,
    *,
    carry_pairs: Sequence[CarryPair] = (),
    max_iters: int = 2,
) -> tuple[dict[str, str], dict[str, str], float]:
    cur_c, cur_b = dict(chosen), dict(bridges)
    by_op = {o.name: {c.name: c for c in domains[o.name]} for o in ops}
    carry_e = resolve_carry_edges(ops, carry_pairs)

    def score(tc: Mapping[str, str], tb: Mapping[str, str] | None) -> float:
        u = replay_mini(prog, tc, by_op, m, order, tb)
        return u + cy.carry_bridge_us(ops, carry_e, tc, by_op, m) if u < float("inf") else u

    best_u = score(cur_c, cur_b or None)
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
    chains = loop_fusion.detect_tile_chains(prog)

    def legal_cands(o: pr.Op, topo: str) -> list[CutCandidate]:
        return [
            c
            for c in domains[o.name]
            if c.topology == topo and c.sram_pages <= m.sram_pages and cf.carry_ok(o, c, clim, m)
        ]

    for _ in range(max_iters):
        improved = False
        for op in ops:
            cur_cand = by_op[op.name][cur_c[op.name]]
            elig = [c for c in legal_cands(op, cur_cand.topology) if c.name != cur_cand.name]
            picks = cf.diverse_picks(elig, POLISH_TAGS)
            dk = out_k[op.name]
            for cand in picks.values():
                tc = {**cur_c, op.name: cand.name}
                tb = {
                    k: v
                    for k, v in cur_b.items()
                    if not k.startswith(f"{op.name}:") and k not in dk
                }
                if (uv := score(tc, tb or None)) < best_u - 1e-6:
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
                    if (uv := score(cur_c, tb or None)) < best_u - 1e-6:
                        cur_b, best_u, improved = tb, uv, True
        for ch_ops in chains:
            if not all(o.name in cur_c for o in ch_ops):
                continue
            topo = by_op[ch_ops[0].name][cur_c[ch_ops[0].name]].topology
            ch_names = {o.name for o in ch_ops}
            drop_k = {k for o in ch_ops for k in out_k.get(o.name, ())}
            for lmode in ("sequential", "tile_fused", "rotated_pipe"):
                upd: dict[str, str] = {}
                for o in ch_ops:
                    cands = [c for c in legal_cands(o, topo) if c.loop_mode == lmode]
                    if not cands:
                        upd.clear()
                        break
                    upd[o.name] = min(cands, key=lambda c: (c.cp_us(), c.sram_pages, c.name)).name
                if not upd or all(cur_c[k] == v for k, v in upd.items()):
                    continue
                tc = {**cur_c, **upd}
                tb = {
                    k: v
                    for k, v in cur_b.items()
                    if k.split(":", 1)[0] not in ch_names and k not in drop_k
                }
                if (uv := score(tc, tb or None)) < best_u - 1e-6:
                    cur_c, cur_b, best_u, improved = tc, tb, uv, True
        if not improved:
            break
    return cur_c, cur_b, best_u
