"""Stage 1 OR-Tools CP-SAT linear flow selection and candidate pool selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ortools.sat.python import cp_model

from ...ir.dag import DagPoset
from ...ir.program import Engine, Op, Program, ShapeTemplate
from ...machine.spec import Machine
from ..space import bridge as br, translayout
from ..space.cuts import CutCandidate
from . import cpsat_carry as cy
from .cpsat_constraints import DIVERSE_TAGS, add_code_budget_constraint, make_solver
from .regions import CarryEdgeRef, CarryPair, resolve_carry_edges

TIME_SCALE = 10


@dataclass(frozen=True, slots=True)
class SolveBudget:
    time_limit_s: float = 0.75
    workers: int = 4
    pool_cap: int = 28


@dataclass(frozen=True, slots=True)
class CpSatOutcome:
    chosen: dict[str, str]
    op_order: tuple[str, ...]
    edge_bridges: dict[str, str]
    status_name: str
    objective_us: float


def carry_ok(op: Op, c: CutCandidate, clim: Mapping[int, int] | None, m: Machine) -> bool:
    if not clim:
        return True
    for oi, ov in enumerate(op.outputs):
        if ov in clim and oi < len(c.out_cuts):
            if translayout.tensor_sram_pages(c.out_cuts[oi], m) > clim[ov]:
                return False
    return True


def diverse_picks(
    cands: Sequence[CutCandidate], tags: Sequence[str] = DIVERSE_TAGS
) -> dict[str, CutCandidate]:
    bks: dict[tuple[object, ...], list[CutCandidate]] = {}
    for c in cands:
        ks = (tuple(x.space for x in c.in_cuts), tuple(x.space for x in c.out_cuts), c.loop_mode)
        bks.setdefault(ks, []).append(c)
    picked: dict[str, CutCandidate] = {}
    fns = (
        lambda c: (c.cp_us(), c.total_us(), c.sram_pages, c.name),
        lambda c: (c.engine_us(Engine.MAIN), c.cp_us(), c.name),
        lambda c: (c.engine_us(Engine.DMA), c.cp_us(), c.name),
        lambda c: (c.sram_pages, c.cp_us(), c.name),
        lambda c: (c.code_bytes, c.cp_us(), c.name),
    )
    for g in bks.values():
        for fn in fns:
            b = min(g, key=fn)
            picked[b.name] = b
        for tag in tags:
            if sub := [c for c in g if tag in c.name]:
                b = min(sub, key=lambda c: (c.cp_us(), c.sram_pages, c.name))
                picked[b.name] = b
    return picked


def select_pool(
    op: Op,
    cands: Sequence[CutCandidate],
    m: Machine,
    topo: str,
    clim: Mapping[int, int] | None,
    cap: int,
    seq_only: bool,
) -> tuple[CutCandidate, ...]:
    ht = bool(topo) and any(c.topology == topo for c in cands)
    ok = [
        c
        for c in cands
        if (not ht or c.topology == topo)
        and (
            not seq_only
            or c.loop_mode == "sequential"
            or all(ax.level != "time" for t in c.in_cuts + c.out_cuts for ax in t.cuts)
        )
        and c.trf_kib <= m.trf_total_kib + 1e-6
        and c.vrf_kib <= m.vrf_kib + 1e-6
        and c.sram_pages <= m.sram_pages
        and carry_ok(op, c, clim, m)
    ]
    if len(ok) <= cap:
        return tuple(ok)
    picked = diverse_picks(ok)
    return tuple(sorted(picked.values(), key=lambda c: (c.cp_us(), c.sram_pages, c.name))[:cap])


def solve_flow(
    prog: Program,
    ops: Sequence[Op],
    pools: Sequence[Sequence[CutCandidate]],
    dag: DagPoset,
    m: Machine,
    b: SolveBudget,
    carry_pairs: Sequence[CarryPair] = (),
) -> tuple[float, dict[str, str]] | None:
    carry_e = resolve_carry_edges(ops, carry_pairs)
    ci_skip = {p.in_vid for p in carry_pairs} if carry_e else set()
    co_skip = {p.out_vid for p in carry_pairs} if carry_e else set()
    n, internal = len(ops), {v for op in ops for v in op.outputs} | ci_skip
    ext_outs = tuple(v for v in prog.outputs if v not in co_skip)
    mdl = cp_model.CpModel()
    xv = [[mdl.new_bool_var(f"fx_{i}_{k}") for k in range(len(p))] for i, p in enumerate(pools)]
    for xs in xv:
        mdl.add_exactly_one(xs)
    add_code_budget_constraint(mdl, pools, xv, m.pe_code_budget_bytes)
    hor = schedule_horizon(pools, dag, m, carry_e)
    oe = [mdl.new_int_var(0, hor, f"fe_{i}") for i in range(n)]
    ot = [mdl.new_int_var(0, hor * 2, f"ft_{i}") for i in range(n)]
    loads: dict[Engine, list[cp_model.LinearExprT]] = {e: [] for e in Engine}
    for i, (op, pool) in enumerate(zip(ops, pools, strict=True)):
        for eng in Engine:
            loads[eng].append(
                sum(round(c.engine_us(eng) * 10) * xv[i][k] for k, c in enumerate(pool))
            )
        ed: list[cp_model.LinearExprT] = [
            round(c.source_to_out(0) * 10) * xv[i][k] for k, c in enumerate(pool)
        ]
        in_c: dict[tuple[ShapeTemplate, ...], tuple[br.ExternalBridge, ...] | None] = {}
        out_c: dict[tuple[ShapeTemplate, ...], tuple[br.ExternalBridge, ...] | None] = {}
        for k, c in enumerate(pool):
            ein = in_c.setdefault(
                c.in_cuts, br.dedup_external_input_bridges(op, c.in_cuts, internal, prog.tensors, m)
            )
            eout = out_c.setdefault(
                c.out_cuts,
                br.dedup_external_output_bridges(op, c.out_cuts, ext_outs, prog.tensors, m),
            )
            if ein is None or eout is None:
                mdl.add(xv[i][k] == 0)
                continue
            for eb in (*ein, *eout):
                if eb.option.steps:
                    loads[eb.option.steps[0].engine].append(
                        round(eb.option.total_us * 10) * xv[i][k]
                    )
            for grp in (ein, eout):
                if grp:
                    ed.append(round(max(eb.option.total_us for eb in grp) * 10) * xv[i][k])
        mdl.add(oe[i] >= sum(ed))
    for ei, e in enumerate(dag.edges):
        u, po, v, pi = e.src_idx, e.src_port, e.dst_idx, e.dst_port
        pairs = cy.edge_pairs(mdl, ei, pools[u], po, pools[v], pi, xv[u], xv[v], m)
        bt: list[cp_model.LinearExprT] = []
        for ev in pairs:
            if (d := round(ev.opt.total_us * 10)) > 0 and ev.opt.steps:
                loads[ev.opt.steps[0].engine].append(d * ev.var)
                bt.append(d * ev.var)
        bs = cp_model.LinearExpr.sum(bt)
        d_io = cp_model.LinearExpr.sum(
            [round(c.io_delay(pi, 0) * 10) * xv[v][k] for k, c in enumerate(pools[v])]
        )
        d_tl = cp_model.LinearExpr.sum(
            [round(c.tail_delay(pi) * 10) * xv[v][k] for k, c in enumerate(pools[v])]
        )
        mdl.add(oe[v] >= oe[u] + bs + d_io)
        mdl.add(ot[v] >= oe[u] + bs + d_tl)
    obj = mdl.new_int_var(0, hor * 2, "obj")
    if carry_e:
        cy.add_flow_carry_edges(mdl, pools, xv, oe, loads, len(dag.edges), carry_e, m)
    for eng in (Engine.MAIN, Engine.DMA, Engine.SUB, Engine.COLLECTIVE):
        mdl.add(obj >= sum(loads[eng]))
    for i in range(n):
        mdl.add(obj >= oe[i])
        mdl.add(obj >= ot[i])
    wt = sum(round(c.total_us()) * xv[i][k] for i, p in enumerate(pools) for k, c in enumerate(p))
    mdl.minimize(obj * 100 + wt)
    slv = make_solver(b.time_limit_s, 1)
    if slv.solve(mdl) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    ch = {
        ops[i].name: next(c.name for k, c in enumerate(pools[i]) if slv.value(xv[i][k]))
        for i in range(n)
    }
    return slv.value(obj) / TIME_SCALE, ch


def edge_max_ticks(
    u_pool: Sequence[CutCandidate], po: int, v_pool: Sequence[CutCandidate], pi: int, m: Machine
) -> int:
    mx = 0.0
    for cu in u_pool:
        if po < len(cu.out_cuts):
            for cv in v_pool:
                if pi < len(cv.in_cuts):
                    opts = cy.best_per_engine(cu.out_cuts[po], cv.in_cuts[pi], m)
                    mx = max(mx, *(o.total_us for o in opts)) if opts else mx
    return round(mx * 10)


def schedule_horizon(
    pools: Sequence[Sequence[CutCandidate]],
    dag: DagPoset,
    m: Machine,
    carry_edges: Sequence[CarryEdgeRef] = (),
) -> int:
    ep = sum(
        edge_max_ticks(pools[e.src_idx], e.src_port, pools[e.dst_idx], e.dst_port, m)
        for e in dag.edges
    )
    ep += sum(
        edge_max_ticks(pools[ce.src_idx], ce.src_port, pools[ce.dst_idx], ce.dst_port, m)
        for ce in carry_edges
    )
    tot = sum(round((max((c.total_us() for c in p), default=1.0) + 50) * 10) for p in pools)
    return max(5_000, ep + tot)
