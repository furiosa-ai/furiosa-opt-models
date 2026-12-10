"""Stage 1 OR-Tools CP-SAT linear flow selection and edge-cut quotienting."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ortools.sat.python import cp_model

from ...ir.dag import DagPoset
from ...ir.program import Engine, Op, Program, ShapeKey, ShapeTemplate
from ...machine.spec import Machine
from ..space import bridge as br, translayout
from ..space.cuts import CutCandidate
from .cpsat_constraints import DIVERSE_TAGS, add_code_budget_constraint

TIME_SCALE = 10


@dataclass(frozen=True, slots=True)
class SolveBudget:
    time_limit_s: float = 0.75
    workers: int = min(8, os.cpu_count() or 4)
    pool_cap: int = 28


@dataclass(frozen=True, slots=True)
class CpSatOutcome:
    chosen: dict[str, str]
    op_order: tuple[str, ...]
    edge_bridges: dict[str, str]
    status_name: str
    objective_us: float


def best_per_engine(
    src: ShapeTemplate, dst: ShapeTemplate, m: Machine
) -> list[translayout.TranslayoutOption]:
    opts = translayout.options(src, dst, m)
    if not opts:
        return []
    if any(not o.steps for o in opts):
        return [next(o for o in opts if not o.steps)]
    by_e: dict[Engine, translayout.TranslayoutOption] = {}
    for o in opts:
        e = o.steps[0].engine
        if e not in by_e or o.total_us < by_e[e].total_us:
            by_e[e] = o
    return list(by_e.values())


def quotient_edge(
    u_pool: Sequence[CutCandidate], po: int, v_pool: Sequence[CutCandidate], pi: int, m: Machine
) -> tuple[list[tuple[ShapeTemplate, list[int]]], list[tuple[ShapeTemplate, list[int]]]]:
    ur: dict[ShapeKey, tuple[ShapeTemplate, list[int]]] = {}
    vr: dict[ShapeKey, tuple[ShapeTemplate, list[int]]] = {}
    for k, c in enumerate(u_pool):
        if po < len(c.out_cuts):
            ur.setdefault(c.out_cuts[po].canonical_key(), (c.out_cuts[po], []))[1].append(k)
    for k, c in enumerate(v_pool):
        if pi < len(c.in_cuts):
            vr.setdefault(c.in_cuts[pi].canonical_key(), (c.in_cuts[pi], []))[1].append(k)
    vl = list(vr.values())

    def ps(a: ShapeTemplate, b: ShapeTemplate) -> tuple[tuple[str, int], ...]:
        return tuple((o.mode, round(o.total_us * 10)) for o in best_per_engine(a, b, m))

    us: dict[object, tuple[ShapeTemplate, list[int]]] = {}
    for ut, ks in ur.values():
        us.setdefault(tuple(ps(ut, vt) for vt, _ in vl), (ut, []))[1].extend(ks)
    u_cls = list(us.values())
    vs: dict[object, tuple[ShapeTemplate, list[int]]] = {}
    for vt, ks in vl:
        vs.setdefault(tuple(ps(ut, vt) for ut, _ in u_cls), (vt, []))[1].extend(ks)
    return u_cls, list(vs.values())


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


def build_edge_polytope(
    mdl: cp_model.CpModel,
    ei: int,
    u_cls: list[tuple[ShapeTemplate, list[int]]],
    v_cls: list[tuple[ShapeTemplate, list[int]]],
    xu: Sequence[cp_model.IntVar],
    xv: Sequence[cp_model.IntVar],
    m: Machine,
) -> list[tuple[cp_model.IntVar, translayout.TranslayoutOption]]:
    uh = [mdl.new_bool_var(f"uh_{ei}_{j}") for j in range(len(u_cls))]
    vh = [mdl.new_bool_var(f"vh_{ei}_{j}") for j in range(len(v_cls))]
    for j, (_, ks) in enumerate(u_cls):
        mdl.add(uh[j] == sum(xu[k] for k in ks))
    for j, (_, ks) in enumerate(v_cls):
        mdl.add(vh[j] == sum(xv[k] for k in ks))
    bu: list[list[cp_model.IntVar]] = [[] for _ in u_cls]
    bv_l: list[list[cp_model.IntVar]] = [[] for _ in v_cls]
    pairs: list[tuple[cp_model.IntVar, translayout.TranslayoutOption]] = []
    for ui, (ut, _) in enumerate(u_cls):
        for vi, (vt, _) in enumerate(v_cls):
            for opt in best_per_engine(ut, vt, m):
                bv = mdl.new_bool_var(f"eb_{ei}_{ui}_{vi}_{opt.mode}")
                bu[ui].append(bv)
                bv_l[vi].append(bv)
                pairs.append((bv, opt))
    for ui, b_row in enumerate(bu):
        mdl.add(sum(b_row) == uh[ui])
    for vi, b_row in enumerate(bv_l):
        mdl.add(sum(b_row) == vh[vi])
    return pairs


def solve_flow(
    prog: Program,
    ops: Sequence[Op],
    pools: Sequence[tuple[CutCandidate, ...]],
    dag: DagPoset,
    m: Machine,
    b: SolveBudget,
) -> tuple[float, dict[str, str]] | None:
    n, internal = len(ops), {v for op in ops for v in op.outputs}
    mdl = cp_model.CpModel()
    xv = [[mdl.new_bool_var(f"fx_{i}_{k}") for k in range(len(p))] for i, p in enumerate(pools)]
    for xs in xv:
        mdl.add_exactly_one(xs)
    add_code_budget_constraint(mdl, pools, xv, m.pe_code_budget_bytes)
    hor = max(
        5_000, sum(round((max((c.total_us() for c in p), default=1.0) + 50) * 10) for p in pools)
    )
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
                br.dedup_external_output_bridges(op, c.out_cuts, prog.outputs, prog.tensors, m),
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
        uc, vc = quotient_edge(pools[u], po, pools[v], pi, m)
        pairs = build_edge_polytope(mdl, ei, uc, vc, xv[u], xv[v], m)
        bt: list[cp_model.LinearExprT] = []
        for bv, opt in pairs:
            if (d := round(opt.total_us * 10)) > 0 and opt.steps:
                loads[opt.steps[0].engine].append(d * bv)
                bt.append(d * bv)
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
    for eng in (Engine.MAIN, Engine.DMA, Engine.SUB, Engine.COLLECTIVE):
        mdl.add(obj >= sum(loads[eng]))
    for i in range(n):
        mdl.add(obj >= oe[i])
        mdl.add(obj >= ot[i])
    wt = sum(round(c.total_us()) * xv[i][k] for i, p in enumerate(pools) for k, c in enumerate(p))
    mdl.minimize(obj * 100 + wt)
    slv = cp_model.CpSolver()
    slv.parameters.max_time_in_seconds = b.time_limit_s
    slv.parameters.num_search_workers = b.workers
    slv.parameters.random_seed = 42
    if slv.solve(mdl) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    ch = {
        ops[i].name: next(c.name for k, c in enumerate(pools[i]) if slv.value(xv[i][k]))
        for i in range(n)
    }
    return slv.value(obj) / TIME_SCALE, ch


def schedule_horizon(pools: Sequence[tuple[CutCandidate, ...]], dag: DagPoset, m: Machine) -> int:
    ep = 0
    for e in dag.edges:
        mx = 0.0
        for cu in pools[e.src_idx]:
            if e.src_port < len(cu.out_cuts):
                for cv in pools[e.dst_idx]:
                    if e.dst_port < len(cv.in_cuts):
                        opts = best_per_engine(cu.out_cuts[e.src_port], cv.in_cuts[e.dst_port], m)
                        mx = max(mx, *(o.total_us for o in opts)) if opts else mx
        ep += round(mx * 10)
    tot = sum(round((max((c.total_us() for c in p), default=1.0) + 50) * 10) for p in pools)
    return max(5_000, ep + tot)
