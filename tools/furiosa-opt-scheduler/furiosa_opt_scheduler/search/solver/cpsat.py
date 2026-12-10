"""Stage 2 OR-Tools CP-SAT MM-RCPSP scheduler with AddNoOverlap, AddCumulative, and op_pos."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ortools.sat.python import cp_model

from ...ir.dag import DagPoset
from ...ir.program import Engine, Op, Program, ShapeKey
from ...machine.spec import Machine
from ..space import bridge as br
from ..space.cuts import CutCandidate
from . import cpsat_flow as cf
from .cpsat_constraints import SpanRef, add_code_budget_constraint, add_contention_constraints
from .cpsat_flow import CpSatOutcome as CpSatOutcome, SolveBudget as SolveBudget


def add_opt(
    m: cp_model.CpModel, cst: cp_model.BoundedLinearExpression | bool, lit: cp_model.IntVar | None
) -> None:
    m.add(cst) if lit is None else m.add(cst).only_enforce_if(lit)


def encode_order(
    mdl: cp_model.CpModel,
    n: int,
    blocks: tuple[tuple[int, ...], ...],
    dep_e: Sequence[tuple[int, int]],
    op_es: Sequence[set[Engine]],
    op_se: Mapping[tuple[int, Engine], tuple[cp_model.IntVar, cp_model.IntVar]],
) -> list[cp_model.IntVar]:
    op_pos = [mdl.new_int_var(0, n - 1, f"pos_{i}") for i in range(n)]
    mdl.add_all_different(op_pos)
    lo = 0
    for blk in blocks:
        hi = lo + len(blk) - 1
        for i in blk:
            mdl.add(op_pos[i] >= lo)
            mdl.add(op_pos[i] <= hi)
        if len(blk) > 1:
            sub_e = [(blk.index(u), blk.index(v)) for u, v in dep_e if u in blk and v in blk]
            anc = DagPoset.from_edges(len(blk), sub_e).ancestor_map()
            for ap in range(len(blk)):
                for bp in range(ap + 1, len(blk)):
                    ia, ib, sh = blk[ap], blk[bp], op_es[blk[ap]] & op_es[blk[bp]]
                    if ap in anc[bp] or bp in anc[ap]:
                        a, b = (ia, ib) if ap in anc[bp] else (ib, ia)
                        mdl.add(op_pos[a] < op_pos[b])
                        for e in sh:
                            mdl.add(op_se[(a, e)][1] <= op_se[(b, e)][0])
                    else:
                        bf = mdl.new_bool_var(f"bf_{ia}_{ib}")
                        mdl.add(op_pos[ia] < op_pos[ib]).only_enforce_if(bf)
                        mdl.add(op_pos[ib] < op_pos[ia]).only_enforce_if(bf.Not())
                        for e in sh:
                            mdl.add(op_se[(ia, e)][1] <= op_se[(ib, e)][0]).only_enforce_if(bf)
                            mdl.add(op_se[(ib, e)][1] <= op_se[(ia, e)][0]).only_enforce_if(
                                bf.Not()
                            )
        lo = hi + 1
    return op_pos


def solve_schedule(
    prog: Program,
    ops: Sequence[Op],
    pools: Sequence[tuple[CutCandidate, ...]],
    dag: DagPoset,
    m: Machine,
    order_mode: str,
    b: SolveBudget,
    eff_sram: int,
) -> CpSatOutcome | None:
    n, internal = len(ops), {v for op in ops for v in op.outputs}
    eff_i = [i for i, op in enumerate(ops) if op.effectful]
    dep_e = [(e.src_idx, e.dst_idx) for e in dag.edges]
    dep_e.extend((eff_i[k], eff_i[k + 1]) for k in range(len(eff_i) - 1))
    blks = (
        DagPoset.from_edges(n, dep_e).series_blocks()
        if order_mode == "dag"
        else tuple((i,) for i in range(n))
    )
    blk_of, hor = (
        {i: bi for bi, blk in enumerate(blks) for i in blk},
        cf.schedule_horizon(pools, dag, m),
    )

    mdl = cp_model.CpModel()
    xv = [[mdl.new_bool_var(f"x_{i}_{k}") for k in range(len(p))] for i, p in enumerate(pools)]
    for xs in xv:
        mdl.add_exactly_one(xs)
    add_code_budget_constraint(mdl, pools, xv, m.pe_code_budget_bytes)
    e_ivs: dict[Engine, list[cp_model.IntervalVar]] = {e: [] for e in Engine}
    spans: list[SpanRef] = []
    in_r = {
        (i, p): mdl.new_int_var(0, hor, f"ir_{i}_{p}")
        for i, o in enumerate(ops)
        for p in range(len(o.inputs))
    }
    out_r = {
        (i, o): mdl.new_int_var(0, hor, f"or_{i}_{o}")
        for i, op in enumerate(ops)
        for o in range(max(1, len(op.outputs)))
    }
    op_end, cum_ivs, cum_dems = [mdl.new_int_var(0, hor, f"oe_{i}") for i in range(n)], [], []
    blk_end = {
        (bi, e): mdl.new_int_var(0, hor, f"be_{bi}_{e.value}")
        for bi in range(len(blks))
        for e in Engine
    }
    for bi in range(1, len(blks)):
        for e in Engine:
            mdl.add(blk_end[(bi, e)] >= blk_end[(bi - 1, e)])
    op_se: dict[tuple[int, Engine], tuple[cp_model.IntVar, cp_model.IntVar]] = {}
    op_es: list[set[Engine]] = [set() for _ in range(n)]
    seq = [0]

    def add_span(
        i: int,
        eng: Engine,
        dur: int | cp_model.IntVar,
        lit: cp_model.IntVar | None,
        sw: bool = False,
        th: int = -1,
    ) -> tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar]:
        t = f"v{seq[0]}"
        seq[0] += 1
        sv, ev = mdl.new_int_var(0, hor, f"s_{t}"), mdl.new_int_var(0, hor, f"e_{t}")
        mdl.add(ev == sv + dur)
        iv = (
            mdl.new_interval_var(sv, dur, ev, f"i_{t}")
            if lit is None
            else mdl.new_optional_interval_var(sv, dur, ev, lit, f"i_{t}")
        )
        e_ivs[eng].append(iv)
        if sw or th >= 0:
            spans.append(SpanRef(i, eng, sv, ev, iv, lit, sw, th))
        bi = blk_of[i]
        if bi > 0:
            add_opt(mdl, sv >= blk_end[(bi - 1, eng)], lit)
        add_opt(mdl, blk_end[(bi, eng)] >= ev, lit)
        if len(blks[bi]) > 1:
            op_es[i].add(eng)
            if (i, eng) not in op_se:
                op_se[(i, eng)] = (
                    mdl.new_int_var(0, hor, f"os_{i}_{eng.value}"),
                    mdl.new_int_var(0, hor, f"ee_{i}_{eng.value}"),
                )
            es, ee = op_se[(i, eng)]
            add_opt(mdl, es <= sv, lit)
            add_opt(mdl, ee >= ev, lit)
        return sv, ev, iv

    ext_in: dict[tuple[int, ShapeKey], tuple[cp_model.IntVar, cp_model.IntVar]] = {}
    for i, (op, pool) in enumerate(zip(ops, pools, strict=True)):
        for k, c in enumerate(pool):
            lit = None if len(pool) == 1 else xv[i][k]
            s_ev: list[cp_model.IntVar] = []
            has_c, s_add = any(s.engine in (Engine.MAIN, Engine.SUB) for s in c.steps), False
            for j, st in enumerate(c.steps):
                sv, ev, iv = add_span(
                    i, st.engine, round(st.us * 10), lit, st.switch_active, st.trf_half
                )
                if (st.engine in (Engine.MAIN, Engine.SUB)) or (not has_c and not s_add):
                    cum_ivs.append(iv)
                    cum_dems.append(min(eff_sram, c.sram_pages))
                    s_add = True
                for dep in st.deps:
                    if 0 <= dep < j:
                        add_opt(mdl, sv >= s_ev[dep], lit)
                for p in st.input_ports or (() if st.deps else (0,)):
                    if (i, p) in in_r:
                        add_opt(mdl, sv >= in_r[(i, p)], lit)
                add_opt(mdl, op_end[i] >= ev, lit)
                s_ev.append(ev)
            for oi, ost in enumerate(c.output_steps):
                if (i, oi) in out_r and ost < len(s_ev):
                    add_opt(mdl, out_r[(i, oi)] >= s_ev[ost], lit)
            for p, vid in enumerate(op.inputs):
                if vid in internal or p >= len(c.in_cuts):
                    continue
                opt = br.price_bridge(
                    br.external_input_template(prog.tensors.get(vid), c.in_cuts[p]), c.in_cuts[p], m
                )
                if opt is None:
                    mdl.add(xv[i][k] == 0)
                elif opt.steps:
                    ck = (vid, c.in_cuts[p].canonical_key())
                    if ck not in ext_in:
                        pv = mdl.new_bool_var(f"xp_{len(ext_in)}")
                        _, bev, _ = add_span(i, opt.steps[0].engine, round(opt.total_us * 10), pv)
                        ext_in[ck] = (bev, pv)
                    bev, pv = ext_in[ck]
                    mdl.add(pv >= xv[i][k])
                    mdl.add(in_r[(i, p)] >= bev).only_enforce_if(xv[i][k])
            for oi, ov in enumerate(op.outputs):
                if ov in prog.outputs and oi < len(c.out_cuts):
                    opt = br.price_bridge(
                        c.out_cuts[oi], br.external_template(prog.tensors.get(ov)), m
                    )
                    if opt is None:
                        mdl.add(xv[i][k] == 0)
                    elif opt.steps:
                        bsv, bev, _ = add_span(
                            i, opt.steps[0].engine, round(opt.total_us * 10), lit
                        )
                        add_opt(mdl, bsv >= out_r[(i, oi)], lit)
                        add_opt(mdl, op_end[i] >= bev, lit)

    e_ch: dict[str, list[tuple[cp_model.IntVar, str]]] = {}
    for ei, e in enumerate(dag.edges):
        u, po, v, pi = e.src_idx, e.src_port, e.dst_idx, e.dst_port
        uc, vc = cf.quotient_edge(pools[u], po, pools[v], pi, m)
        pairs = cf.build_edge_polytope(mdl, ei, uc, vc, xv[u], xv[v], m)
        e_ch[f"{e.dst_op}:{pi}"] = [(bv, opt.mode) for bv, opt in pairs]
        by_e: dict[Engine | None, list[tuple[cp_model.IntVar, float]]] = {}
        for bv, opt in pairs:
            by_e.setdefault(opt.steps[0].engine if opt.steps else None, []).append(
                (bv, opt.total_us)
            )
        for eng, epairs in by_e.items():
            mv = mdl.new_bool_var(f"em_{ei}_{eng.value if eng else 'n'}")
            mdl.add(mv == sum(bv for bv, _ in epairs))
            if eng is None:
                mdl.add(in_r[(v, pi)] >= out_r[(u, po)]).only_enforce_if(mv)
                continue
            bd = mdl.new_int_var(0, max(round(uv * 10) for _, uv in epairs), f"ed_{ei}_{eng.value}")
            mdl.add(bd == sum(round(uv * 10) * bv for bv, uv in epairs))
            sw_e = any(s.switch_active for _, opt in pairs for s in opt.steps if s.engine == eng)
            bsv, bev, _ = add_span(v, eng, bd, mv, sw_e)
            mdl.add(bsv >= out_r[(u, po)]).only_enforce_if(mv)
            mdl.add(in_r[(v, pi)] >= bev).only_enforce_if(mv)

    op_pos = encode_order(mdl, n, blks, dep_e, op_es, op_se)
    for ivs in e_ivs.values():
        if len(ivs) > 1:
            mdl.add_no_overlap(ivs)
    if cum_ivs:
        mdl.add_cumulative(cum_ivs, cum_dems, eff_sram)
    cont_pen = add_contention_constraints(mdl, spans, m, time_scale=cf.TIME_SCALE)
    mk = mdl.new_int_var(0, hor, "mk")
    for i in range(n):
        mdl.add(mk >= op_end[i])
    eff_mk = mk + cp_model.LinearExpr.sum(cont_pen) if cont_pen else mk
    if n <= 8:
        wt = sum(
            round(c.total_us()) * xv[i][k] for i, p in enumerate(pools) for k, c in enumerate(p)
        )
        sc = max(100, sum(round(max((c.total_us() for c in p), default=1.0)) for p in pools) + 10)
        mdl.minimize(eff_mk * sc + wt)
    else:
        mdl.minimize(eff_mk)
    slv = cp_model.CpSolver()
    slv.parameters.max_time_in_seconds = b.time_limit_s
    slv.parameters.num_search_workers = b.workers
    slv.parameters.random_seed = 42
    if (st := slv.solve(mdl)) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    ch = {
        ops[i].name: next(c.name for k, c in enumerate(pools[i]) if slv.value(xv[i][k]))
        for i in range(n)
    }
    ordered = tuple(ops[i].name for i in sorted(range(n), key=lambda i: slv.value(op_pos[i])))
    bridges = {ek: md for ek, ps in e_ch.items() for bv, md in ps if slv.value(bv) and md != "noop"}
    return CpSatOutcome(ch, ordered, bridges, slv.status_name(st), slv.value(mk) / cf.TIME_SCALE)
