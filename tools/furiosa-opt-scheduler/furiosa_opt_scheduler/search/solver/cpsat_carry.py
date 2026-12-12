"""CP-SAT edge-cut quotienting, polytopes, horizon sizing, and Fold carry back-edge bridges."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

from ortools.sat.python import cp_model

from ...ir.program import Engine, Op, ShapeKey, ShapeTemplate
from ...machine.spec import Machine
from ..space import translayout
from ..space.cuts import CutCandidate
from .regions import CarryEdgeRef


class CutBucket(NamedTuple):
    tpl: ShapeTemplate
    indices: list[int]


class EdgeVar(NamedTuple):
    var: cp_model.IntVar
    opt: translayout.TranslayoutOption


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
) -> tuple[list[CutBucket], list[CutBucket]]:
    ur: dict[ShapeKey, CutBucket] = {}
    vr: dict[ShapeKey, CutBucket] = {}
    for k, c in enumerate(u_pool):
        if po < len(c.out_cuts):
            ur.setdefault(
                c.out_cuts[po].canonical_key(), CutBucket(c.out_cuts[po], [])
            ).indices.append(k)
    for k, c in enumerate(v_pool):
        if pi < len(c.in_cuts):
            vr.setdefault(
                c.in_cuts[pi].canonical_key(), CutBucket(c.in_cuts[pi], [])
            ).indices.append(k)
    vl = list(vr.values())

    def ps(a: ShapeTemplate, b: ShapeTemplate) -> tuple[tuple[str, int], ...]:
        return tuple((o.mode, round(o.total_us * 10)) for o in best_per_engine(a, b, m))

    us: dict[object, CutBucket] = {}
    for ub in ur.values():
        us.setdefault(tuple(ps(ub.tpl, vb.tpl) for vb in vl), CutBucket(ub.tpl, [])).indices.extend(
            ub.indices
        )
    u_cls = list(us.values())
    vs: dict[object, CutBucket] = {}
    for vb in vl:
        vs.setdefault(
            tuple(ps(ub.tpl, vb.tpl) for ub in u_cls), CutBucket(vb.tpl, [])
        ).indices.extend(vb.indices)
    return u_cls, list(vs.values())


def build_edge_polytope(
    mdl: cp_model.CpModel,
    ei: int,
    u_cls: Sequence[CutBucket],
    v_cls: Sequence[CutBucket],
    xu: Sequence[cp_model.IntVar],
    xv: Sequence[cp_model.IntVar],
    m: Machine,
) -> list[EdgeVar]:
    uh = [mdl.new_bool_var(f"uh_{ei}_{j}") for j in range(len(u_cls))]
    vh = [mdl.new_bool_var(f"vh_{ei}_{j}") for j in range(len(v_cls))]
    for j, ub in enumerate(u_cls):
        mdl.add(uh[j] == sum(xu[k] for k in ub.indices))
    for j, vb in enumerate(v_cls):
        mdl.add(vh[j] == sum(xv[k] for k in vb.indices))
    bu: list[list[cp_model.IntVar]] = [[] for _ in u_cls]
    bv_l: list[list[cp_model.IntVar]] = [[] for _ in v_cls]
    pairs: list[EdgeVar] = []
    for ui, ub in enumerate(u_cls):
        for vi, vb in enumerate(v_cls):
            for opt in best_per_engine(ub.tpl, vb.tpl, m):
                bv = mdl.new_bool_var(f"eb_{ei}_{ui}_{vi}_{opt.mode}")
                bu[ui].append(bv)
                bv_l[vi].append(bv)
                pairs.append(EdgeVar(bv, opt))
    for ui, b_row in enumerate(bu):
        mdl.add(sum(b_row) == uh[ui])
    for vi, b_row in enumerate(bv_l):
        mdl.add(sum(b_row) == vh[vi])
    return pairs


def edge_pairs(
    mdl: cp_model.CpModel,
    ei: int,
    u_pool: Sequence[CutCandidate],
    po: int,
    v_pool: Sequence[CutCandidate],
    pi: int,
    xu: Sequence[cp_model.IntVar],
    xv: Sequence[cp_model.IntVar],
    m: Machine,
) -> list[EdgeVar]:
    uc, vc = quotient_edge(u_pool, po, v_pool, pi, m)
    return build_edge_polytope(mdl, ei, uc, vc, xu, xv, m)


def carry_bridge_us(
    ops: Sequence[Op],
    carry_edges: Sequence[CarryEdgeRef],
    chosen: Mapping[str, str],
    by_op: Mapping[str, Mapping[str, CutCandidate]],
    m: Machine,
) -> float:
    """Sum exact steady-state Fold carry_out -> carry_in translayout bridge latency."""
    total = 0.0
    for ce in carry_edges:
        u_nm, v_nm = ops[ce.src_idx].name, ops[ce.dst_idx].name
        cu, cv = (
            by_op.get(u_nm, {}).get(chosen.get(u_nm, "")),
            by_op.get(v_nm, {}).get(chosen.get(v_nm, "")),
        )
        if (
            cu is None
            or cv is None
            or ce.src_port >= len(cu.out_cuts)
            or ce.dst_port >= len(cv.in_cuts)
        ):
            continue
        opt = translayout.resolve(cu.out_cuts[ce.src_port], cv.in_cuts[ce.dst_port], m)
        if opt is None:
            return float("inf")
        total += opt.total_us
    return total


def add_flow_carry_edges(
    mdl: cp_model.CpModel,
    pools: Sequence[Sequence[CutCandidate]],
    xv: Sequence[Sequence[cp_model.IntVar]],
    oe: Sequence[cp_model.IntVar],
    loads: Mapping[Engine, list[cp_model.LinearExprT]],
    edge_base: int,
    carry_edges: Sequence[CarryEdgeRef],
    m: Machine,
) -> None:
    """Price steady-state Fold carry_out -> carry_in bridges ahead of carry_in consumers."""
    for bi, ce in enumerate(carry_edges):
        pairs = edge_pairs(
            mdl,
            edge_base + bi,
            pools[ce.src_idx],
            ce.src_port,
            pools[ce.dst_idx],
            ce.dst_port,
            xv[ce.src_idx],
            xv[ce.dst_idx],
            m,
        )
        bt: list[cp_model.LinearExprT] = []
        for ev in pairs:
            if (d := round(ev.opt.total_us * 10)) > 0 and ev.opt.steps:
                loads[ev.opt.steps[0].engine].append(d * ev.var)
                bt.append(d * ev.var)
        if bt:
            d_io = cp_model.LinearExpr.sum(
                [
                    round(c.io_delay(ce.dst_port, 0) * 10) * xv[ce.dst_idx][k]
                    for k, c in enumerate(pools[ce.dst_idx])
                ]
            )
            mdl.add(oe[ce.dst_idx] >= cp_model.LinearExpr.sum(bt) + d_io)


def bind_edge_spans(
    mdl: cp_model.CpModel,
    ei: int,
    pfx: str,
    owner: int,
    src_end: cp_model.IntVar | None,
    dst_ready: cp_model.IntVar,
    pairs: Sequence[EdgeVar],
    add_span: Callable[
        [int, Engine, int | cp_model.IntVar, cp_model.IntVar | None, bool],
        tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar],
    ],
    *,
    link_noop: bool,
) -> None:
    by_e: dict[Engine | None, list[EdgeVar]] = {}
    for ev in pairs:
        by_e.setdefault(ev.opt.steps[0].engine if ev.opt.steps else None, []).append(ev)
    for eng, epairs in by_e.items():
        if eng is None and not link_noop:
            continue
        mv = mdl.new_bool_var(f"{pfx}m_{ei}_{eng.value if eng else 'n'}")
        mdl.add(mv == sum(ev.var for ev in epairs))
        if eng is None:
            if src_end is not None:
                mdl.add(dst_ready >= src_end).only_enforce_if(mv)
            continue
        bd = mdl.new_int_var(
            0, max(round(ev.opt.total_us * 10) for ev in epairs), f"{pfx}d_{ei}_{eng.value}"
        )
        mdl.add(bd == sum(round(ev.opt.total_us * 10) * ev.var for ev in epairs))
        sw_e = any(s.switch_active for ev in pairs for s in ev.opt.steps if s.engine == eng)
        bsv, bev, _ = add_span(owner, eng, bd, mv, sw_e)
        if src_end is not None:
            mdl.add(bsv >= src_end).only_enforce_if(mv)
        mdl.add(dst_ready >= bev).only_enforce_if(mv)


def add_sched_carry_edges(
    mdl: cp_model.CpModel,
    pools: Sequence[Sequence[CutCandidate]],
    xv: Sequence[Sequence[cp_model.IntVar]],
    in_r: Mapping[tuple[int, int], cp_model.IntVar],
    add_span: Callable[
        [int, Engine, int | cp_model.IntVar, cp_model.IntVar | None, bool],
        tuple[cp_model.IntVar, cp_model.IntVar, cp_model.IntervalVar],
    ],
    edge_base: int,
    carry_edges: Sequence[CarryEdgeRef],
    m: Machine,
) -> None:
    """Schedule steady-state Fold carry_out -> carry_in bridge spans before carry_in consumers."""
    for bi, ce in enumerate(carry_edges):
        ei = edge_base + bi
        pairs = edge_pairs(
            mdl,
            ei,
            pools[ce.src_idx],
            ce.src_port,
            pools[ce.dst_idx],
            ce.dst_port,
            xv[ce.src_idx],
            xv[ce.dst_idx],
            m,
        )
        bind_edge_spans(
            mdl,
            ei,
            "c",
            ce.dst_idx,
            None,
            in_r[(ce.dst_idx, ce.dst_port)],
            pairs,
            add_span,
            link_noop=False,
        )
