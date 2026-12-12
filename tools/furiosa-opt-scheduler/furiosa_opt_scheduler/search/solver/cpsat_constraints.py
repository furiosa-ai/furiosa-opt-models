"""Global CP-SAT contention guards (switch ring, TRF half) and PE code-budget knapsack."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from ortools.sat.python import cp_model

from ...ir.program import Engine, Op
from ...machine.spec import Machine
from ..space.cuts import CutCandidate

DIVERSE_TAGS: Sequence[str] = (
    "_pm",
    "_rt_",
    "_b1_",
    "_t256",
    "_t512",
    "_ni_",
    "_sub_",
    "_1w",
    "_kn",
    "_pref",
    "_eo",
    "_ser",
    "_csf",
    "_csh",
    "_w0p",
    "_pp2",
    "_unr",
    "_rol",
    "_eg",
    "_sepw",
    "_trfd",
    "_w256",
)


class SpanRef(NamedTuple):
    op_idx: int
    engine: Engine
    start: cp_model.IntVar
    end: cp_model.IntVar
    interval: cp_model.IntervalVar
    lit: cp_model.IntVar | None
    switch_active: bool
    trf_half: int


def add_code_budget_constraint(
    mdl: cp_model.CpModel,
    pools: Sequence[Sequence[CutCandidate]],
    xv: Sequence[Sequence[cp_model.IntVar]],
    budget_bytes: int,
) -> bool:
    """Enforce explicit global PE-6 code-region byte budget across all ops in the solver."""
    terms = [
        c.code_bytes * xv[i][k]
        for i, pool in enumerate(pools)
        for k, c in enumerate(pool)
        if c.code_bytes > 0
    ]
    if not terms:
        return False
    mdl.add(cp_model.LinearExpr.sum(terms) <= budget_bytes)
    return True


def add_pair_exclusion_or_penalty(
    mdl: cp_model.CpModel,
    lhs: SpanRef,
    rhs: SpanRef,
    penalty_scaled: int,
    tag: str,
) -> cp_model.LinearExprT | None:
    if penalty_scaled <= 0:
        return None
    l_before_r = mdl.new_bool_var(f"{tag}_lr")
    r_before_l = mdl.new_bool_var(f"{tag}_rl")
    ov = mdl.new_bool_var(f"{tag}_ov")
    conds = [x for x in (lhs.lit, rhs.lit) if x is not None]
    mdl.add(lhs.end <= rhs.start).only_enforce_if([*conds, l_before_r])
    mdl.add(rhs.end <= lhs.start).only_enforce_if([*conds, r_before_l])
    if conds:
        mdl.add(l_before_r + r_before_l + ov >= 1).only_enforce_if(conds)
    else:
        mdl.add(l_before_r + r_before_l + ov >= 1)
    return penalty_scaled * ov


def add_contention_constraints(
    mdl: cp_model.CpModel,
    spans: Sequence[SpanRef],
    m: Machine,
    *,
    time_scale: int = 10,
) -> list[cp_model.LinearExprT]:
    """Enforce pairwise Main/Sub switch exclusion and StoTrf vs live Main TRF-half exclusion."""
    penalties: list[cp_model.LinearExprT] = []
    main_sw = [s for s in spans if s.engine == Engine.MAIN and s.switch_active]
    sub_sw = [s for s in spans if s.engine == Engine.SUB and s.switch_active]
    sw_pen = round(m.switch_ring_contention_us * time_scale)
    if main_sw and sub_sw and sw_pen > 0:
        if len(main_sw) * len(sub_sw) <= 64:
            for ai, a in enumerate(main_sw):
                for bi, b in enumerate(sub_sw):
                    term = add_pair_exclusion_or_penalty(mdl, a, b, sw_pen, f"sw_{ai}_{bi}")
                    if term is not None:
                        penalties.append(term)
        else:
            mdl.add_no_overlap([*(s.interval for s in main_sw), *(s.interval for s in sub_sw)])

    main_trf = [s for s in spans if s.engine == Engine.MAIN and s.trf_half >= 0]
    sub_trf = [s for s in spans if s.engine == Engine.SUB and s.trf_half >= 0]
    trf_pen = round(m.trf_write_contention_us * time_scale)
    if main_trf and sub_trf and trf_pen > 0:
        pairs = [
            (a, b)
            for a in main_trf
            for b in sub_trf
            if a.trf_half == b.trf_half or a.trf_half == 2 or b.trf_half == 2
        ]
        if len(pairs) <= 64:
            for pi, (a, b) in enumerate(pairs):
                term = add_pair_exclusion_or_penalty(mdl, a, b, trf_pen, f"trf_{pi}")
                if term is not None:
                    penalties.append(term)
        else:
            for h in (0, 1):
                ivs = [s.interval for s in (*main_trf, *sub_trf) if s.trf_half in (h, 2)]
                if len(ivs) > 1:
                    mdl.add_no_overlap(ivs)
    return penalties


def make_solver(
    time_limit_s: float, workers: int = 1, *, interleave: bool = False
) -> cp_model.CpSolver:
    slv = cp_model.CpSolver()
    w = max(1, workers)
    slv.parameters.num_search_workers = w
    slv.parameters.random_seed = 42
    slv.parameters.max_deterministic_time = max(
        2.5 if interleave else 1.0, time_limit_s * (3.0 if interleave else 2.0)
    )
    if interleave and w > 1:
        slv.parameters.interleave_search = True
        slv.parameters.interleave_batch_size = min(4, w)
        slv.parameters.ignore_subsolvers.append("core")
    return slv


def enforce_global_code_budget(
    ops: Sequence[Op],
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    budget_bytes: int,
) -> dict[str, str]:
    """Solve an exact 0-1 knapsack over unique ops when multi-region code exceeds PE budget."""
    unique_ops: list[Op] = []
    seen: set[str] = set()
    for op in ops:
        if op.name not in seen and op.name in chosen:
            seen.add(op.name)
            unique_ops.append(op)
    by_op = {o.name: {c.name: c for c in domains.get(o.name, ())} for o in unique_ops}
    cur_bytes = sum(
        by_op[o.name][chosen[o.name]].code_bytes
        for o in unique_ops
        if chosen[o.name] in by_op[o.name]
    )
    if cur_bytes <= budget_bytes:
        return dict(chosen)
    mdl = cp_model.CpModel()
    opts_by_op: list[list[CutCandidate]] = []
    xv: list[list[cp_model.IntVar]] = []
    for i, o in enumerate(unique_ops):
        cur = by_op[o.name][chosen[o.name]]
        same_b = [
            c
            for c in domains.get(o.name, ())
            if c.boundary_key() == cur.boundary_key() and c.topology == cur.topology
        ]
        cands = same_b or [cur]
        opts_by_op.append(cands)
        xs = [mdl.new_bool_var(f"kb_{i}_{k}") for k in range(len(cands))]
        mdl.add_exactly_one(xs)
        xv.append(xs)
    add_code_budget_constraint(mdl, opts_by_op, xv, budget_bytes)
    mdl.minimize(
        cp_model.LinearExpr.sum(
            [
                round(c.cp_us() * 100) * xv[i][k]
                for i, cands in enumerate(opts_by_op)
                for k, c in enumerate(cands)
            ]
        )
    )
    slv = make_solver(0.25, 1)
    if slv.solve(mdl) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(chosen)
    out = dict(chosen)
    for i, o in enumerate(unique_ops):
        for k, c in enumerate(opts_by_op[i]):
            if slv.value(xv[i][k]):
                out[o.name] = c.name
                break
    return out
