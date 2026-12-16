"""Sound `F0`/`F1` lower bounds and `Space[Topology, Proof]` Branch-and-Bound solver."""

from __future__ import annotations

import math
from collections.abc import Callable

from ...cost import Shape
from ...cost import floor as cost_floor
from ...ir.schedule import ScheduleIr
from ...ir.visa import VisaIr
from ...machine import Duration
from .. import program as pg
from ..solver.adapt import (
    ModelInvalid,
    ProvenInfeasible,
    RegionOutcome,
    RegionSolution,
    Unknown,
    solve_region,
)
from ..solver.partition.validate import RegionQuery, SolveBestOutcome, SolvedRegion
from . import ops, topology, validity
from .proof import Bounded, Funnel, Infeasible, Invalid, Nogood, Solved, StepOutcome
from .topology import Topology

__all__ = ["fast_floor", "floor", "program_floor", "solve_best", "solve_space"]


def fast_floor(cand: Topology, base: ScheduleIr, visa: VisaIr, query: RegionQuery) -> float:
    """Computes a `< 0.5 ms` sound `F0` physical lower bound for `cand`."""
    corners = query.envelope.corners()
    if not corners:
        return 0.0
    m, targets = query.target.machine, dict(query.corner_targets)
    fl_base = query.floor_schedule or base
    fl_sched = fl_base if cand.splits else cand.schedule

    def ratio(s: Shape) -> float:
        num = math.floor(cost_floor(fl_sched, visa, s, m, single_period=True).duration.nanoseconds)
        tgt = targets.get(s) or cost_floor(fl_base, visa, s, m, single_period=True).duration
        return num / max(1, tgt.to_ticks())

    return max((ratio(s) for s in corners), default=0.0)


def program_floor(prog: pg.Program) -> float:
    """Computes a `< 0.5 ms` sound `F1` lower bound from `prog.laws` (`<= OPT(prog)`)."""
    n_shapes = len(prog.parameters.shapes)
    if n_shapes == 0:
        return 0.0
    finite = prog.objective.metric == pg.ObjectiveMetric.FINITE_EXECUTION_LATENCY
    layers = max(1, prog.objective.layers) if finite else 1
    factor = (layers - 1) / layers if (finite and layers > 1) else 1.0
    z_ops = frozenset(
        i for i, chs in enumerate(prog.parameters.choices) if all(ch.shift_max == 0 for ch in chs)
    )
    durs: list[dict[int, dict[int, int]]] = [{} for _ in range(n_shapes)]
    caps: list[list[pg.law.Capacity]] = [[] for _ in range(n_shapes)]
    precs: list[list[pg.law.Precedence]] = [[] for _ in range(n_shapes)]
    for entry in prog.laws:
        match entry:
            case pg.law.Duration():
                durs[entry.shape][entry.operation] = {
                    cid: math.floor(iv.lower.nanoseconds) for cid, iv in entry.table
                }
            case pg.law.Capacity() if entry.limit >= 1:
                caps[entry.shape].append(entry)
            case pg.law.Precedence() if entry.distance == 0:
                precs[entry.shape].append(entry)
            case _:
                pass

    best = 0.0
    for s in range(n_shapes):
        tgt = max(1, prog.objective.target_duration(s).to_ticks())
        fl_ticks = math.floor(prog.objective.shape_floors[s][1].duration.nanoseconds)
        dur_s = durs[s]
        min_d = {op: min(tbl.values(), default=0) for op, tbl in dur_s.items()}
        lb_ticks = float(max(fl_ticks, max(min_d.values(), default=0)))

        for cap in caps[s]:
            uncond: dict[int, int] = {}
            by_ch: dict[tuple[int, int], int] = {}
            owners: set[int] = set()
            for d in cap.demands:
                if d.owner is None or d.begin != d.owner or d.ends != (d.owner,) or d.amount <= 0:
                    continue
                owners.add(d.owner)
                if d.choice is None:
                    uncond[d.owner] = uncond.get(d.owner, 0) + d.amount
                else:
                    by_ch[(d.owner, d.choice)] = by_ch.get((d.owner, d.choice), 0) + d.amount
            area = sum(
                min(
                    (uncond.get(op, 0) + by_ch.get((op, cid), 0)) * d_lo
                    for cid, d_lo in dur_s[op].items()
                )
                for op in owners
                if dur_s.get(op)
            )
            lb_ticks = max(lb_ticks, area / cap.limit)

        adj: dict[int, list[int]] = {}
        indeg: dict[int, int] = {}
        for pr in precs[s]:
            if pr.shift_scope == pg.law.ShiftScope.NONE or (
                pr.producer in z_ops
                and (pr.shift_scope == pg.law.ShiftScope.PRODUCER or pr.consumer in z_ops)
            ):
                adj.setdefault(pr.producer, []).append(pr.consumer)
                indeg[pr.consumer] = indeg.get(pr.consumer, 0) + 1
                indeg.setdefault(pr.producer, indeg.get(pr.producer, 0))
        if indeg:
            dist = {u: min_d.get(u, 0) for u in indeg}
            queue = [u for u, deg in indeg.items() if deg == 0]
            seen = 0
            while queue:
                u = queue.pop()
                seen += 1
                for v in adj.get(u, ()):
                    dist[v] = max(dist[v], dist[u] + min_d.get(v, 0))
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        queue.append(v)
            if seen == len(indeg):
                lb_ticks = max(lb_ticks, float(max(dist.values(), default=0)))

        best = max(best, factor * (lb_ticks / tgt))
    return best


def floor(
    cand: Topology, base: ScheduleIr, visa: VisaIr, query: RegionQuery,
    prog: pg.Program | None = None,
) -> float:  # fmt: skip
    """Computes a sound topology-aware `max(F0, F1)` dimensionless lower bound."""
    f0 = fast_floor(cand, base, visa, query)
    if prog is None:
        fl_sched = query.floor_schedule or (None if cand.schedule is base else base)
        opts = pg.BuildOptions(fl_sched, query.corner_targets)
        prog = pg.build(cand.schedule, visa, query.envelope, query.target, opts)
    return max(f0, program_floor(prog))


def solve_space(
    schedule: ScheduleIr,
    visa: VisaIr,
    query: RegionQuery,
    solver: Callable[[pg.Program, Duration], RegionOutcome] = solve_region,
) -> tuple[SolveBestOutcome, Funnel]:
    """Solves all legal topologies via one `Space[Topology, Proof]` Branch-and-Bound chain."""
    f0_cache: dict[tuple[tuple[str, str, str], ...], float] = {}
    lb_cache: dict[tuple[tuple[str, str, str], ...], float] = {}
    programs: dict[tuple[tuple[str, str, str], ...], pg.Program] = {}

    def get_program(cand: Topology) -> pg.Program:
        key = topology.canonical(cand)
        if key not in programs:
            fl_sched = query.floor_schedule or (None if cand.schedule is schedule else schedule)
            opts = pg.BuildOptions(fl_sched, query.corner_targets)
            programs[key] = pg.build(cand.schedule, visa, query.envelope, query.target, opts)
        return programs[key]

    def order_key(cand: Topology) -> float:
        f0 = f0_cache.setdefault(topology.canonical(cand), fast_floor(cand, schedule, visa, query))
        if not (cand.splits or cand.fission or cand.interchange):
            return f0
        return f0 + (1e-4 if cand.fission else 2e-4 + 1e-9 * sum(sp.tile for sp in cand.splits))

    def bound_of(cand: Topology) -> float:
        key = topology.canonical(cand)
        if key in lb_cache:
            return lb_cache[key]
        f0 = f0_cache.setdefault(key, fast_floor(cand, schedule, visa, query))
        if query.expired(0.0) and key not in programs:
            return f0
        lb_cache[key] = max(f0, program_floor(get_program(cand)))
        return lb_cache[key]

    expanded = ops.pure(Topology(schedule)).bind(
        lambda s: topology.expand(s, visa, query.envelope, query.target)
    )
    space = ops.order(
        ops.reject(
            ops.narrow(
                ops.unique(expanded, topology.canonical),
                lambda c: validity.check(c, visa, query.envelope, query.target),
            )
        ),
        order_key,
    )
    has_alt, total, state = any(c.fission or c.splits for c in space.items), len(space.items), [0]

    def run_step(cand: Topology, best_upper: float) -> StepOutcome[SolvedRegion]:
        idx = state[0]
        state[0] = idx + 1
        rem_b, left = query.remaining().microseconds, max(1, total - idx)
        if idx == 0:
            base_share = rem_b if not has_alt else max(rem_b * 0.48, rem_b / left)
            floor_b = min(query.budget.microseconds, 350_000.0)
            sub_b = Duration(max(floor_b, min(rem_b, base_share)))
        else:
            floor_us = 0.0 if query.expired(0.0) else (580_000.0 if cand.fission else 250_000.0)
            sub_b = Duration(max(50_000.0, min(max(floor_us, rem_b / left), max(floor_us, rem_b))))
        program = get_program(cand)
        match solver(program, sub_b):
            case RegionSolution() as res:
                region = SolvedRegion(
                    cand.schedule, program, res, cand.fission, cand.interchange,
                    query.corner_targets, cand.splits,
                )  # fmt: skip
                return Solved(region, res.dual_lower, res.primal_upper, res.optimal)
            case Unknown(lower_bound=lb):
                return Bounded(lower=lb)
            case ProvenInfeasible(constraints=cons):
                dm_fail = any("cap_dm" in name for name in cons)
                ng = Nogood(cand.live()) if dm_fail and cand.live() else None
                return Infeasible(",".join(cons) or "infeasible", ng)
            case ModelInvalid(reason=reason):
                return Invalid(reason)

    folded = ops.solve(
        space, run_step, bound=bound_of,
        stop=lambda c: query.expired(0.0) or (not c.fission and query.expired(0.2)),
    )  # fmt: skip
    if folded.invalid is not None:
        return ModelInvalid(folded.invalid), folded.funnel
    if folded.winner is None:
        if math.isfinite(folded.lower):
            return Unknown(lower_bound=folded.lower), folded.funnel
        return ProvenInfeasible(folded.reasons or ("infeasible",)), folded.funnel
    win = folded.winner
    merged = RegionSolution(win.solution.assignment, folded.lower, folded.upper, folded.optimal)
    out = SolvedRegion(
        win.schedule, win.program, merged, win.fission, win.interchange,
        query.corner_targets, win.splits,
    )  # fmt: skip
    return out, folded.funnel


def solve_best(
    schedule: ScheduleIr,
    visa: VisaIr,
    query: RegionQuery,
    solver: Callable[[pg.Program, Duration], RegionOutcome] = solve_region,
) -> SolveBestOutcome:
    """Solves all legal topologies with sound `Space[Topology, Proof]` Branch-and-Bound pruning."""
    return solve_space(schedule, visa, query, solver=solver)[0]
