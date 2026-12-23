"""Pure CP-SAT scheduler for Stage-2 outer-layer boundary & weight placement."""

from __future__ import annotations

from dataclasses import dataclass

from ortools.sat.python import cp_model

from .benders_sub import configure_solver
from .modulo import enforce_if

__all__ = ["BoundaryProblem", "BoundarySolution", "solve_boundary_cpsat"]


@dataclass(frozen=True, slots=True)
class BoundaryProblem:
    """Domain-agnostic fixed-duration boundary scheduling instance with optional `1+n+1` shifts."""

    durations: tuple[int, ...]
    engines: tuple[frozenset[int], ...]
    edges: tuple[tuple[int, int], ...]
    shiftable: frozenset[int]
    engine_ids: tuple[int, ...]
    non_straddle: tuple[tuple[int, tuple[int, ...], int], ...] = ()
    shift_after: tuple[tuple[int, int], ...] = ()
    alap_nodes: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class BoundarySolution:
    """Solved start ticks, period, and shifted node indices."""

    period: int
    starts: tuple[int, ...]
    shifted: frozenset[int]
    optimal: bool


def solve_boundary_cpsat(
    problem: BoundaryProblem,
    budget_s: float = 4.0,
) -> BoundarySolution | None:
    """Solves `problem` to minimum period, then polishes compute ASAP and weights just-in-time."""
    n_tot = len(problem.durations)
    horizon = sum(problem.durations)
    model = cp_model.CpModel()
    per = model.new_int_var(0, horizon, "per")
    sts = [model.new_int_var(0, horizon, f"st_{i}") for i in range(n_tot)]
    ens = [model.new_int_var(0, horizon, f"en_{i}") for i in range(n_tot)]
    shs = {i: model.new_bool_var(f"sh_{i}") for i in sorted(problem.shiftable)}
    for i in range(n_tot):
        model.add(ens[i] == sts[i] + problem.durations[i])
        model.add(ens[i] <= per)
    for u, v in problem.edges:
        if u in shs:
            enforce_if(model.add(ens[u] <= sts[v]), shs[u].negated())
            enforce_if(model.add(ens[v] <= sts[u]), shs[u])
        else:
            model.add(ens[u] <= sts[v])

    for rid in problem.engine_ids:
        ivs = [
            model.new_interval_var(sts[i], problem.durations[i], ens[i], f"iv_{rid}_{i}")
            for i in range(n_tot)
            if rid in problem.engines[i]
        ]
        if len(ivs) >= 2:
            model.add_no_overlap(ivs)

    for k, (prod, cons, big) in enumerate(problem.non_straddle):
        if not cons:
            continue
        bef = model.new_bool_var(f"ns_{k}")
        for c in cons:
            enforce_if(model.add(ens[c] <= sts[big]), bef)
        enforce_if(model.add(ens[big] <= sts[prod]), bef.negated())

    for sh_u, after_v in problem.shift_after:
        if sh_u in shs:
            enforce_if(model.add(ens[after_v] <= sts[sh_u]), shs[sh_u])

    model.minimize(per)
    solver = configure_solver(n_tot, budget_s)
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    best_per = int(solver.value(per))
    is_opt = status == cp_model.OPTIMAL
    sh_fixed = {i for i, sv in shs.items() if int(solver.value(sv)) == 1}
    alap = problem.alap_nodes | sh_fixed
    model.add(per <= best_per)
    for i, sv in shs.items():
        model.add(sv == (1 if i in sh_fixed else 0))
    for i in range(n_tot):
        model.add_hint(sts[i], int(solver.value(sts[i])))
    model.minimize(
        sum(sts[i] for i in range(n_tot) if i not in alap)
        - sum(sts[i] for i in alap)
    )
    s2 = configure_solver(n_tot, min(1.5, budget_s * 0.4))
    if s2.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        solver = s2

    return BoundarySolution(
        period=best_per,
        starts=tuple(int(solver.value(sts[i])) for i in range(n_tot)),
        shifted=frozenset(sh_fixed),
        optimal=is_opt,
    )
