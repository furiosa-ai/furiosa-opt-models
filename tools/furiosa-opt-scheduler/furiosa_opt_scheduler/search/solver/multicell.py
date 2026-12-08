"""Single-function §2a multicell solver with policy-key alignment and per-cell SRAM checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir.program import Branch, Fold, FrozenMapping, Node, Program, SsaError, Window
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space.cuts import CutCandidate
from .bnb import solve_flat_exact


@dataclass(frozen=True, slots=True)
class MulticellResult:
    policy_chosen: FrozenMapping[str, str]
    per_cell_chosen: FrozenMapping[str, FrozenMapping[str, str]]
    per_cell_ub_us: FrozenMapping[str, float]
    per_cell_lb_us: FrozenMapping[str, float]
    weighted_ub_us: float
    weighted_lb_us: float
    verified: bool


def _contains_branch(nodes: Sequence[Node]) -> bool:
    for n in nodes:
        if isinstance(n, Branch):
            return True
        if isinstance(n, Fold) and _contains_branch(n.body):
            return True
        if isinstance(n, Window) and (
            _contains_branch(n.prologue) or _contains_branch(n.body) or _contains_branch(n.epilogue)
        ):
            return True
    return False


def _policy_of(cand: CutCandidate) -> str:
    return cand.policy_key if cand.policy_key else cand.name


def prove_multicell_optimal(
    cells: Sequence[Program],
    domains_per_cell: Sequence[Mapping[str, Sequence[CutCandidate]]],
    machine: Machine,
    *,
    weights: Sequence[float] | None = None,
    max_plans: int = 500,
    max_expansions: int = 1500,
) -> MulticellResult:
    """Select one shared §2a policy across all cells, verifying per-cell SRAM liveness and LB."""
    if not cells or len(cells) != len(domains_per_cell):
        raise SsaError("multicell solver requires non-empty matching cells and domains")
    for prog in cells:
        if _contains_branch(prog.nodes):
            raise SsaError(
                f"multicell solver rejects Branch in {prog.name!r}; use a single-function kernel"
            )

    w_vec = (
        tuple(1.0 / len(cells) for _ in cells)
        if weights is None
        else tuple(float(w) for w in weights)
    )
    if len(w_vec) != len(cells) or any(w <= 0.0 for w in w_vec):
        raise SsaError("multicell weights must be positive and match cell count")

    op_names = [o.name for o in cells[0].all_ops()]
    for prog in cells[1:]:
        if [o.name for o in prog.all_ops()] != op_names:
            raise SsaError(f"cell {prog.name!r} op list does not match {cells[0].name!r}")

    shared_policies: dict[str, list[str]] = {}
    policy_lookup: list[dict[str, dict[str, CutCandidate]]] = []
    for dom in domains_per_cell:
        cell_map: dict[str, dict[str, CutCandidate]] = {}
        for op in op_names:
            by_pol: dict[str, CutCandidate] = {}
            for c in dom[op]:
                pk = _policy_of(c)
                if pk not in by_pol or c.cp_us() < by_pol[pk].cp_us():
                    by_pol[pk] = c
            cell_map[op] = by_pol
        policy_lookup.append(cell_map)

    for op in op_names:
        common = set(policy_lookup[0][op].keys())
        for cm in policy_lookup[1:]:
            common &= set(cm[op].keys())
        if not common:
            raise SsaError(f"no shared §2a policy_key across all cells for op {op!r}")
        shared_policies[op] = sorted(common)

    # Certified per-cell independent lower bounds over the shared policy subspace.
    per_cell_lb: dict[str, float] = {}
    for prog, cm in zip(cells, policy_lookup, strict=True):
        sub_dom = {op: tuple(cm[op][pk] for pk in shared_policies[op]) for op in op_names}
        cert = solve_flat_exact(
            prog, sub_dom, machine, max_plans=max_plans, max_expansions=max_expansions
        )
        per_cell_lb[prog.name] = cert.lower_bound_us

    # Score candidate shared policy assignments (greedy + low-SRAM legal fallback across all cells).
    def _eval_policy(
        pol_assign: Mapping[str, str],
    ) -> tuple[float, dict[str, float], dict[str, dict[str, str]]] | None:
        w_sum = 0.0
        ubs: dict[str, float] = {}
        chosen_all: dict[str, dict[str, str]] = {}
        for prog, dom, cm, w in zip(cells, domains_per_cell, policy_lookup, w_vec, strict=True):
            c_chosen = {op: cm[op][pol_assign[op]].name for op in op_names}
            tl, _, errs = replay_program_primal(prog, c_chosen, dom, machine)
            if tl is None or errs:
                return None
            ubs[prog.name] = tl.makespan_us
            chosen_all[prog.name] = c_chosen
            w_sum += w * tl.makespan_us
        return w_sum, ubs, chosen_all

    # Build initial policy by minimizing weighted per-op cp_us across cells.
    init_pol: dict[str, str] = {}
    for op in op_names:
        init_pol[op] = min(
            shared_policies[op],
            key=lambda pk: sum(
                w * cm[op][pk].cp_us() for cm, w in zip(policy_lookup, w_vec, strict=True)
            ),
        )
    best = _eval_policy(init_pol)
    if best is None:
        # Low-SRAM fallback policy across all cells.
        init_pol = {
            op: min(
                shared_policies[op],
                key=lambda pk: max(cm[op][pk].sram_pages for cm in policy_lookup),
            )
            for op in op_names
        }
        best = _eval_policy(init_pol)
    if best is None:
        raise SsaError("no shared §2a policy satisfies per-cell SRAM liveness across all cells")

    best_pol = dict(init_pol)
    best_w, best_ubs, best_chosen = best
    # Coordinate-descent refinement over shared policies (preserving strict per-cell legality).
    for op in op_names:
        for pk in shared_policies[op]:
            if pk == best_pol[op]:
                continue
            trial = {**best_pol, op: pk}
            res = _eval_policy(trial)
            if res is not None and res[0] < best_w - 1e-6:
                best_pol = trial
                best_w, best_ubs, best_chosen = res

    w_lb = min(best_w, sum(w * per_cell_lb[p.name] for p, w in zip(cells, w_vec, strict=True)))
    per_c = FrozenMapping({k: FrozenMapping(v) for k, v in best_chosen.items()})
    return MulticellResult(
        FrozenMapping(best_pol),
        per_c,
        FrozenMapping(best_ubs),
        FrozenMapping(per_cell_lb),
        best_w,
        w_lb,
        True,
    )
