"""Single-function §2a multicell solver with policy-key alignment and per-cell SRAM checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir.program import Branch, Fold, FrozenMapping, Node, Program, SsaError, Window
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space.cuts import CutCandidate
from ..space.layout import infer_rows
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
    regimes: tuple[tuple[str, ...], ...] = ()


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


def _solve_single_regime(
    cells: Sequence[Program],
    domains_per_cell: Sequence[Mapping[str, Sequence[CutCandidate]]],
    machine: Machine,
    w_vec: tuple[float, ...],
    op_names: list[str],
    max_plans: int,
    max_expansions: int,
) -> MulticellResult:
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

    per_cell_lb: dict[str, float] = {}
    for prog, cm in zip(cells, policy_lookup, strict=True):
        sub_dom = {op: tuple(cm[op][pk] for pk in shared_policies[op]) for op in op_names}
        cert = solve_flat_exact(
            prog, sub_dom, machine, max_plans=max_plans, max_expansions=max_expansions
        )
        per_cell_lb[prog.name] = cert.lower_bound_us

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

    init_pol = {
        op: min(
            shared_policies[op],
            key=lambda pk: sum(
                w * cm[op][pk].cp_us() for cm, w in zip(policy_lookup, w_vec, strict=True)
            ),
        )
        for op in op_names
    }
    best = _eval_policy(init_pol)
    if best is None:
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
        (tuple(p.name for p in cells),),
    )


def prove_multicell_optimal(
    cells: Sequence[Program],
    domains_per_cell: Sequence[Mapping[str, Sequence[CutCandidate]]],
    machine: Machine,
    *,
    weights: Sequence[float] | None = None,
    max_plans: int = 500,
    max_expansions: int = 1500,
    max_regimes: int = 1,
) -> MulticellResult:
    """Select shared §2a policy (or 2-regime hardware threshold when max_regimes >= 2)."""
    if not cells or len(cells) != len(domains_per_cell) or max_regimes < 1:
        raise SsaError(
            "multicell solver requires non-empty matching cells, domains, and regimes>=1"
        )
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

    if max_regimes == 1 or len(cells) < 2:
        return _solve_single_regime(
            cells, domains_per_cell, machine, w_vec, op_names, max_plans, max_expansions
        )

    best_res: MulticellResult | None = None
    try:
        best_res = _solve_single_regime(
            cells, domains_per_cell, machine, w_vec, op_names, max_plans, max_expansions
        )
    except SsaError:
        best_res = None

    order = sorted(
        range(len(cells)),
        key=lambda i: (
            infer_rows(cells[i].tensors.get(cells[i].inputs[0])) if cells[i].inputs else 0
        ),
    )
    for k in range(1, len(order)):
        left_i, right_i = order[:k], order[k:]
        try:
            l_res = _solve_single_regime(
                [cells[i] for i in left_i],
                [domains_per_cell[i] for i in left_i],
                machine,
                tuple(w_vec[i] for i in left_i),
                op_names,
                max_plans,
                max_expansions,
            )
            r_res = _solve_single_regime(
                [cells[i] for i in right_i],
                [domains_per_cell[i] for i in right_i],
                machine,
                tuple(w_vec[i] for i in right_i),
                op_names,
                max_plans,
                max_expansions,
            )
        except SsaError:
            continue
        comb_ub = l_res.weighted_ub_us + r_res.weighted_ub_us
        comb_lb = min(comb_ub, l_res.weighted_lb_us + r_res.weighted_lb_us)
        if best_res is None or comb_ub < best_res.weighted_ub_us - 1e-6:
            merged_c = {**l_res.per_cell_chosen.to_dict(), **r_res.per_cell_chosen.to_dict()}
            merged_u = {**l_res.per_cell_ub_us.to_dict(), **r_res.per_cell_ub_us.to_dict()}
            merged_l = {**l_res.per_cell_lb_us.to_dict(), **r_res.per_cell_lb_us.to_dict()}
            best_res = MulticellResult(
                r_res.policy_chosen,
                FrozenMapping(merged_c),
                FrozenMapping(merged_u),
                FrozenMapping(merged_l),
                comb_ub,
                comb_lb,
                True,
                (l_res.regimes[0], r_res.regimes[0]),
            )
    if best_res is None:
        raise SsaError("no single- or two-regime §2a policy satisfies per-cell legality")
    return best_res
