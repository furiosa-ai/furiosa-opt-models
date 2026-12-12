"""Single-function multicell solver with policy-key alignment and per-cell SRAM checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir.program import FrozenMapping, Program, SsaError
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space.cuts import CutCandidate
from ..space.ops import populate_raw
from .multicell_branch import (
    BranchEvidence as BranchEvidence,
    HardwareConstraint as HardwareConstraint,
    LeafBranchSpec as LeafBranchSpec,
    cell_rows,
    run_regime_dp,
)
from .solve import solve_flat_exact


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
    branch: LeafBranchSpec | None = None
    regime_branches: tuple[LeafBranchSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class PolicyEval:
    weighted_us: float
    ubs: dict[str, float]
    chosen_all: dict[str, dict[str, str]]


def solve_single_regime(
    cells: Sequence[Program],
    domains_per_cell: Sequence[Mapping[str, Sequence[CutCandidate]]],
    machine: Machine,
    w_vec: tuple[float, ...],
    op_names: list[str],
    max_plans: int,
    max_expansions: int,
    raw_per_cell: Sequence[Mapping[str, Sequence[CutCandidate]]] | None = None,
) -> MulticellResult:
    lookup: list[dict[str, dict[str, CutCandidate]]] = []
    eff_doms: list[dict[str, Sequence[CutCandidate]]] = [dict(d) for d in domains_per_cell]
    for dom in eff_doms:
        cm: dict[str, dict[str, CutCandidate]] = {}
        for op in op_names:
            bp: dict[str, CutCandidate] = {}
            for c in dom[op]:
                pk = c.policy_key or c.name
                if pk not in bp or c.cp_us() < bp[pk].cp_us():
                    bp[pk] = c
            cm[op] = bp
        lookup.append(cm)
    shared: dict[str, list[str]] = {}
    for op in op_names:
        common = set.intersection(*(set(cm[op]) for cm in lookup))
        if not common:
            raw_sets = (
                [r[op] for r in raw_per_cell]
                if raw_per_cell is not None
                else [
                    populate_raw(p, machine, chips=machine.chips, only_ops=frozenset({op}))[op]
                    for p in cells
                ]
            )
            raw_maps = [{(c.policy_key or c.name): c for c in rs} for rs in raw_sets]
            if r_common := set.intersection(*(set(rm) for rm in raw_maps)):
                for i, rm in enumerate(raw_maps):
                    extra = [rm[pk] for pk in sorted(r_common) if pk not in lookup[i][op]]
                    for c in extra:
                        lookup[i][op][c.policy_key or c.name] = c
                    if extra:
                        eff_doms[i][op] = (*eff_doms[i][op], *extra)
                common = r_common
        if not common:
            raise SsaError(f"no shared policy_key across all cells for op {op!r}")
        shared[op] = sorted(common)
    lbs = {}
    for p, cm in zip(cells, lookup, strict=True):
        sub_d = {o: tuple(cm[o][pk] for pk in shared[o]) for o in op_names}
        lbs[p.name] = solve_flat_exact(
            p, sub_d, machine, max_plans=max_plans, max_expansions=max_expansions
        ).lower_bound_us

    def eval_pol(pa: Mapping[str, str]) -> PolicyEval | None:
        w_sum, ubs, ch_all = 0.0, {}, {}
        for p, dom, cm, w in zip(cells, eff_doms, lookup, w_vec, strict=True):
            cc = {o: cm[o][pa[o]].name for o in op_names}
            res = replay_program_primal(p, cc, dom, machine)
            if res.timeline is None or res.errors:
                return None
            ubs[p.name], ch_all[p.name] = res.timeline.makespan_us, cc
            w_sum += w * res.timeline.makespan_us
        return PolicyEval(w_sum, ubs, ch_all)

    init = {
        o: min(
            shared[o],
            key=lambda pk: sum(w * cm[o][pk].cp_us() for cm, w in zip(lookup, w_vec, strict=True)),
        )
        for o in op_names
    }
    if (best := eval_pol(init)) is None:
        init = {
            o: min(shared[o], key=lambda pk: max(cm[o][pk].sram_pages for cm in lookup))
            for o in op_names
        }
        best = eval_pol(init)
    if best is None:
        raise SsaError("no shared policy satisfies per-cell SRAM liveness across all cells")
    bpol = dict(init)
    for op in op_names:
        for pk in shared[op]:
            if (
                pk != bpol[op]
                and (r := eval_pol({**bpol, op: pk})) is not None
                and r.weighted_us < best.weighted_us - 1e-6
            ):
                bpol, best = {**bpol, op: pk}, r
    w_lb = min(best.weighted_us, sum(w * lbs[p.name] for p, w in zip(cells, w_vec, strict=True)))
    per_c = FrozenMapping({k: FrozenMapping(v) for k, v in best.chosen_all.items()})
    maps = (FrozenMapping(bpol), per_c, FrozenMapping(best.ubs), FrozenMapping(lbs))
    return MulticellResult(*maps, best.weighted_us, w_lb, True, (tuple(p.name for p in cells),))


def prove_multicell_optimal(
    cells: Sequence[Program],
    domains_per_cell: Sequence[Mapping[str, Sequence[CutCandidate]]],
    machine: Machine,
    *,
    weights: Sequence[float] | None = None,
    max_plans: int = 500,
    max_expansions: int = 1500,
    max_regimes: int = 4,
    branch_drain_us: float | None = None,
    raw_domains_per_cell: Sequence[Mapping[str, Sequence[CutCandidate]]] | None = None,
) -> MulticellResult:
    if not cells or len(cells) != len(domains_per_cell) or max_regimes < 1:
        raise SsaError(
            "multicell solver requires non-empty matching cells, domains, and regimes>=1"
        )
    drain_pen = machine.branch_exit_drain_us if branch_drain_us is None else float(branch_drain_us)
    if drain_pen < 0.0:
        raise SsaError("branch_drain_us must be non-negative")
    for p in cells:
        if p.contains_branch():
            raise SsaError(
                f"multicell solver rejects Branch in {p.name!r}; use a single-function kernel"
            )
    w_vec = (
        tuple(1.0 / len(cells) for _ in cells)
        if weights is None
        else tuple(float(w) for w in weights)
    )
    if len(w_vec) != len(cells) or any(w <= 0.0 for w in w_vec):
        raise SsaError("multicell weights must be positive and match cell count")
    op_names = [o.name for o in cells[0].all_ops()]
    for p in cells[1:]:
        if [o.name for o in p.all_ops()] != op_names:
            raise SsaError(f"cell {p.name!r} op list does not match {cells[0].name!r}")

    def run(ix: Sequence[int]) -> MulticellResult:
        cs, ds, ws = (
            [cells[i] for i in ix],
            [domains_per_cell[i] for i in ix],
            tuple(w_vec[i] for i in ix),
        )
        rs = [raw_domains_per_cell[i] for i in ix] if raw_domains_per_cell is not None else None
        return solve_single_regime(cs, ds, machine, ws, op_names, max_plans, max_expansions, rs)

    all_ix = list(range(len(cells)))
    if max_regimes == 1 or len(cells) < 2:
        return run(all_ix)

    def safe_run(ix: Sequence[int]) -> MulticellResult | None:
        try:
            return run(ix)
        except SsaError:
            return None

    order = sorted(all_ix, key=lambda i: cell_rows(cells[i]))
    plan = run_regime_dp(
        order,
        cells,
        domains_per_cell,
        op_names,
        machine,
        sum(w_vec),
        drain_pen,
        max_regimes,
        safe_run,
    )
    if plan is None:
        raise SsaError("no single- or multi-regime policy satisfies per-cell legality")
    segs = [s for s in plan.segs if isinstance(s, MulticellResult)]
    if len(segs) == 1:
        return segs[0]
    mc: dict[str, FrozenMapping[str, str]] = {}
    mu: dict[str, float] = {}
    ml: dict[str, float] = {}
    for s in segs:
        mc.update(s.per_cell_chosen.to_dict())
        mu.update(s.per_cell_ub_us.to_dict())
        ml.update(s.per_cell_lb_us.to_dict())
    rbs = tuple(plan.branches)
    clb = min(plan.eff_ub, plan.total_lb)
    return MulticellResult(
        segs[-1].policy_chosen,
        FrozenMapping(mc),
        FrozenMapping(mu),
        FrozenMapping(ml),
        plan.eff_ub,
        clb,
        True,
        tuple(s.regimes[0] for s in segs),
        rbs[0] if rbs else None,
        rbs,
    )
