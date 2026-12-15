"""SSA dependency graph and solved timing metadata for sibling step bundles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ....ir.schedule import Each, Run, Step
from ....ir.schedule import method as sm
from ....ir.work import ComputeUnit
from ...program import Choice

__all__ = ["BundleGraph", "PlanMap", "RunPlan", "build_dag", "lookup_plan"]


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Per-operation synthesis metadata derived from a solved `Assignment`."""

    choice: Choice
    shift: int
    start: int
    dual_unit: bool
    inner_shift: bool = False
    end: int = 0


PlanMap = Mapping[tuple[str, str], RunPlan]


@dataclass(frozen=True, slots=True)
class BundleGraph:
    """Immutable SSA dependency DAG and per-bundle scheduling metadata."""

    defs_list: tuple[frozenset[str], ...]
    uses_list: tuple[frozenset[str], ...]
    shifts: tuple[int, ...]
    durs: tuple[int, ...]
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    dma_weights: tuple[tuple[int, int], ...]
    priorities: tuple[tuple[int, int, int], ...]
    indeg: tuple[int, ...]
    adj: tuple[tuple[int, ...], ...]
    is_tdma: tuple[bool, ...]
    is_dma: tuple[bool, ...]
    is_pcie: tuple[bool, ...]
    is_comp: tuple[bool, ...]
    is_sub: tuple[bool, ...]
    crit_tdma: tuple[bool, ...]
    cons_start: tuple[int, ...]
    is_shifted_dma: tuple[bool, ...]
    is_each: tuple[bool, ...]


def lookup_plan(plans: PlanMap, run: Run) -> RunPlan | None:
    """Finds the `RunPlan` for `run`, stripping prologue/next suffixes from its output name."""
    base_out = run.output.removesuffix("_next").removesuffix("_init")
    return plans.get((run.named, base_out)) or plans.get((run.named, ""))


def build_dag(bundles: Sequence[tuple[Step, ...]], plans: PlanMap) -> BundleGraph:
    """Builds the SSA dependency DAG and timing/classification arrays for `bundles`."""

    def unpack_names(text: str | None) -> tuple[str, ...]:
        skip = ("_", "Default::default", "Default::default()", "Carry::zero", "Carry::zero()")
        cleaned = (text or "").replace("(", " ").replace(")", " ").replace(",", " ")
        return tuple(tok for tok in cleaned.split() if tok not in skip)

    def bundle_defs_uses(steps: tuple[Step, ...]) -> tuple[frozenset[str], frozenset[str]]:
        defs, uses = set[str](), set[str]()

        def walk_uses(body: tuple[Step, ...], bound: set[str], top: bool = False) -> None:
            for s in body:
                if isinstance(s, Run):
                    uses.update(opnd.name for opnd in s.operands if opnd.name not in bound)
                    names = (s.bind, *s.all_outputs())
                    if top:
                        defs.update(names)
                    bound.update(names)
                elif isinstance(s, Each):
                    uses.update(nm for nm in unpack_names(s.init) if nm not in bound)
                    walk_uses(s.body, bound | set(unpack_names(s.carry)))
                    b_names = unpack_names(s.bind)
                    if top:
                        defs.update(b_names)
                    bound.update(b_names)
                else:
                    walk_uses(s.then_body, set(bound))
                    walk_uses(s.else_body, set(bound))

        walk_uses(steps, set(), top=True)
        return frozenset(defs), frozenset(uses)

    def bundle_runs(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r
            for s in steps
            for r in (
                (s,)
                if isinstance(s, Run)
                else bundle_runs(s.body)
                if isinstance(s, Each)
                else (*bundle_runs(s.then_body), *bundle_runs(s.else_body))
            )
        ]

    n = len(bundles)
    prod: dict[str, int] = {}
    defs_list, uses_list = list[frozenset[str]](), list[frozenset[str]]()
    shifts, durs, starts, ends = list[int](), list[int](), list[int](), list[int]()
    dma_weights: list[tuple[int, int]] = []
    priorities: list[tuple[int, int, int]] = []
    for i, bundle in enumerate(bundles):
        defs, uses = bundle_defs_uses(bundle)
        for nm in defs:
            prod[nm] = i
        defs_list.append(defs)
        uses_list.append(uses)
        if len(bundle) == 1 and isinstance(bundle[0], Run):
            run, plan = bundle[0], lookup_plan(plans, bundle[0])
            st = plan.start if plan is not None else i
            dur = max(0, plan.end - plan.start) if plan is not None else 0
            out_dm = plan.choice.costs[-1].out_dm if plan is not None and plan.choice.costs else 0
            shifts.append(plan.shift if plan is not None else 0)
            durs.append(dur)
            starts.append(st)
            ends.append(st + dur)
            dma_weights.append((out_dm, dur))
            is_pcie_run = isinstance(run.method, sm.PdmaMethod)
            is_comp_run = not isinstance(
                run.method, sm.TdmaMethod | sm.PdmaMethod | sm.HbmMulticastMethod
            )
            rank = 0 if is_pcie_run else (2 if is_comp_run else 1)
            priorities.append((st, rank, i))
        else:
            r_plans = [p for r in bundle_runs(bundle) if (p := lookup_plan(plans, r)) is not None]
            st = min((p.start for p in r_plans), default=i)
            en = max((max(p.end, p.start) for p in r_plans), default=i)
            shifts.append(0)
            durs.append(0)
            starts.append(st)
            ends.append(en)
            dma_weights.append((0, 0))
            priorities.append((en, -1, i))

    indeg, adj, seen = [0] * n, [list[int]() for _ in range(n)], set[tuple[int, int]]()

    def add_edge(src: int, dst: int) -> None:
        if src != dst and (src, dst) not in seen:
            seen.add((src, dst))
            adj[src].append(dst)
            indeg[dst] += 1

    for dst, uses in enumerate(uses_list):
        for nm in uses:
            if (s := prod.get(nm)) is not None:
                add_edge(s, dst)
    for dst, bundle in enumerate(bundles):
        if len(bundle) == 1 and isinstance(bundle[0], Run) and shifts[dst] > 0:
            base_b = bundle[0].bind.removesuffix("_next")
            hits = {base_b, bundle[0].output.removesuffix("_next")}
            if base_b != bundle[0].bind and base_b not in prod:
                for src, uses in enumerate(uses_list):
                    if src != dst and shifts[src] < shifts[dst] and (hits & uses):
                        add_edge(src, dst)
    last_effect: int | None = None
    for i, bundle in enumerate(bundles):
        if any(isinstance(st, Each) and st.bind is None for st in bundle):
            if last_effect is not None:
                add_edge(last_effect, i)
            last_effect = i

    single = [b[0] if len(b) == 1 and isinstance(b[0], Run) else None for b in bundles]
    is_tdma = tuple(r is not None and isinstance(r.method, sm.TdmaMethod) for r in single)
    is_dma = tuple(is_tdma[i] and r is not None and not r.operands for i, r in enumerate(single))
    is_pcie = tuple(r is not None and isinstance(r.method, sm.PdmaMethod) for r in single)
    is_comp = tuple(
        r is not None
        and not isinstance(r.method, sm.TdmaMethod | sm.PdmaMethod | sm.HbmMulticastMethod)
        for r in single
    )
    is_sub = tuple(r is not None and sm.method_tu(r.method) is ComputeUnit.SUB for r in single)
    crit_tdma = tuple(
        r is not None
        and isinstance(r.method, sm.TdmaMethod | sm.HbmMulticastMethod | sm.ClusterSwapMethod)
        and bool(r.operands)
        and bool(adj[i])
        for i, r in enumerate(single)
    )
    cons_start = tuple(
        min(starts[c] for c in adj[i]) if adj[i] else (10**18 if shifts[i] > 0 else starts[i])
        for i in range(n)
    )
    is_shifted_dma = tuple(is_dma[i] and shifts[i] > 0 and not adj[i] for i in range(n))
    is_each = tuple(any(isinstance(st, Each) for st in b) for b in bundles)
    return BundleGraph(
        defs_list=tuple(defs_list),
        uses_list=tuple(uses_list),
        shifts=tuple(shifts),
        durs=tuple(durs),
        starts=tuple(starts),
        ends=tuple(ends),
        dma_weights=tuple(dma_weights),
        priorities=tuple(priorities),
        indeg=tuple(indeg),
        adj=tuple(tuple(row) for row in adj),
        is_tdma=is_tdma,
        is_dma=is_dma,
        is_pcie=is_pcie,
        is_comp=is_comp,
        is_sub=is_sub,
        crit_tdma=crit_tdma,
        cons_start=cons_start,
        is_shifted_dma=is_shifted_dma,
        is_each=is_each,
    )
