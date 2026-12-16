"""SSA dependency graph and solved timing metadata for sibling step bundles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ....ir.schedule import Each, Run, Step
from ....ir.schedule import method as sm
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
    """Immutable SSA dependency DAG and CP-SAT `(start_tick, kind, idx)` priorities."""

    defs_list: tuple[frozenset[str], ...]
    uses_list: tuple[frozenset[str], ...]
    priorities: tuple[tuple[int, int, int], ...]
    indeg: tuple[int, ...]
    adj: tuple[tuple[int, ...], ...]


def lookup_plan(plans: PlanMap, run: Run) -> RunPlan | None:
    """Finds the `RunPlan` for `run`, stripping prologue/next suffixes from its output name."""
    base_out = run.output.removesuffix("_next").removesuffix("_init")
    return plans.get((run.named, base_out)) or plans.get((run.named, ""))


def build_dag(
    bundles: Sequence[tuple[Step, ...]], plans: PlanMap, *, pdma_forward_barrier: bool = False
) -> BundleGraph:
    """Builds the SSA dependency DAG and `(start_tick, kind, index)` priorities for `bundles`."""

    def unpack_names(text: str | None) -> tuple[str, ...]:
        skip = ("_", "Default::default", "Default::default()", "Carry::zero", "Carry::zero()")
        cleaned = (text or "").replace("(", " ").replace(")", " ").replace(",", " ")
        return tuple(tok for tok in cleaned.split() if tok not in skip)

    def bundle_defs_uses(
        steps: tuple[Step, ...],
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        defs, uses, writes = set[str](), set[str](), set[str]()

        def walk_uses(body: tuple[Step, ...], bound: set[str], top: bool = False) -> None:
            for s in body:
                if isinstance(s, Run):
                    uses.update(opnd.name for opnd in s.operands if opnd.name not in bound)
                    if s.call in ("write_at", "write2_at") and s.operands:
                        tgt = s.operands[0].name
                        if tgt not in bound:
                            writes.add(tgt)
                    names = s.lhs_names()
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
        return frozenset(defs), frozenset(uses), frozenset(writes)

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
    defs_list, uses_list, writes_list = (
        list[frozenset[str]](), list[frozenset[str]](), list[frozenset[str]](),
    )  # fmt: skip
    shifts: list[int] = []
    priorities: list[tuple[int, int, int]] = []
    pcie_runs: list[tuple[int, int, int]] = []
    comp_runs: list[tuple[int, int, int]] = []
    swap_runs: list[int] = []
    for i, bundle in enumerate(bundles):
        defs, uses, writes = bundle_defs_uses(bundle)
        for nm in defs:
            prod[nm] = i
        defs_list.append(defs)
        uses_list.append(uses)
        writes_list.append(writes)
        if len(bundle) == 1 and isinstance(bundle[0], Run):
            run, plan = bundle[0], lookup_plan(plans, bundle[0])
            st = plan.start if plan is not None else i
            en = plan.end if plan is not None else st
            shifts.append(plan.shift if plan is not None else 0)
            is_pcie_run = isinstance(run.method, sm.PdmaMethod)
            is_swap_run = isinstance(run.method, sm.ClusterSwapMethod)
            is_comp_run = not isinstance(
                run.method,
                sm.TdmaMethod | sm.PdmaMethod | sm.HbmMulticastMethod | sm.ClusterSwapMethod,
            )
            if is_pcie_run:
                pcie_runs.append((i, st, en))
            elif is_swap_run:
                swap_runs.append(i)
            elif is_comp_run:
                comp_runs.append((i, st, en))
            rank = (
                (0 if is_comp_run else (2 if is_pcie_run else 1))
                if pdma_forward_barrier
                else (0 if is_pcie_run else (2 if is_comp_run else 1))
            )
            priorities.append((st, rank, i))
        else:
            r_plans = [p for r in bundle_runs(bundle) if (p := lookup_plan(plans, r)) is not None]
            st = min((p.start for p in r_plans), default=i)
            shifts.append(0)
            priorities.append((st, 3, i))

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
    last_writer: dict[str, int] = {}
    readers_since: dict[str, list[int]] = {}
    for i in range(n):
        for nm in uses_list[i]:
            if (w := last_writer.get(nm)) is not None:
                add_edge(w, i)
            readers_since.setdefault(nm, []).append(i)
        for nm in writes_list[i]:
            if (w := last_writer.get(nm)) is not None:
                add_edge(w, i)
            for r in readers_since.get(nm, ()):
                add_edge(r, i)
            readers_since[nm] = []
            last_writer[nm] = i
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
    if pdma_forward_barrier and pcie_runs and comp_runs:

        def reaches(src: int, target: int) -> bool:
            stack, seen_r = [src], {src}
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt == target:
                        return True
                    if nxt not in seen_r:
                        seen_r.add(nxt)
                        stack.append(nxt)
            return False

        for p, ps, pe in sorted(pcie_runs, key=lambda x: (x[1], x[0])):
            for c, cs, ce in comp_runs:
                if (
                    shifts[c] == shifts[p]
                    and ((cs < pe and ps < ce) or cs == ps)
                    and not reaches(p, c)
                    and not any(reaches(sw, c) for sw in swap_runs)
                ):
                    add_edge(c, p)

    return BundleGraph(
        defs_list=tuple(defs_list),
        uses_list=tuple(uses_list),
        priorities=tuple(priorities),
        indeg=tuple(indeg),
        adj=tuple(tuple(row) for row in adj),
    )
