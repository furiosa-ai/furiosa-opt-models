"""SSA-preserving topological ordering of sibling `Run` and `Each` step bundles."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ....ir.schedule import Each, Run, Step
from ...program import Choice

__all__ = ["PlanMap", "RunPlan", "lookup_plan", "order_bundles", "order_runs"]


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


def lookup_plan(plans: PlanMap, run: Run) -> RunPlan | None:
    """Finds the `RunPlan` for `run`, stripping prologue/next suffixes from its output name."""
    base_out = run.output.removesuffix("_next").removesuffix("_init")
    return plans.get((run.named, base_out)) or plans.get((run.named, ""))


def order_runs(runs: Sequence[Run], plans: PlanMap) -> tuple[Run, ...]:
    """Topologically orders `runs` by solved `start` ticks (DMA before compute on ties)."""
    ordered = order_bundles(tuple((r,) for r in runs), plans)
    return tuple(step for step in ordered if isinstance(step, Run))


def order_bundles(bundles: Sequence[tuple[Step, ...]], plans: PlanMap) -> tuple[Step, ...]:
    """Topologically orders sibling step bundles by solved `start` ticks respecting all SSA deps."""
    if len(bundles) <= 1:
        return tuple(step for bundle in bundles for step in bundle)

    def unpack_names(text: str | None) -> tuple[str, ...]:
        if not text:
            return ()
        cleaned = text.replace("(", " ").replace(")", " ").replace(",", " ")
        return tuple(
            tok
            for tok in cleaned.split()
            if tok and tok not in ("_", "Default::default", "Default::default()", "Carry::zero")
        )

    def bundle_defs_uses(steps: tuple[Step, ...]) -> tuple[frozenset[str], frozenset[str]]:
        defs: set[str] = set()
        uses: set[str] = set()

        def walk_uses(body: tuple[Step, ...], bound: set[str]) -> None:
            for s in body:
                if isinstance(s, Run):
                    for opnd in s.operands:
                        if opnd.name not in bound:
                            uses.add(opnd.name)
                    bound.add(s.bind)
                    bound.update(s.all_outputs())
                elif isinstance(s, Each):
                    for nm in unpack_names(s.init):
                        if nm not in bound:
                            uses.add(nm)
                    inner = set(bound)
                    inner.update(unpack_names(s.carry))
                    walk_uses(s.body, inner)
                    bound.update(unpack_names(s.bind))
                else:
                    walk_uses(s.then_body, set(bound))
                    walk_uses(s.else_body, set(bound))

        local_bound: set[str] = set()
        for step in steps:
            if isinstance(step, Run):
                for opnd in step.operands:
                    if opnd.name not in local_bound:
                        uses.add(opnd.name)
                defs.add(step.bind)
                defs.update(step.all_outputs())
                local_bound.add(step.bind)
                local_bound.update(step.all_outputs())
            elif isinstance(step, Each):
                for nm in unpack_names(step.init):
                    if nm not in local_bound:
                        uses.add(nm)
                inner = set(local_bound)
                inner.update(unpack_names(step.carry))
                walk_uses(step.body, inner)
                b_names = unpack_names(step.bind)
                defs.update(b_names)
                local_bound.update(b_names)
            else:
                walk_uses(step.then_body, set(local_bound))
                walk_uses(step.else_body, set(local_bound))
        return frozenset(defs), frozenset(uses)

    def bundle_runs(steps: tuple[Step, ...]) -> list[Run]:
        out: list[Run] = []
        for s in steps:
            if isinstance(s, Run):
                out.append(s)
            elif isinstance(s, Each):
                out.extend(bundle_runs(s.body))
            else:
                out.extend(bundle_runs(s.then_body))
                out.extend(bundle_runs(s.else_body))
        return out

    n = len(bundles)
    prod: dict[str, int] = {}
    uses_list: list[frozenset[str]] = []
    shifts: list[int] = []
    priorities: list[tuple[int, int, int]] = []
    for i, bundle in enumerate(bundles):
        defs, uses = bundle_defs_uses(bundle)
        for nm in defs:
            prod[nm] = i
        uses_list.append(uses)
        if len(bundle) == 1 and isinstance(bundle[0], Run):
            run = bundle[0]
            plan = lookup_plan(plans, run)
            shifts.append(plan.shift if plan is not None else 0)
            priorities.append(
                (
                    plan.start if plan is not None else i,
                    int(
                        (plan is None or plan.shift == 0)
                        and (run.dma is None or run.tu is not None)
                    ),
                    i,
                )
            )
        else:
            runs = bundle_runs(bundle)
            ends = [
                p.end if p.end > p.start else p.start
                for r in runs
                if (p := lookup_plan(plans, r)) is not None
            ]
            shifts.append(0)
            priorities.append((max(ends) if ends else i, 1, i))

    indeg, adj, seen = [0] * n, [list[int]() for _ in range(n)], set[tuple[int, int]]()

    def add_edge(src: int, dst: int) -> None:
        if src != dst and (src, dst) not in seen:
            seen.add((src, dst))
            adj[src].append(dst)
            indeg[dst] += 1

    for dst, uses in enumerate(uses_list):
        for nm in uses:
            s = prod.get(nm)
            if s is not None and shifts[s] <= shifts[dst]:
                add_edge(s, dst)
    # Keep shifted next-iteration loads after every consumer of their carried base handle.
    for dst, bundle in enumerate(bundles):
        if len(bundle) == 1 and isinstance(bundle[0], Run) and shifts[dst] > 0:
            base_b = bundle[0].bind.removesuffix("_next")
            base_o = bundle[0].output.removesuffix("_next")
            if base_b != bundle[0].bind and base_b not in prod:
                for src, uses in enumerate(uses_list):
                    if src != dst and (base_b in uses or base_o in uses):
                        add_edge(src, dst)
    # Keep unit-carry (`bind is None`) loops in their original relative order.
    last_effect: int | None = None
    for i, bundle in enumerate(bundles):
        if any(isinstance(st, Each) and st.bind is None for st in bundle):
            if last_effect is not None:
                add_edge(last_effect, i)
            last_effect = i

    heap = [priorities[i] for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    ordered, visited = list[Step](), set[int]()
    while heap:
        _, _, cur = heapq.heappop(heap)
        visited.add(cur)
        ordered.extend(bundles[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, priorities[nxt])
    for i in range(n):
        if i not in visited:
            ordered.extend(bundles[i])
    return tuple(ordered)
