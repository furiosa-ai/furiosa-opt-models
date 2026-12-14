"""SSA-preserving topological ordering of sibling `Run` and `Each` step bundles."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ....ir.schedule import Dma, Each, Run, Step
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
    defs_list: list[frozenset[str]] = []
    uses_list: list[frozenset[str]] = []
    shifts: list[int] = []
    priorities: list[tuple[int, int, int]] = []
    for i, bundle in enumerate(bundles):
        defs, uses = bundle_defs_uses(bundle)
        for nm in defs:
            prod[nm] = i
        defs_list.append(defs)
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
            priorities.append((max(ends) if ends else i, -1, i))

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

    is_tdma = [
        len(b) == 1 and isinstance(b[0], Run) and b[0].dma == Dma.TENSOR and b[0].tu is None
        for b in bundles
    ]
    is_dma = [
        is_tdma[i] and isinstance(b[0], Run) and not b[0].operands for i, b in enumerate(bundles)
    ]
    is_each = [any(isinstance(st, Each) for st in b) for b in bundles]
    rem_dma, rem_each = sum(is_dma), sum(is_each)
    pending_dmas: list[int] = []
    last_was_dma = False

    heap = [priorities[i] for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    ordered, visited = list[Step](), set[int]()

    def pop_non_dma(*, allow_each: bool) -> int | None:
        held: list[tuple[int, int, int]] = []
        found: int | None = None
        while heap:
            item = heapq.heappop(heap)
            idx = item[2]
            if not is_tdma[idx] and (allow_each or not is_each[idx]):
                found = idx
                break
            held.append(item)
        for item in held:
            heapq.heappush(heap, item)
        return found

    while heap:
        # Defer extra DMAs past ready non-DMA work; never pull a DMA earlier than its solved start.
        next_e = min((item for item in heap if is_each[item[2]]), default=None)
        e_uses = uses_list[next_e[2]] if next_e is not None else frozenset[str]()
        indep = (
            sum(1 for d in pending_dmas if not (defs_list[d] & e_uses))
            if next_e is not None
            else len(pending_dmas)
        )
        cur: int | None = None
        if is_tdma[heap[0][2]] and last_was_dma:
            cur = pop_non_dma(allow_each=False)
        if (
            cur is None
            and is_dma[heap[0][2]]
            and indep >= 1
            and rem_each > 1
            and indep >= (indep + rem_dma) // rem_each
        ):
            cur = pop_non_dma(allow_each=True)
        if cur is None:
            cur = heapq.heappop(heap)[2]
        visited.add(cur)
        ordered.extend(bundles[cur])
        last_was_dma = is_tdma[cur]
        if is_dma[cur]:
            pending_dmas.append(cur)
            rem_dma -= 1
        elif is_each[cur]:
            pending_dmas.clear()
            rem_each -= 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, priorities[nxt])
    for i in range(n):
        if i not in visited:
            ordered.extend(bundles[i])
    return tuple(ordered)
