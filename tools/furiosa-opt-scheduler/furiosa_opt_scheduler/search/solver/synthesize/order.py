"""SSA-preserving topological ordering of sibling `Run` and `Each` step bundles."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping, Sequence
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

    skip_toks = frozenset({"_", "Default::default", "Default::default()", "Carry::zero"})

    def unpack_names(text: str | None) -> tuple[str, ...]:
        cleaned = (text or "").replace("(", " ").replace(")", " ").replace(",", " ")
        return tuple(tok for tok in cleaned.split() if tok not in skip_toks)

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
    shifts, durs = list[int](), list[int]()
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
            durs.append(max(0, plan.end - plan.start) if plan is not None else 0)
            is_comp = (plan is None or plan.shift == 0) and (run.dma is None or run.tu is not None)
            priorities.append((plan.start if plan is not None else i, int(is_comp), i))
        else:
            ends = [
                max(p.end, p.start)
                for r in bundle_runs(bundle)
                if (p := lookup_plan(plans, r)) is not None
            ]
            shifts.append(0)
            durs.append(0)
            priorities.append((max(ends) if ends else i, -1, i))

    indeg, adj, seen = [0] * n, [list[int]() for _ in range(n)], set[tuple[int, int]]()

    def add_edge(src: int, dst: int) -> None:
        if src != dst and (src, dst) not in seen:
            seen.add((src, dst))
            adj[src].append(dst)
            indeg[dst] += 1

    for dst, uses in enumerate(uses_list):
        for nm in uses:
            if (s := prod.get(nm)) is not None and shifts[s] <= shifts[dst]:
                add_edge(s, dst)
    for dst, bundle in enumerate(bundles):
        if len(bundle) == 1 and isinstance(bundle[0], Run) and shifts[dst] > 0:
            base_b = bundle[0].bind.removesuffix("_next")
            base_o = bundle[0].output.removesuffix("_next")
            if base_b != bundle[0].bind and base_b not in prod:
                for src, uses in enumerate(uses_list):
                    if src != dst and (base_b in uses or base_o in uses):
                        add_edge(src, dst)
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
    is_shifted_dma = [is_dma[i] and shifts[i] > 0 and not adj[i] for i in range(n)]
    is_each = [any(isinstance(st, Each) for st in b) for b in bundles]
    rem_dma, rem_s_dma, rem_each = sum(is_dma), sum(is_shifted_dma), sum(is_each)
    pending_dmas: list[tuple[int, int]] = []
    last_was_dma, last_dma = False, None

    heap = [priorities[i] for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    ordered, visited = list[Step](), set[int]()

    def pop_where(pred: Callable[[int], bool]) -> int | None:
        held, found = list[tuple[int, int, int]](), None
        while heap:
            item = heapq.heappop(heap)
            if pred(item[2]):
                found = item[2]
                break
            held.append(item)
        for item in held:
            heapq.heappush(heap, item)
        return found

    while heap:
        # Pair async weight DMAs with independent `Each` loops and keep `shift>0` off TDMA `Run`s.
        top = heap[0][2]
        next_e = min((item for item in heap if is_each[item[2]]), default=None)
        e_uses = uses_list[next_e[2]] if next_e is not None else frozenset[str]()
        indep = sum(1 for d, _ in pending_dmas if not (defs_list[d] & e_uses))
        cur: int | None = None
        top_wait = (not is_tdma[top] and not is_each[top]) or (
            is_shifted_dma[top] and rem_s_dma <= rem_each
        )
        if (
            last_dma is not None
            and next_e is not None
            and not (defs_list[last_dma] & e_uses)
            and (rem_each > 1 or rem_dma == 0)
            and top_wait
        ):
            cur = pop_where(lambda idx, target=next_e[2]: idx == target)
        if cur is None and is_tdma[top] and last_was_dma:
            cur = pop_where(lambda idx: not is_tdma[idx] and not is_each[idx])
            if cur is None and is_dma[top] and last_dma is not None:
                cur = pop_where(lambda idx: is_tdma[idx] and not is_dma[idx])
                if cur is None and rem_dma < rem_each - 1:
                    pd = defs_list[last_dma]
                    cur = pop_where(lambda idx, p=pd: is_each[idx] and not (p & uses_list[idx]))
        if (
            cur is None
            and is_dma[top]
            and indep >= 1
            and rem_each > 1
            and indep >= (indep + rem_dma) // rem_each
        ):
            cur = pop_where(lambda idx: not is_tdma[idx])
        if cur is None and is_shifted_dma[top]:
            if rem_each > 0 and next_e is None and rem_s_dma <= rem_each:
                cur = pop_where(lambda idx: not is_dma[idx]) or pop_where(
                    lambda idx: is_dma[idx] and not shifts[idx]
                )
            elif rem_each > 1 and next_e is not None and rem_s_dma <= rem_each:
                lim = next_e[0]
                pred: Callable[[int], bool] = (
                    (lambda idx: not is_tdma[idx])
                    if last_dma is not None
                    else (
                        lambda idx, t=lim: (
                            is_dma[idx] and not shifts[idx] and priorities[idx][0] <= t
                        )
                    )
                )
                cur = pop_where(pred)
            elif not any(not is_tdma[it[2]] for it in heap):
                cur = pop_where(lambda idx: is_tdma[idx] and not is_shifted_dma[idx])
        if cur is None:
            cur = heapq.heappop(heap)[2]
        visited.add(cur)
        ordered.extend(bundles[cur])
        last_was_dma, last_dma = is_tdma[cur], cur if is_dma[cur] else None
        if is_dma[cur]:
            pending_dmas.append((cur, durs[cur]))
            rem_dma -= 1
            rem_s_dma -= int(is_shifted_dma[cur])
        elif is_each[cur]:
            pending_dmas.clear()
            rem_each -= 1
        elif not is_tdma[cur] and durs[cur] > 0 and pending_dmas:
            pending_dmas = [(d, rem - durs[cur]) for d, rem in pending_dmas if rem > durs[cur]]
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, priorities[nxt])
    for i in range(n):
        if i not in visited:
            ordered.extend(bundles[i])
    return tuple(ordered)
