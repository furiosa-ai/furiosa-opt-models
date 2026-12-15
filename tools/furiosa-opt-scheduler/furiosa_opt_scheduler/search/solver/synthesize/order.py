"""SSA-preserving topological ordering of sibling `Run` and `Each` step bundles."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence

from ....ir.schedule import Run, Step
from .dag import PlanMap, RunPlan, build_dag, lookup_plan

__all__ = ["PlanMap", "RunPlan", "lookup_plan", "order_bundles", "order_runs"]


def order_runs(runs: Sequence[Run], plans: PlanMap) -> tuple[Run, ...]:
    """Topologically orders `runs` by solved `start` ticks (DMA before compute on ties)."""
    ordered = order_bundles(tuple((r,) for r in runs), plans)
    return tuple(step for step in ordered if isinstance(step, Run))


def order_bundles(bundles: Sequence[tuple[Step, ...]], plans: PlanMap) -> tuple[Step, ...]:
    """Topologically orders sibling step bundles by solved `start` ticks respecting all SSA deps."""
    if len(bundles) <= 1:
        return tuple(step for bundle in bundles for step in bundle)

    dag = build_dag(bundles, plans)
    n = len(bundles)
    indeg = list(dag.indeg)
    rem_dma = sum(dag.is_dma)
    rem_s_dma = sum(dag.is_shifted_dma)
    rem_each = sum(dag.is_each)
    pending_dmas, last_was_dma, last_dma = list[tuple[int, int]](), False, None
    active_pcie: set[int] = set()

    heap = [dag.priorities[i] for i in range(n) if indeg[i] == 0]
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
        # Overlap async DMAs with `Each`/`Dma.PCIE` windows and prevent TDMA FIFO HoL stalls.
        top = heap[0][2]
        next_e = min((item for item in heap if dag.is_each[item[2]]), default=None)
        e_uses = dag.uses_list[next_e[2]] if next_e is not None else frozenset[str]()
        indep = sum(1 for d, _ in pending_dmas if not (dag.defs_list[d] & e_uses))
        pcie_end = max((dag.ends[p] for p in active_pcie), default=-1)
        pcie_barriers: frozenset[int] = frozenset(c for p in active_pcie for c in dag.adj[p])
        win_dmas: list[int] = []
        if active_pcie and top not in pcie_barriers and (dag.is_dma[top] or dag.is_comp[top]):
            safe_end = min(
                (
                    dag.starts[k] if not dag.is_each[k] else dag.priorities[k][0]
                    for k in range(n)
                    if k not in visited
                    and not dag.is_dma[k]
                    and not (dag.is_comp[k] and k not in pcie_barriers)
                ),
                default=pcie_end,
            )
            win_dmas = [
                item[2]
                for item in heap
                if dag.is_dma[item[2]]
                and dag.starts[item[2]] < pcie_end
                and dag.starts[item[2]] <= safe_end
            ]
        in_pcie = bool(win_dmas)
        cur: int | None = None

        if top in pcie_barriers and rem_each == 0:
            lim_end = max(dag.ends[top], pcie_end + 1)
            tail_dmas = [
                item[2]
                for item in heap
                if dag.is_shifted_dma[item[2]] and dag.starts[item[2]] < lim_end
            ]
            if tail_dmas:
                best = max(
                    tail_dmas, key=lambda idx: (dag.dma_weights[idx], -dag.starts[idx], -idx)
                )
                cur = pop_where(lambda idx, target=best: idx == target)

        if (
            cur is None
            and not in_pcie
            and top not in pcie_barriers
            and (dag.is_comp[top] or dag.is_shifted_dma[top])
        ):
            cur = pop_where(
                lambda idx, t=top: (
                    dag.is_pcie[idx]
                    and (
                        dag.is_comp[t]
                        or dag.starts[idx] <= dag.starts[t]
                        or bool(dag.uses_list[idx])
                    )
                )
            )

        top_wait = not in_pcie and (
            (not dag.is_tdma[top] and not dag.is_each[top])
            or (dag.is_shifted_dma[top] and rem_s_dma <= rem_each)
        )
        if (
            cur is None and last_dma is not None and next_e is not None
            and not (dag.defs_list[last_dma] & e_uses)
            and (rem_each > 1 or rem_dma == 0) and top_wait
        ):  # fmt: skip
            cur = pop_where(lambda idx, target=next_e[2]: idx == target)
        if cur is None and dag.is_tdma[top] and last_was_dma and not in_pcie:
            cur = pop_where(lambda idx: not dag.is_tdma[idx] and not dag.is_each[idx])
            if cur is None and dag.is_dma[top] and last_dma is not None:
                cur = pop_where(lambda idx: dag.is_tdma[idx] and not dag.is_dma[idx])
                if cur is None and rem_dma < rem_each - 1:
                    pd = dag.defs_list[last_dma]
                    cur = pop_where(
                        lambda idx, p=pd: dag.is_each[idx] and not (p & dag.uses_list[idx])
                    )
        no_indep_e = next_e is None or bool(dag.defs_list[top] & e_uses)
        if cur is None and dag.is_dma[top] and (dag.is_shifted_dma[top] or no_indep_e):
            lim_t = dag.cons_start[top]
            cur = pop_where(
                lambda idx, t=lim_t, p=in_pcie, bs=pcie_barriers: (
                    dag.crit_tdma[idx] and dag.cons_start[idx] <= t and not (p and idx in bs)
                )
            )
        if (
            cur is None and dag.is_dma[top] and not in_pcie and indep >= 1
            and rem_each > 1 and indep >= (indep + rem_dma) // rem_each
        ):  # fmt: skip
            cur = pop_where(lambda idx: not dag.is_tdma[idx])
        if cur is None and dag.is_shifted_dma[top] and not in_pcie:
            if rem_each > 0 and next_e is None and rem_s_dma <= rem_each:
                cur = pop_where(lambda idx: not dag.is_dma[idx]) or pop_where(
                    lambda idx: dag.is_dma[idx] and not dag.shifts[idx]
                )
            elif rem_each > 1 and next_e is not None and rem_s_dma <= rem_each:
                lim = next_e[0]
                pred: Callable[[int], bool] = (
                    (lambda idx: not dag.is_tdma[idx])
                    if last_dma is not None
                    else (
                        lambda idx, t=lim: (
                            dag.is_dma[idx] and not dag.shifts[idx] and dag.priorities[idx][0] <= t
                        )
                    )
                )
                cur = pop_where(pred)
            elif not any(not dag.is_tdma[it[2]] for it in heap):
                cur = pop_where(lambda idx: dag.is_tdma[idx] and not dag.is_shifted_dma[idx])
        if cur is None and in_pcie:
            local_dmas = [
                idx for idx in win_dmas if dag.adj[idx] and dag.cons_start[idx] < pcie_end
            ]
            if local_dmas:
                best = min(local_dmas, key=lambda idx: (dag.cons_start[idx], dag.starts[idx], idx))
                cur = pop_where(lambda idx, target=best: idx == target)
            else:
                best = max(win_dmas, key=lambda idx: (dag.dma_weights[idx], -dag.starts[idx], -idx))
                cur = pop_where(lambda idx, target=best: idx == target)
        if (
            cur is None
            and dag.is_sub[top]
            and not in_pcie
            and not last_was_dma
            and top not in pcie_barriers
        ):
            sub_dmas = [
                item[2]
                for item in heap
                if dag.is_dma[item[2]]
                and dag.shifts[item[2]] == 0
                and dag.cons_start[item[2]] <= dag.cons_start[top]
                and (next_e is None or dag.starts[item[2]] <= next_e[0])
            ]
            if sub_dmas:
                best = min(sub_dmas, key=lambda idx: (dag.cons_start[idx], dag.starts[idx], idx))
                cur = pop_where(lambda idx, target=best: idx == target)
        if cur is None:
            cur = heapq.heappop(heap)[2]

        visited.add(cur)
        ordered.extend(bundles[cur])
        active_pcie = {p for p in active_pcie if cur not in dag.adj[p]}
        if dag.is_pcie[cur]:
            active_pcie.add(cur)
        last_was_dma, last_dma = dag.is_tdma[cur], cur if dag.is_dma[cur] else None
        if dag.is_dma[cur]:
            pending_dmas.append((cur, dag.durs[cur]))
            rem_dma -= 1
            rem_s_dma -= int(dag.is_shifted_dma[cur])
        elif dag.is_each[cur]:
            pending_dmas.clear()
            rem_each -= 1
        elif not dag.is_tdma[cur] and dag.durs[cur] > 0 and pending_dmas:
            pending_dmas = [
                (d, rem - dag.durs[cur]) for d, rem in pending_dmas if rem > dag.durs[cur]
            ]
        for nxt in dag.adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, dag.priorities[nxt])
    for i in range(n):
        if i not in visited:
            ordered.extend(bundles[i])
    return tuple(ordered)
