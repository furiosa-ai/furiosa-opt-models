"""Pure fail-closed Kahn topological lowering of sibling `Run` and `Each` bundles."""

from __future__ import annotations

import heapq
from collections.abc import Sequence

from ....ir.schedule import Run, Step
from .dag import PlanMap, RunPlan, build_dag, lookup_plan

__all__ = ["PlanMap", "RunPlan", "lookup_plan", "order_bundles", "order_runs"]


def order_runs(
    runs: Sequence[Run], plans: PlanMap, *, pdma_forward_barrier: bool = False
) -> tuple[Run, ...]:
    """Topologically orders `runs` strictly by CP-SAT solved `start` ticks."""
    ordered = order_bundles(
        tuple((r,) for r in runs), plans, pdma_forward_barrier=pdma_forward_barrier
    )
    return tuple(step for step in ordered if isinstance(step, Run))


def order_bundles(
    bundles: Sequence[tuple[Step, ...]], plans: PlanMap, *, pdma_forward_barrier: bool = False
) -> tuple[Step, ...]:
    """Lowers CP-SAT `start` ticks to an SSA-valid order via fail-closed Kahn topo sort."""
    if len(bundles) <= 1:
        return tuple(step for bundle in bundles for step in bundle)

    dag = build_dag(bundles, plans, pdma_forward_barrier=pdma_forward_barrier)
    n = len(bundles)
    indeg = list(dag.indeg)
    heap = [dag.priorities[i] for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    ordered, visited = list[Step](), set[int]()

    while heap:
        _, _, cur = heapq.heappop(heap)
        visited.add(cur)
        ordered.extend(bundles[cur])
        for nxt in dag.adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, dag.priorities[nxt])

    if len(visited) != n:
        cyclic = sorted(nm for i in range(n) if i not in visited for nm in dag.defs_list[i])
        raise ValueError(f"cyclic bundle dependencies: {', '.join(cyclic) or 'unknown'}")
    return tuple(ordered)
