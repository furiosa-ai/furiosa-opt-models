"""Pure fail-closed SSA dependency DAG, ordering verification, and Kahn topological sort."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from . import method as sm
from .format import strip_pipeline_suffix
from .names import unpack_names
from .terms import At
from .tree import Each, Run, Step

__all__ = ["StepDag", "StepMeta", "build_step_dag", "check_order", "order_steps", "step_key"]


@dataclass(frozen=True, slots=True)
class StepMeta:
    """Solved timing metadata (`start`, `end`, `shift`, `period`) for ordering a single `Run`."""

    start: int
    end: int = 0
    shift: int = 0
    period: int = 0


@dataclass(frozen=True, slots=True)
class StepDag:
    """Immutable SSA, write-hazard, shift-anti-dep, and barrier DAG over sibling step bundles."""

    defs_list: tuple[frozenset[str], ...]
    uses_list: tuple[frozenset[str], ...]
    priorities: tuple[tuple[int, int, int], ...]
    indeg: tuple[int, ...]
    adj: tuple[tuple[int, ...], ...]


def step_key(step: Step) -> str:
    """Returns a stable key identifying a sibling `Run` or `Each` inside its enclosing block."""
    if isinstance(step, Run):
        return step.bind
    if isinstance(step, Each):
        return step.bind if step.bind else f"each:{step.axis}:{step.var}"
    return f"branch:{step.axis}:{step.threshold}"


def build_step_dag(
    bundles: Sequence[tuple[Step, ...]],
    meta: Mapping[tuple[str, str], StepMeta],
    *,
    pdma_forward_barrier: bool = False,
) -> StepDag:
    """Builds the SSA/hazard dependency DAG and `(start_tick, kind, idx)` priorities."""

    def lookup(run: Run) -> StepMeta | None:
        return meta.get((run.named, strip_pipeline_suffix(run.output))) or meta.get((run.named, ""))

    def bundle_defs_uses(
        steps: tuple[Step, ...],
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        defs, uses, writes = set[str](), set[str](), set[str]()

        def walk(body: tuple[Step, ...], bound: set[str], top: bool = False) -> None:
            for s in body:
                if isinstance(s, Run):
                    uses.update(o.name for o in s.operands if o.name not in bound)
                    if (
                        s.call in ("write_at", "write2_at")
                        and s.operands
                        and (tgt := s.operands[0].name) not in bound
                    ):
                        writes.add(tgt)
                    names = s.lhs_names()
                    if top:
                        defs.update(names)
                    bound.update(names)
                elif isinstance(s, Each):
                    uses.update(nm for nm in unpack_names(s.init) if nm not in bound)
                    walk(s.body, bound | set(unpack_names(s.carry)))
                    b_names = unpack_names(s.bind)
                    if top:
                        defs.update(b_names)
                    bound.update(b_names)
                else:
                    walk(s.then_body, set(bound))
                    walk(s.else_body, set(bound))

        walk(steps, set(), top=True)
        return frozenset(defs), frozenset(uses), frozenset(writes)

    def bundle_runs(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r for s in steps for r in (
                (s,) if isinstance(s, Run) else bundle_runs(s.body) if isinstance(s, Each)
                else (*bundle_runs(s.then_body), *bundle_runs(s.else_body))
            )
        ]  # fmt: skip

    n, prod = len(bundles), dict[str, int]()
    defs_l, uses_l, writes_l = (
        list[frozenset[str]](), list[frozenset[str]](), list[frozenset[str]](),
    )  # fmt: skip
    shifts, priorities = list[int](), list[tuple[int, int, int]]()
    pcie_runs, comp_runs, swap_runs = (
        list[tuple[int, int, int]](), list[tuple[int, int, int]](), list[int](),
    )  # fmt: skip
    dma_t = sm.TdmaMethod | sm.PdmaMethod | sm.HbmMulticastMethod | sm.ClusterSwapMethod
    for i, bundle in enumerate(bundles):
        defs, uses, writes = bundle_defs_uses(bundle)
        for nm in defs:
            prod[nm] = i
        defs_l.append(defs)
        uses_l.append(uses)
        writes_l.append(writes)
        if len(bundle) == 1 and isinstance(bundle[0], Run):
            run, pm = bundle[0], lookup(bundle[0])
            st, en = (pm.start, pm.end) if pm is not None else (i, i)
            shifts.append(pm.shift if pm is not None else 0)
            is_pcie = isinstance(run.method, sm.PdmaMethod)
            is_swap = isinstance(run.method, sm.ClusterSwapMethod)
            is_comp = not isinstance(run.method, dma_t)
            if is_pcie:
                pcie_runs.append((i, st, en))
            elif is_swap:
                swap_runs.append(i)
            elif is_comp:
                comp_runs.append((i, st, en))
            r_b = 0 if is_comp else (2 if is_pcie else 1)
            rank = r_b if pdma_forward_barrier else (0 if is_pcie else (2 if is_comp else 1))
            priorities.append((st, rank, i))
        else:
            r_meta = [pm for r in bundle_runs(bundle) if (pm := lookup(r)) is not None]
            shifts.append(0)
            priorities.append((min((pm.start for pm in r_meta), default=i), 3, i))

    indeg, adj, seen = [0] * n, [list[int]() for _ in range(n)], set[tuple[int, int]]()

    def add_edge(src: int, dst: int) -> None:
        if src != dst and (src, dst) not in seen:
            seen.add((src, dst))
            adj[src].append(dst)
            indeg[dst] += 1

    for dst, uses in enumerate(uses_l):
        for nm in uses:
            if (s := prod.get(nm)) is not None:
                add_edge(s, dst)
    last_writer, readers_since = dict[str, int](), dict[str, list[int]]()
    for i in range(n):
        for nm in uses_l[i]:
            if (w := last_writer.get(nm)) is not None:
                add_edge(w, i)
            readers_since.setdefault(nm, []).append(i)
        for nm in writes_l[i]:
            if (w := last_writer.get(nm)) is not None:
                add_edge(w, i)
            for r in readers_since.get(nm, ()):
                add_edge(r, i)
            readers_since[nm], last_writer[nm] = [], i
    for dst, bundle in enumerate(bundles):
        if len(bundle) == 1 and isinstance(bundle[0], Run) and shifts[dst] > 0:
            base_b = strip_pipeline_suffix(bundle[0].bind)
            hits = {base_b, strip_pipeline_suffix(bundle[0].output)}
            if base_b != bundle[0].bind and base_b not in prod:
                max_src = -1
                for src, uses in enumerate(uses_l):
                    if src != dst and shifts[src] < shifts[dst] and (hits & uses):
                        add_edge(src, dst)
                        max_src = max(max_src, priorities[src][0])
                if (pm := lookup(bundle[0])) and pm.period > 0 and max_src >= priorities[dst][0]:
                    st, rk, idx = priorities[dst]
                    priorities[dst] = (st + pm.shift * pm.period, rk, idx)
    last_effect, last_peeled = None, None
    for i, bundle in enumerate(bundles):
        if any(isinstance(st, Each) and st.bind is None for st in bundle):
            if last_effect is not None:
                add_edge(last_effect, i)
            last_effect = i
        if any(isinstance(st, Each) and st.trip_offset < 0 for st in bundle):
            last_peeled = i
        elif last_peeled is not None and any(
            isinstance(c, At) and c.step < 0 for r in bundle_runs(bundle) for c in r.position
        ):
            add_edge(last_peeled, i)
    if pdma_forward_barrier and pcie_runs and comp_runs:

        def reaches(src: int, target: int) -> bool:
            stack, seen_r = [src], {src}
            while stack:
                for nxt in adj[stack.pop()]:
                    if nxt == target:
                        return True
                    if nxt not in seen_r:
                        seen_r.add(nxt)
                        stack.append(nxt)
            return False

        for p, ps, pe in sorted(pcie_runs, key=lambda x: (x[1], x[0])):
            for c, cs, ce in comp_runs:
                if (
                    shifts[c] == shifts[p] and ((cs < pe and ps < ce) or cs == ps)
                    and not reaches(p, c) and not any(reaches(sw, c) for sw in swap_runs)
                ):  # fmt: skip
                    add_edge(c, p)

    return StepDag(
        tuple(defs_l), tuple(uses_l), tuple(priorities), tuple(indeg), tuple(tuple(r) for r in adj)
    )


def order_steps(
    bundles: Sequence[tuple[Step, ...]],
    meta: Mapping[tuple[str, str], StepMeta],
    *,
    pdma_forward_barrier: bool = False,
) -> tuple[Step, ...]:
    """Lowers solved `start` ticks to an SSA-valid order via fail-closed Kahn topo sort."""
    if len(bundles) <= 1:
        return tuple(step for bundle in bundles for step in bundle)
    dag = build_step_dag(bundles, meta, pdma_forward_barrier=pdma_forward_barrier)
    n, indeg = len(bundles), list(dag.indeg)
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


def check_order(original: tuple[Step, ...], candidate: tuple[Step, ...]) -> str | None:
    """Verifies `candidate` respects all SSA, write, and effect dependencies of `original`."""
    dag = build_step_dag(tuple((s,) for s in original), {})
    pos_map = {step_key(s): idx for idx, s in enumerate(candidate)}
    keys = tuple(step_key(s) for s in original)
    for src, dsts in enumerate(dag.adj):
        for dst in dsts:
            if pos_map[keys[src]] >= pos_map[keys[dst]]:
                return f"{keys[dst]!r} ordered before dependency {keys[src]!r}"
    return None
