"""Legal DAG topological op-order generator and adjacent-swap/hoist incumbent polisher."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping, Sequence

from ...ir.program import Engine, Fold, Op, Program
from ...machine.spec import Machine
from ..proof.replay import replay_program_primal
from ..space.bridge import tensor_sram_pages
from ..space.cuts import CutCandidate


def apply_carry_preference(
    fold: Fold,
    ops: Sequence[Op],
    chosen: dict[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
) -> None:
    """When fold.count >= 2, ensure carry_out producing ops respect max_back_edge_pages."""
    if fold.count < 2:
        return
    carry_set = set(fold.carry_out)
    for op in ops:
        c_ports = [oi for oi, ov in enumerate(op.outputs) if ov in carry_set]
        if not c_ports:
            continue
        cur = next((c for c in domains[op.name] if c.name == chosen.get(op.name)), None)

        def _ok(c: CutCandidate, ports: list[int] = c_ports) -> bool:
            return all(
                tensor_sram_pages(c.out_cuts[p], machine) <= fold.max_back_edge_pages
                for p in ports
                if p < len(c.out_cuts)
            )

        if cur is not None and _ok(cur):
            continue
        legal = [c for c in domains[op.name] if _ok(c)]
        if legal:
            chosen[op.name] = min(legal, key=lambda c: (c.cp_us(), c.sram_pages, c.name)).name


def dag_deps(ops: Sequence[Op]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return (preds, succs) dependency maps over op names, preserving effectful order."""
    names = [o.name for o in ops]
    preds: dict[str, set[str]] = {n: set() for n in names}
    succs: dict[str, set[str]] = {n: set() for n in names}
    prod: dict[int, str] = {v: o.name for o in ops for v in o.outputs}
    for o in ops:
        for v in o.inputs:
            u = prod.get(v)
            if u is not None and u != o.name:
                preds[o.name].add(u)
                succs[u].add(o.name)
    eff = [o.name for o in ops if o.effectful]
    for a, b in zip(eff, eff[1:], strict=False):
        preds[b].add(a)
        succs[a].add(b)
    return preds, succs


def has_concurrent_ops(ops: Sequence[Op]) -> bool:
    """Return True iff the region DAG admits more than one legal topological order."""
    if len(ops) <= 1:
        return False
    preds, succs = dag_deps(ops)
    indeg = {n: len(p) for n, p in preds.items()}
    ready = [n for n, d in indeg.items() if d == 0]
    while ready:
        if len(ready) >= 2:
            return True
        u = ready.pop()
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    return False


def _kahn_order(
    ops: Sequence[Op],
    preds: Mapping[str, set[str]],
    succs: Mapping[str, set[str]],
    key_fn: Callable[[str], tuple[float, ...]],
) -> tuple[str, ...]:
    indeg = {o.name: len(preds[o.name]) for o in ops}
    heap: list[tuple[tuple[float, ...], str]] = [
        (key_fn(o.name), o.name) for o in ops if indeg[o.name] == 0
    ]
    heapq.heapify(heap)
    out: list[str] = []
    while heap:
        _, u = heapq.heappop(heap)
        out.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (key_fn(v), v))
    return tuple(out)


def _enumerate_small(
    ops: Sequence[Op],
    preds: Mapping[str, set[str]],
    succs: Mapping[str, set[str]],
    cap: int = 24,
) -> list[tuple[str, ...]] | None:
    names = [o.name for o in ops]
    indeg = {n: len(preds[n]) for n in names}
    out: list[tuple[str, ...]] = []
    cur: list[str] = []

    def _dfs() -> bool:
        if len(cur) == len(names):
            out.append(tuple(cur))
            return len(out) <= cap
        ready = [n for n in names if indeg[n] == 0]
        for u in ready:
            indeg[u] = -1
            for v in succs[u]:
                indeg[v] -= 1
            cur.append(u)
            ok = _dfs()
            cur.pop()
            for v in succs[u]:
                indeg[v] += 1
            indeg[u] = 0
            if not ok:
                return False
        return True

    return out if _dfs() else None


def generate_candidate_orders(
    ops: Sequence[Op], domains: Mapping[str, Sequence[CutCandidate]]
) -> list[tuple[str, ...]]:
    """Generate diverse legal topological op orders for a region DAG."""
    ir_order = tuple(o.name for o in ops)
    if not has_concurrent_ops(ops):
        return [ir_order]
    preds, succs = dag_deps(ops)
    small = _enumerate_small(ops, preds, succs, cap=24)
    if small is not None:
        return [ir_order, *(o for o in small if o != ir_order)]

    ir_idx = {o.name: i for i, o in enumerate(ops)}
    stats: dict[str, tuple[float, float, float, float]] = {}
    for o in ops:
        best = min(domains[o.name], key=lambda c: (c.cp_us(), c.name))
        stats[o.name] = (
            best.engine_us(Engine.MAIN),
            best.engine_us(Engine.DMA),
            best.engine_us(Engine.COLLECTIVE),
            best.cp_us(),
        )
    dist_sink: dict[str, float] = {}
    for o in reversed(ops):
        dist_sink[o.name] = stats[o.name][3] + max(
            (dist_sink.get(v, 0.0) for v in succs[o.name]), default=0.0
        )

    rules: tuple[Callable[[str], tuple[float, ...]], ...] = (
        lambda u: (-dist_sink[u], -stats[u][2], stats[u][1] - stats[u][0], float(ir_idx[u])),
        lambda u: (stats[u][1] - stats[u][0], stats[u][1], -stats[u][0], float(ir_idx[u])),
        lambda u: (-stats[u][1], -stats[u][2], stats[u][0], float(ir_idx[u])),
        lambda u: (-stats[u][2], stats[u][0], -stats[u][1], float(ir_idx[u])),
        lambda u: (-float(ir_idx[u]),),
        lambda u: (-dist_sink[u], -float(ir_idx[u])),
    )
    orders: list[tuple[str, ...]] = [ir_order]
    seen: set[tuple[str, ...]] = {ir_order}
    for rule in rules:
        cand = _kahn_order(ops, preds, succs, rule)
        if cand not in seen:
            seen.add(cand)
            orders.append(cand)
    return orders


def polish_seed(
    program: Program,
    op_names: Sequence[str],
    seed: dict[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    topo: str | None = None,
    op_order: Sequence[str] | None = None,
) -> tuple[dict[str, str], float] | None:
    """Coordinate-descent candidate polish under a fixed legal op_order."""
    tl, _, errs = replay_program_primal(program, seed, domains, machine, op_order=op_order)
    if tl is None or errs:
        return None
    cur, best_us = dict(seed), tl.makespan_us
    for op in op_names:
        pool = [c for c in domains[op] if topo is None or c.topology in ("", topo)] or list(
            domains[op]
        )
        for cand in sorted(pool, key=lambda c: (c.cp_us(), c.name))[:8]:
            if cand.name == cur[op]:
                continue
            trial = {**cur, op: cand.name}
            t_tl, _, t_errs = replay_program_primal(
                program, trial, domains, machine, op_order=op_order
            )
            if t_tl is not None and not t_errs and t_tl.makespan_us < best_us - 1e-6:
                cur, best_us = trial, t_tl.makespan_us
    return cur, best_us


def topo_seeds(
    op_names: Sequence[str], domains: Mapping[str, Sequence[CutCandidate]]
) -> list[tuple[str, dict[str, str]]]:
    """Generate per-topology CP/total/low-SRAM initial seeds."""
    topos = sorted(
        {c.topology for cs in domains.values() for c in cs if c.topology in ("TP4", "2xTP2", "EP4")}
    )
    out: list[tuple[str, dict[str, str]]] = []
    for topo in topos:
        scoped = {
            op: [c for c in domains[op] if c.topology == topo] or list(domains[op])
            for op in op_names
        }
        for key_fn in (
            lambda c: (c.cp_us(), c.name),
            lambda c: (c.total_us(), c.name),
            lambda c: (c.sram_pages, c.cp_us(), c.name),
        ):
            out.append((topo, {op: min(scoped[op], key=key_fn).name for op in op_names}))
    return out


def polish_order(
    program: Program,
    chosen: Mapping[str, str],
    cur_order: tuple[str, ...],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    ops: Sequence[Op],
) -> tuple[tuple[str, ...], float]:
    """Hill-climb legal topological op_order via adjacent independent swaps and early hoists."""
    tl0, _, errs0 = replay_program_primal(program, chosen, domains, machine, op_order=cur_order)
    if tl0 is None or errs0:
        return cur_order, float("inf")
    best_ord, best_us = list(cur_order), tl0.makespan_us
    if not has_concurrent_ops(ops):
        return cur_order, best_us
    preds, _ = dag_deps(ops)

    for _ in range(3):
        improved = False
        for i in range(len(best_ord) - 1):
            a, b = best_ord[i], best_ord[i + 1]
            if a in preds[b]:
                continue
            trial = list(best_ord)
            trial[i], trial[i + 1] = b, a
            tl, _, errs = replay_program_primal(program, chosen, domains, machine, op_order=trial)
            if tl is not None and not errs and tl.makespan_us < best_us - 1e-6:
                best_ord, best_us, improved = trial, tl.makespan_us, True
        for i in range(1, len(best_ord)):
            u = best_ord[i]
            pos_map = {nm: p for p, nm in enumerate(best_ord)}
            earliest = max((pos_map[p] + 1 for p in preds[u] if p in pos_map), default=0)
            if earliest >= i:
                continue
            trial = best_ord[:earliest] + [u] + best_ord[earliest:i] + best_ord[i + 1 :]
            tl, _, errs = replay_program_primal(program, chosen, domains, machine, op_order=trial)
            if tl is not None and not errs and tl.makespan_us < best_us - 1e-6:
                best_ord, best_us, improved = trial, tl.makespan_us, True
        if not improved:
            break
    return tuple(best_ord), best_us
