"""TCB topological op-order validation, canonical series-block split, and Jackson LB."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from ...ir.program import Branch, BranchArm, Fold, Node, Op, Window
from ...machine.spec import Machine
from ..space.bridge import tensor_sram_pages
from ..space.cuts import CutCandidate
from .cert import LeafRecord


def check_nested_carry(
    nodes: Sequence[Node],
    chosen: Mapping[str, str],
    by_name: Mapping[str, Mapping[str, CutCandidate]],
    machine: Machine,
    limit: int | None,
    errs: list[str],
) -> None:
    """Verify nested Fold->Branch active arms honor carry page limit and cut agreement."""
    for n in nodes:
        if isinstance(n, Fold):
            lim = n.max_back_edge_pages if n.count >= 2 else None
            check_nested_carry(n.body, chosen, by_name, machine, lim, errs)
        elif isinstance(n, Branch) and limit is not None:
            arm_keys: list[tuple[tuple[object, ...], ...]] = []
            for arm in n.arms:
                if not arm.active:
                    continue
                keys: list[tuple[object, ...]] = []
                for op_n in arm.body:
                    if not isinstance(op_n, Op):
                        continue
                    cand = by_name.get(op_n.name, {}).get(chosen.get(op_n.name, ""))
                    if not cand:
                        continue
                    for oi, ov in enumerate(op_n.outputs):
                        if ov in arm.outputs and oi < len(cand.out_cuts):
                            oc = cand.out_cuts[oi]
                            if tensor_sram_pages(oc, machine) > limit:
                                errs.append(f"Fold->Branch {arm.name!r} carry > {limit} pages")
                            keys.append(oc.canonical_key())
                if keys:
                    arm_keys.append(tuple(keys))
            if len(arm_keys) >= 2 and any(k != arm_keys[0] for k in arm_keys[1:]):
                errs.append(f"Fold->Branch {n.name!r} active arms disagree on carry cut")


def reorder_nodes(nodes: Sequence[Node], op_order: Sequence[str]) -> tuple[Node, ...]:
    """Reorder sibling Op runs inside each region by op_order without crossing hierarchy."""
    rank = {name: i for i, name in enumerate(op_order)}
    out: list[Node] = []
    run: list[Op] = []

    def _flush() -> None:
        if run:
            out.extend(sorted(run, key=lambda o: rank.get(o.name, 10**9)))
            run.clear()

    for n in nodes:
        if isinstance(n, Op):
            run.append(n)
            continue
        _flush()
        if isinstance(n, Fold):
            out.append(replace(n, body=reorder_nodes(n.body, op_order)))
        elif isinstance(n, Branch):
            arms = tuple(
                BranchArm(a.name, reorder_nodes(a.body, op_order), a.outputs, a.active)
                for a in n.arms
            )
            out.append(replace(n, arms=arms))
        elif isinstance(n, Window):
            out.append(
                replace(
                    n,
                    prologue=reorder_nodes(n.prologue, op_order),
                    body=reorder_nodes(n.body, op_order),
                    epilogue=reorder_nodes(n.epilogue, op_order),
                )
            )
    _flush()
    return tuple(out)


def _check_ast_topo(nodes: Sequence[Node], errs: list[str]) -> None:
    run: list[Op] = []

    def _check_run() -> None:
        if not run:
            return
        prod = {v: i for i, op in enumerate(run) for v in op.outputs}
        for i, op in enumerate(run):
            for v in op.inputs:
                if v in prod and prod[v] >= i:
                    errs.append(f"invalid non-topological op_order: {op.name!r} reads {v} early")
        run.clear()

    for n in nodes:
        if isinstance(n, Op):
            run.append(n)
            continue
        _check_run()
        if isinstance(n, Fold):
            _check_ast_topo(n.body, errs)
        elif isinstance(n, Branch):
            arm = n.arms[n.active_arm if n.active_arm is not None else 0]
            _check_ast_topo(arm.body, errs)
        elif isinstance(n, Window):
            for part in (n.prologue, n.body, n.epilogue):
                _check_ast_topo(part, errs)
    _check_run()


def validate_op_order(
    nodes: Sequence[Node],
    unrolled: Sequence[tuple[Op, str]],
    op_order: Sequence[str],
    ir_effectful: Sequence[str] = (),
) -> list[str]:
    """Verify op_order is a complete duplicate-free topological sort of the program DAG."""
    errs: list[str] = []
    if len(op_order) != len(set(op_order)):
        errs.append("invalid op_order: duplicate op names")
    active = {oname for _, oname in unrolled}
    if set(op_order) != active:
        missing = sorted(active - set(op_order))
        extra = sorted(set(op_order) - active)
        errs.append(f"invalid op_order: missing={missing[:4]} extra={extra[:4]}")
    if errs:
        return errs
    if ir_effectful:
        rank = {nm: i for i, nm in enumerate(op_order)}
        if [nm for nm in ir_effectful if nm in rank] != sorted(
            (nm for nm in ir_effectful if nm in rank), key=lambda nm: rank[nm]
        ):
            return ["invalid op_order: reorders effectful ops"]
    _check_ast_topo(nodes, errs)
    return errs


def series_blocks(ops_slice: Sequence[tuple[Op, str]], offset: int) -> list[list[int]]:
    """Canonical poset series decomposition: connected components of incomparability graph."""
    m = len(ops_slice)
    if m == 0:
        return []
    if m == 1:
        return [[offset]]
    prod: dict[int, int] = {v: i for i, (op, _) in enumerate(ops_slice) for v in op.outputs}
    anc = [0] * m
    children: list[list[int]] = [[] for _ in range(m)]
    for i, (op, _) in enumerate(ops_slice):
        mask = 0
        for v in op.inputs:
            p = prod.get(v)
            if p is not None and p < i:
                mask |= (1 << p) | anc[p]
                children[p].append(i)
        anc[i] = mask
    desc = [0] * m
    for i in range(m - 1, -1, -1):
        dmask = 0
        for ch in children[i]:
            dmask |= (1 << ch) | desc[ch]
        desc[i] = dmask
    full = (1 << m) - 1
    incomp = [full ^ (1 << i) ^ anc[i] ^ desc[i] for i in range(m)]
    visited = 0
    comps: list[list[int]] = []
    for start in range(m):
        if (visited >> start) & 1:
            continue
        comp: list[int] = []
        stack = [start]
        visited |= 1 << start
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = incomp[u] & ~visited
            while nbrs:
                lsb = nbrs & -nbrs
                v = lsb.bit_length() - 1
                visited |= lsb
                stack.append(v)
                nbrs ^= lsb
        comp.sort()
        comps.append(comp)
    comps.sort(key=lambda c: c[0])
    return [[offset + i for i in c] for c in comps]


def verify_leaf_cover(
    leaves: Sequence[LeafRecord],
    op_order: Sequence[str],
    domains: Mapping[str, Sequence[CutCandidate]],
    claimed_lb: float,
    tol: float = 1e-4,
) -> tuple[bool, str]:
    """Verify B&B leaf trie exhaustively covers the finite product domain."""
    if not leaves:
        return True, ""
    dom_names = {op: {c.name for c in domains[op]} for op in op_order}
    trie: dict[tuple[tuple[str, str], ...], LeafRecord] = {}
    children: dict[tuple[tuple[str, str], ...], set[str]] = {}
    for lf in leaves:
        if lf.status != "infeasible" and lf.lb_us + tol < claimed_lb:
            return False, f"leaf {lf.prefix} lb {lf.lb_us:.4f} < {claimed_lb:.4f}"
        if lf.prefix in trie:
            return False, f"duplicate B&B leaf {lf.prefix}"
        trie[lf.prefix] = lf
        for k, (op_k, cand_k) in enumerate(lf.prefix):
            if k >= len(op_order) or op_k != op_order[k] or cand_k not in dom_names[op_k]:
                return False, f"invalid B&B branch {(op_k, cand_k)}"
            children.setdefault(lf.prefix[:k], set()).add(cand_k)

    def _cov(pref: tuple[tuple[str, str], ...]) -> bool:
        if pref in trie:
            return True
        if len(pref) >= len(op_order):
            return False
        op_k = op_order[len(pref)]
        kids = dom_names[op_k]
        return children.get(pref, set()) == kids and all(_cov((*pref, (op_k, c))) for c in kids)

    return (True, "") if _cov(()) else (False, "incomplete B&B leaf cover")


def blk_ancestors(blk: list[int], unrolled: Sequence[tuple[Op, str]]) -> list[list[int]]:
    """Return strict data-ancestor positions within concurrent block blk."""
    prod: dict[int, int] = {v: pos for pos, idx in enumerate(blk) for v in unrolled[idx][0].outputs}
    masks = [0] * len(blk)
    for pos, idx in enumerate(blk):
        m = 0
        for v in unrolled[idx][0].inputs:
            p = prod.get(v)
            if p is not None and p < pos:
                m |= (1 << p) | masks[p]
        masks[pos] = m
    return [[a for a in range(pos) if (masks[pos] >> a) & 1] for pos in range(len(blk))]


def jackson_engine_lb(t_in_e: float, jobs: Sequence[tuple[float, float]]) -> float:
    """Order-invariant Jackson single-engine release-time lower bound over positive jobs."""
    active = [(r, w) for r, w in jobs if w > 0.0]
    if not active:
        return t_in_e
    active.sort(key=lambda rw: rw[0])
    c = t_in_e
    for r, w in active:
        c = (r if r > c else c) + w
    return c
