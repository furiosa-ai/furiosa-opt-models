"""Sound contextual dominance, fixed-point support intersection, and branching frontier."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

from ...ir import work
from ...ir.schedule import ir as sc
from ..program.records import DomainPage, FrontierStats, TransferPlan
from .operand import LayoutChoice, choice_identity

__all__ = [
    "MAX_ACTIVE",
    "MAX_INITIAL",
    "DomainPage",
    "FrontierStats",
    "branch_page_split",
    "dominates_choice",
    "dominates_plan",
    "intersect_supports",
    "page_domain",
    "reopen_residual",
    "resolve_chain_pages",
]

MAX_INITIAL = 4
MAX_ACTIVE = 6


def dom_items(a: tuple[work.Item, ...], b: tuple[work.Item, ...]) -> bool:
    """Strictly sound dominance preserving exact item order, engines, and work geometry."""

    def cmp_vec(va: tuple[int, ...], vb: tuple[int, ...]) -> tuple[bool, bool]:
        le = all(x <= y for x, y in zip(va, vb, strict=True))
        return le, le and any(x < y for x, y in zip(va, vb, strict=True))

    def item_dom(ia: work.Item, ib: work.Item) -> tuple[bool, bool]:
        if type(ia) is not type(ib) or ia.engine is not ib.engine or ia.origin != ib.origin:
            return False, False
        if isinstance(ia, work.Switch) and isinstance(ib, work.Switch):
            if (
                ia.config != ib.config
                or ia.unit is not ib.unit
                or ia.slice0 != ib.slice0
                or ia.slice1 != ib.slice1
                or ia.time0 != ib.time0
                or ia.ring_size != ib.ring_size
                or (ia.slice_bytes is None) != (ib.slice_bytes is None)
            ):
                return False, False
            return cmp_vec(
                (ia.bytes_count, ia.slice_bytes or 0), (ib.bytes_count, ib.slice_bytes or 0)
            )
        if isinstance(ia, work.Sram) and isinstance(ib, work.Sram):
            if (
                ia.unit is not ib.unit
                or ia.cross_cluster != ib.cross_cluster
                or ia.cross_pe != ib.cross_pe
                or ia.active_pes != ib.active_pes
                or ia.active_slices != ib.active_slices
                or ia.burst != ib.burst
                or ia.fanout != ib.fanout
                or (ia.slice_bytes is None) != (ib.slice_bytes is None)
            ):
                return False, False
            return cmp_vec(
                (ia.bytes_count, ia.slice_bytes or 0), (ib.bytes_count, ib.slice_bytes or 0)
            )
        if isinstance(ia, work.Hbm) and isinstance(ib, work.Hbm):
            if (
                ia.direction is not ib.direction
                or ia.channel is not ib.channel
                or ia.cliff is not ib.cliff
                or ia.burst != ib.burst
                or ia.active_clusters != ib.active_clusters
                or ia.active_pes != ib.active_pes
                or ia.active_slices != ib.active_slices
                or ia.stride != ib.stride
                or (ia.requests is None) != (ib.requests is None)
            ):
                return False, False
            return cmp_vec(
                (ia.bytes_count, ia.replicas, ia.requests or 0),
                (ib.bytes_count, ib.replicas, ib.requests or 0),
            )
        if isinstance(ia, work.Dpe) and isinstance(ib, work.Dpe):
            if (
                ia.dtype is not ib.dtype
                or ia.unit is not ib.unit
                or ia.inter_slice != ib.inter_slice
                or ia.occupies_ve != ib.occupies_ve
                or ia.active_slices != ib.active_slices
                or (ia.rows is None) != (ib.rows is None)
                or (ia.fetch is None) != (ib.fetch is None)
            ):
                return False, False
            f_lt = False
            if ia.fetch is not None and ib.fetch is not None:
                f_le, f_lt = item_dom(ia.fetch, ib.fetch)
                if not f_le:
                    return False, False
            le, lt = cmp_vec((ia.macs, ia.rows or 0), (ib.macs, ib.rows or 0))
            return le, le and (lt or f_lt)
        if isinstance(ia, work.Ve) and isinstance(ib, work.Ve):
            if (
                ia.dtype is not ib.dtype
                or ia.unit is not ib.unit
                or ia.inter_slice != ib.inter_slice
                or ia.vrf_slots != ib.vrf_slots
                or ia.reduce_stages != ib.reduce_stages
                or ia.linear_stages != ib.linear_stages
                or (ia.slice_ops is None) != (ib.slice_ops is None)
            ):
                return False, False
            return cmp_vec(
                (ia.ops, ia.slice_ops or 0, ia.sfu_ops),
                (ib.ops, ib.slice_ops or 0, ib.sfu_ops),
            )
        if isinstance(ia, work.Te) and isinstance(ib, work.Te):
            if (
                ia.dtype is not ib.dtype
                or ia.unit is not ib.unit
                or ia.in_rows != ib.in_rows
                or (ia.slice_bytes is None) != (ib.slice_bytes is None)
            ):
                return False, False
            return cmp_vec(
                (ia.bytes_count, ia.slice_bytes or 0), (ib.bytes_count, ib.slice_bytes or 0)
            )
        if isinstance(ia, work.Link) and isinstance(ib, work.Link):
            if ia.chips != ib.chips or ia.kind is not ib.kind or ia.channel is not ib.channel:
                return False, False
            return cmp_vec((ia.bytes_count,), (ib.bytes_count,))
        return False, False

    if not a or len(a) != len(b):
        return False
    any_lt = False
    for ia, ib in zip(a, b, strict=True):
        le, lt = item_dom(ia, ib)
        if not le:
            return False
        any_lt = any_lt or lt
    return any_lt


def dominates_plan(a: TransferPlan, b: TransferPlan) -> bool:
    return (
        a.kind is b.kind
        and a.unit is b.unit
        and a.switch == b.switch
        and dom_items(a.items, b.items)
    )


def dominates_choice(a: LayoutChoice, b: LayoutChoice) -> bool:
    return (
        a.work is not None
        and b.work is not None
        and choice_identity(replace(a, work=None)) == choice_identity(replace(b, work=None))
        and dom_items(a.work, b.work)
    )


def intersect_supports(
    choices: tuple[LayoutChoice, ...], supported: Callable[[LayoutChoice], bool]
) -> tuple[tuple[LayoutChoice, ...], int]:
    kept = tuple(c for c in choices if supported(c))
    return kept, len(choices) - len(kept)


def page_domain(
    choices: tuple[LayoutChoice, ...],
    *,
    budget: int = MAX_INITIAL,
    score_fn: Callable[[LayoutChoice], int] | None = None,
    bound: float = 0.0,
) -> DomainPage:
    ded = list({choice_identity(c): c for c in choices}.values())
    undom, subs = list[LayoutChoice](), list[tuple[int, int]]()
    for i, ci in enumerate(ded):
        dom = next((j for j, cj in enumerate(ded) if j != i and dominates_choice(cj, ci)), None)
        subs.append((dom, i)) if dom is not None else undom.append(ci)
    if not undom:
        return DomainPage(
            (),
            (),
            FrontierStats(len(choices), len(ded), 0, len(subs), substitutes=tuple(subs)),
            bound=bound,
        )

    def demand_score(items: tuple[work.Item, ...]) -> int:
        tot = 0
        for i in items:
            if isinstance(i, work.Hbm):
                tot += i.bytes_count * max(1, i.replicas)
            elif isinstance(i, work.Switch):
                tot += i.bytes_count + i.ring_size
            elif isinstance(i, work.Dpe):
                tot += i.macs
            elif isinstance(i, work.Ve):
                tot += i.ops
            else:
                tot += i.bytes_count
        return tot

    ordered = (
        undom[0],
        *sorted(
            undom[1:],
            key=lambda c: (
                score_fn(c) if score_fn is not None else demand_score(c.work or ()),
                repr(choice_identity(c)),
            ),
        ),
    )
    cap = max(1, min(budget, MAX_ACTIVE))
    act, res = ordered[:cap], ordered[cap:]
    return DomainPage(
        act,
        res,
        FrontierStats(len(choices), len(ded), 0, len(subs), len(act), len(res), 0, tuple(subs)),
        bound=bound,
    )


def reopen_residual(
    page: DomainPage,
    *,
    budget: int = MAX_ACTIVE,
    predicate: Callable[[LayoutChoice], bool] | None = None,
) -> DomainPage:
    if not page.residual:
        return page
    cap = max(1, min(budget, MAX_ACTIVE))
    pool = (
        tuple(c for c in page.residual if predicate(c))
        + tuple(c for c in page.residual if not predicate(c))
        if predicate is not None
        else page.residual
    )
    act, res = pool[:cap], pool[cap:]
    return DomainPage(
        act,
        res,
        replace(
            page.stats,
            active=len(act),
            deferred=len(res),
            reopened=page.stats.reopened + len(act),
        ),
        bound=page.bound,
    )


def branch_page_split(
    pages: Mapping[sc.OpId, DomainPage],
    pivot: sc.OpId,
    *,
    budget: int = MAX_ACTIVE,
) -> tuple[dict[sc.OpId, DomainPage], dict[sc.OpId, DomainPage]]:
    """Splits `pivot` into disjoint `(active, residual)` keeping all other ops intact."""
    pv = pages[pivot]
    keep_page = DomainPage(
        pv.active,
        (),
        replace(pv.stats, deferred=0),
        bound=pv.bound,
    )
    res_page = reopen_residual(pv, budget=budget)
    return ({**pages, pivot: keep_page}, {**pages, pivot: res_page})


def resolve_chain_pages(
    op_ids: tuple[sc.OpId, ...],
    pages: Mapping[sc.OpId, DomainPage],
    compatible: Callable[[LayoutChoice, LayoutChoice], bool],
) -> tuple[tuple[LayoutChoice, ...] | None, dict[sc.OpId, DomainPage]]:
    """Exact single-op active/residual branching recovery over a chain of paged domains."""

    def find(
        state: Mapping[sc.OpId, DomainPage], idx: int, prev: LayoutChoice | None
    ) -> tuple[LayoutChoice, ...] | None:
        if idx == len(op_ids):
            return ()
        for c in state[op_ids[idx]].active:
            if (prev is None or compatible(prev, c)) and (
                tail := find(state, idx + 1, c)
            ) is not None:
                return (c, *tail)
        return None

    stack: list[dict[sc.OpId, DomainPage]] = [dict(pages)]
    last_state = dict(pages)
    while stack:
        cur = stack.pop()
        last_state = cur
        if (hit := find(cur, 0, None)) is not None:
            return hit, cur
        pivot = next((oid for oid in op_ids if cur[oid].residual), None)
        if pivot is None:
            continue
        keep_child, res_child = branch_page_split(cur, pivot)
        stack.append(res_child)
        stack.append(keep_child)
    return None, last_state
