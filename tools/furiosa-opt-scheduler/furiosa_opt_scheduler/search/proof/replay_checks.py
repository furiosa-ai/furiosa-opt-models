"""Primal replay legality checks: duplicate names, nested carries, and bridge step insertion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from ...cost.timeline import TimelineStep
from ...ir.program import Branch, Fold, Node, Op, Program, ShapeKey, Window, collect_ops
from ...machine.spec import Machine
from ..space import translayout
from ..space.cuts import CutCandidate


def check_duplicate_names(domains: Mapping[str, Sequence[CutCandidate]]) -> list[str]:
    errs: list[str] = []
    for nm, cs in domains.items():
        seen: set[str] = set()
        for c in cs:
            if c.name in seen:
                errs.append(f"duplicate candidate name {c.name!r} in op {nm!r}")
            seen.add(c.name)
    return errs


def check_nested_carry(
    nodes: Sequence[Node],
    chosen: Mapping[str, str],
    by_name: Mapping[str, Mapping[str, CutCandidate]],
    m: Machine,
    limit: int | None,
    errs: list[str],
) -> None:
    for n in nodes:
        if isinstance(n, Fold):
            lim = n.max_back_edge_pages if n.count >= 2 else None
            check_nested_carry(n.body, chosen, by_name, m, lim, errs)
        elif isinstance(n, Branch) and limit is not None:
            ak: list[Sequence[ShapeKey]] = []
            for arm in n.arms:
                if not arm.active:
                    continue
                ks: list[ShapeKey] = []
                for o in arm.body:
                    if not isinstance(o, Op):
                        continue
                    c = by_name.get(o.name, {}).get(chosen.get(o.name, ""))
                    if c is None:
                        continue
                    for oi, ov in enumerate(o.outputs):
                        if ov in arm.outputs and oi < len(c.out_cuts):
                            oc = c.out_cuts[oi]
                            if translayout.tensor_sram_pages(oc, m) > limit:
                                errs.append(f"Fold->Branch {arm.name!r} carry > {limit} pages")
                            ks.append(oc.canonical_key())
                if ks:
                    ak.append(tuple(ks))
            if len(ak) >= 2 and any(k != ak[0] for k in ak[1:]):
                errs.append(f"Fold->Branch {n.name!r} active arms disagree on carry cut")


def push_bridge(
    steps: list[TimelineStep], bs_all: Sequence[TimelineStep], dep: int, oi: int
) -> int:
    cur = dep
    for bs in bs_all:
        steps.append(replace(bs, deps=(cur,) if cur >= 0 else (), op_index=oi))
        cur = len(steps) - 1
    return cur


def arm_work_us(
    nodes: Sequence[Node],
    chosen: Mapping[str, str],
    by_name: Mapping[str, Mapping[str, CutCandidate]],
) -> float:
    tot = 0.0
    for nd in nodes:
        if isinstance(nd, Op):
            cand = by_name.get(nd.name, {}).get(chosen.get(nd.name, ""))
            tot += sum(s.us for s in cand.steps) if cand is not None else 1e9
        elif isinstance(nd, Fold):
            tot += nd.count * arm_work_us(nd.body, chosen, by_name)
        elif isinstance(nd, Branch):
            if nd.active_arm is not None:
                tot += arm_work_us(nd.arms[nd.active_arm].body, chosen, by_name)
            else:
                act = [a for a in nd.arms if a.active] or list(nd.arms)
                tot += max((arm_work_us(a.body, chosen, by_name) for a in act), default=0.0)
        elif isinstance(nd, Window):
            tot += sum(arm_work_us(b, chosen, by_name) for b in (nd.prologue, nd.body, nd.epilogue))
    return tot


def lb_branch_assignments(
    program: Program,
    *,
    max_combos: int = 8,
    for_lb: bool = True,
    active_guards: bool = False,
    chosen: Mapping[str, str] | None = None,
    by_name: Mapping[str, Mapping[str, CutCandidate]] | None = None,
) -> list[dict[str, int]] | None:
    """Enumerate feasible arm choices; collapse empty-arm guards and bounded sequential UB arms."""
    combos: list[dict[str, int]] = [{}]

    def pick_arm(br: Branch, cands: Sequence[int]) -> int:
        if chosen is not None and by_name is not None:
            ch_m, bn_m = chosen, by_name
            return max(
                cands,
                key=lambda i: (
                    arm_work_us(br.arms[i].body, ch_m, bn_m),
                    len(collect_ops(br.arms[i].body)),
                ),
            )
        return max(cands, key=lambda i: len(collect_ops(br.arms[i].body)))

    def walk(nodes: Sequence[Node], static_multi: bool, in_dyn: bool, greedy: bool) -> bool:
        nonlocal combos
        for nd in nodes:
            if isinstance(nd, Fold):
                trips = 0 if (for_lb and nd.dynamic_bound) else nd.count
                dyn_n = in_dyn or nd.dynamic_bound
                if trips > 0 and not walk(
                    nd.body, static_multi or (trips >= 2 and not dyn_n), dyn_n, greedy
                ):
                    return False
            elif isinstance(nd, Branch):
                if nd.active_arm is not None:
                    if not walk(nd.arms[nd.active_arm].body, static_multi, in_dyn, greedy):
                        return False
                    continue
                act = [i for i, a in enumerate(nd.arms) if a.active] or list(range(len(nd.arms)))
                if len(act) >= 2:
                    non_empty = [i for i in act if collect_ops(nd.arms[i].body)]
                    empty = [i for i in act if i not in non_empty]
                    if not non_empty:
                        act = [act[0]]
                    elif for_lb and empty:
                        force = active_guards or bool(nd.attrs.get("non_empty"))
                        act = non_empty if force else [empty[0]]
                    elif not for_lb and empty:
                        act = non_empty
                if len(act) == 1:
                    for c in combos:
                        c[nd.name] = act[0]
                    if not walk(nd.arms[act[0]].body, static_multi, in_dyn, greedy):
                        return False
                    continue
                if static_multi:
                    return False
                if greedy or len(combos) * len(act) > max_combos or (not for_lb and in_dyn):
                    if for_lb:
                        return False
                    pick = pick_arm(nd, act)
                    for c in combos:
                        c[nd.name] = pick
                    if not walk(nd.arms[pick].body, static_multi, in_dyn, greedy):
                        return False
                    continue
                nxt: list[dict[str, int]] = []
                for base in combos:
                    for ai in act:
                        combos = [{**base, nd.name: ai}]
                        if not walk(nd.arms[ai].body, static_multi, in_dyn, False):
                            return False
                        nxt.extend(combos)
                        if len(nxt) > max_combos:
                            return False
                combos = nxt
            elif isinstance(nd, Window):
                for blk in (nd.prologue, nd.body, nd.epilogue):
                    if not walk(blk, static_multi, in_dyn, greedy):
                        return False
        return True

    if walk(program.nodes, False, False, False):
        return combos
    if for_lb:
        return None
    combos = [{}]
    return combos if walk(program.nodes, False, False, True) else None
