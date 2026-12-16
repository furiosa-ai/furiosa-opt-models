"""Verified 2-phase and 3-phase untiled-barrier loop fission partition legality."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ....ir.schedule import Access, Each, Run, Step
from ....ir.schedule import layout as ly
from .. import loops

__all__ = ["BarrierSplit", "FissionSplit", "is_barrier", "split_barrier", "split_steps"]


@dataclass(frozen=True, slots=True)
class FissionSplit:
    """Verified two-phase partition of a tiled loop body across 1..2 DM tensor cuts."""

    phase1: frozenset[int]
    phase2: frozenset[int]
    load_op: Run
    store_op: Run
    spills: tuple[str, ...] = ()
    reload_carry: bool = False
    reloads: tuple[int, ...] = ()
    needs_spill_buf: bool = False


@dataclass(frozen=True, slots=True)
class BarrierSplit:
    """Verified three-phase partition extracting cross-extent barrier `Run`(s) untiled."""

    phase1: frozenset[int]
    middle: frozenset[int]
    phase2: frozenset[int]
    pre_cut: str
    load_op: Run
    store_op: Run


def is_barrier(step: Step, each: Each, layouts: Mapping[str, ly.Tensor]) -> bool:
    """Returns `True` if `step` is a cross-extent barrier `Run` inside `each`."""
    if not isinstance(step, Run) or loops.is_load(step, layouts) or loops.is_store(step, layouts):
        return False
    return any(
        o.access == Access.INDIRECT
        or (o.name != each.carry and isinstance(layouts.get(o.name), ly.HbmTensor))
        for o in step.operands
    )


def analyze_body(
    each: Each, layouts: Mapping[str, ly.Tensor]
) -> tuple[dict[str, int], list[set[str]], tuple[int, Run] | None, tuple[int, Run] | None]:
    """Computes producer map, per-step uses, and carry `(load, store)` pair for `each.body`."""

    def walk_uses(items: tuple[Step, ...], bound: set[str]) -> set[str]:
        out: set[str] = set()
        for item in items:
            if isinstance(item, Run):
                out.update(o.name for o in item.operands if o.name not in bound)
                bound.update((item.bind, *item.all_outputs()))
            elif isinstance(item, Each):
                if item.init and item.init not in bound:
                    out.add(item.init)
                out.update(walk_uses(item.body, bound | {item.carry}))
                if item.bind:
                    bound.add(item.bind)
        return out

    prod, uses_by_idx = dict[str, int](), list[set[str]]()
    load_pair: tuple[int, Run] | None = None
    store_pair: tuple[int, Run] | None = None
    for i, step in enumerate(each.body):
        if isinstance(step, Run):
            for nm in (step.bind, *step.all_outputs()):
                prod[nm] = i
            ops = step.operands
            if (
                load_pair is None and len(ops) == 1 and ops[0].name == each.carry
                and loops.is_load(step, layouts)
            ):  # fmt: skip
                load_pair = (i, step)
            elif (
                store_pair is None and step.bind == each.result and len(ops) == 2
                and ops[1].name == each.carry and loops.is_store(step, layouts)
            ):  # fmt: skip
                store_pair = (i, step)
        elif isinstance(step, Each) and step.bind:
            prod[step.bind] = i
        uses_by_idx.append(walk_uses((step,), set()))
    return prod, uses_by_idx, load_pair, store_pair


def split_steps(each: Each, cut: str, layouts: Mapping[str, ly.Tensor]) -> FissionSplit | None:
    """Computes backward slice of `cut` and verifies 1..2-spill residual cut legality."""
    if not each.body or not all(isinstance(s, Run | Each) for s in each.body):
        return None
    prod, uses_by_idx, load_pair, store_pair = analyze_body(each, layouts)
    if cut not in prod or load_pair is None or store_pair is None:
        return None
    target = each.body[cut_idx := prod[cut]]
    if (
        not isinstance(target, Run) or not target.operands
        or loops.is_load(target, layouts) or loops.is_store(target, layouts)
    ):  # fmt: skip
        return None
    (load_idx, load_op), (store_idx, store_op) = load_pair, store_pair
    p1, stack = set[int](), [cut_idx]
    while stack:
        if (u := stack.pop()) not in p1:
            p1.add(u)
            stack.extend(prod[nm] for nm in uses_by_idx[u] if nm in prod)
    p2 = set(range(len(each.body))) - p1
    if load_idx not in p1 or store_idx not in p2 or not p2:
        return None
    cross = {nm for u in p2 for nm in uses_by_idx[u] if prod.get(nm, -1) in p1}
    reload_carry = False
    reloads_set: set[int] = set()
    spill_by_idx: dict[int, str] = {}
    for nm in sorted(cross):
        p_i = prod[nm]
        if p_i == load_idx:
            reload_carry = True
        elif (
            isinstance(st := each.body[p_i], Run)
            and len(st.operands) == 1
            and st.operands[0].name not in prod
            and loops.is_load(st, layouts)
        ):
            reloads_set.add(p_i)
        else:
            st_i = each.body[p_i]
            canon = cut if p_i == cut_idx else (st_i.output if isinstance(st_i, Run) else nm)
            spill_by_idx[p_i] = canon
    if cut_idx not in spill_by_idx or not (1 <= len(spill_by_idx) <= 2):
        return None
    spills = tuple(spill_by_idx[i] for i in sorted(spill_by_idx))
    for s_nm in spills:
        if (s_t := layouts.get(s_nm)) is not None and not isinstance(s_t, ly.DmTensor):
            return None
    cut_t, in_t = layouts.get(cut), layouts.get(load_op.output)
    shape_diff = (
        isinstance(cut_t, ly.DmTensor)
        and in_t is not None
        and (
            not isinstance(in_t, ly.DmTensor)
            or cut_t.scalar != in_t.scalar
            or cut_t.element != in_t.element
        )
    )
    needs_spill_buf = reload_carry or bool(reloads_set) or len(spills) != 1 or shape_diff
    return FissionSplit(
        frozenset(p1), frozenset(p2), load_op, store_op,
        spills, reload_carry, tuple(sorted(reloads_set)), needs_spill_buf,
    )  # fmt: skip


def split_barrier(each: Each, cut: str, layouts: Mapping[str, ly.Tensor]) -> BarrierSplit | None:
    """Verifies 3-phase `[Each(pre), untiled barrier(s), Each(post)]` extraction for `cut`."""
    if not each.body or not all(isinstance(s, Run | Each) for s in each.body):
        return None
    prod, uses_by_idx, load_pair, store_pair = analyze_body(each, layouts)
    if cut not in prod or load_pair is None or store_pair is None:
        return None
    target = each.body[b_idx := prod[cut]]
    if not is_barrier(target, each, layouts):
        return None
    (load_idx, load_op), (store_idx, store_op) = load_pair, store_pair
    mid: set[int] = {b_idx}
    changed = True
    while changed:
        changed = False
        for u in list(mid):
            for nm in uses_by_idx[u]:
                if (
                    (p := prod.get(nm)) is not None
                    and p not in mid
                    and is_barrier(each.body[p], each, layouts)
                ):
                    mid.add(p)
                    changed = True
    pre, stack = (
        set[int](),
        [prod[nm] for u in mid for nm in uses_by_idx[u] if nm in prod and prod[nm] not in mid],
    )
    while stack:
        if (u := stack.pop()) not in pre and u not in mid:
            pre.add(u)
            stack.extend(prod[nm] for nm in uses_by_idx[u] if nm in prod and prod[nm] not in mid)
    post = set(range(len(each.body))) - pre - mid
    if load_idx not in pre or store_idx not in post or not pre or not post:
        return None
    if any(not isinstance(each.body[i], Run) for i in mid):
        return None
    cross_in = {nm for u in mid for nm in uses_by_idx[u] if prod.get(nm, -1) in pre}
    cross_out = {nm for u in post for nm in uses_by_idx[u] if prod.get(nm, -1) in (pre | mid)}
    if len(cross_in) != 1 or cross_out != {cut}:
        return None
    pre_cut = next(iter(cross_in))
    in_t, pre_t, cut_t = layouts.get(load_op.output), layouts.get(pre_cut), layouts.get(cut)
    if pre_t is not None and in_t is not None and (
        not isinstance(pre_t, ly.DmTensor) or not isinstance(in_t, ly.DmTensor)
        or pre_t.scalar != in_t.scalar or pre_t.element != in_t.element
    ):  # fmt: skip
        return None
    if isinstance(cut_t, ly.DmTensor) and isinstance(in_t, ly.DmTensor) and (
        cut_t.scalar != in_t.scalar or cut_t.element != in_t.element
    ):  # fmt: skip
        return None
    return BarrierSplit(frozenset(pre), frozenset(mid), frozenset(post), pre_cut, load_op, store_op)
