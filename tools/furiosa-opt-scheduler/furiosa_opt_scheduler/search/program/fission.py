"""Generic single-tensor loop fission over `ScheduleIr` (`find_cuts` and `apply_fission`)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ...ir.schedule import Each, Operand, Run, ScheduleIr, Step
from ...ir.schedule import layout as ly
from ...ir.visa import VisaIr
from ...ir.visa.liveness import DmScale
from ...ir.work import MemorySpace
from ...machine import Compiler, Machine
from . import loops
from .model import Envelope

__all__ = ["FissionSplit", "apply_fission", "find_cuts"]


@dataclass(frozen=True, slots=True)
class FissionSplit:
    """Verified two-phase partition of a tiled loop body across a single DM tensor cut."""

    phase1: frozenset[int]
    phase2: frozenset[int]
    load_op: Run
    store_op: Run


def find_cuts(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    machine: Machine,
    compiler: Compiler | None = None,
) -> tuple[str, ...]:
    """Finds the best single-tensor cut when multi-trip loop-invariant DM exceeds budget."""
    layouts = {t.name: t for t in schedule.tensors}
    sites, _, tiled = loops.collect_sites(schedule.body, schedule.counts, layouts)
    if len(tiled) != 1 or not (each := tiled[0]).tile or each.tile <= 0:
        return ()
    if loops.max_extent(each, envelope, 1) <= each.tile:
        return ()
    joined = visa.join([site.run for site in sites])
    max_tile = max(loops.tile_candidates(each, envelope, 1))
    ext = {entry.axis: max(1, entry.span.stop - 1) for entry in envelope.axes}
    allocs = joined.group_allocs(MemorySpace.DM)
    origins = joined.origin_peak_dm.keys() | joined.origin_output_dm.keys()
    base, ax_keys = each.tile, frozenset({each.axis.lower(), each.count.lower()})

    def measure_run(run: Run) -> tuple[bool, int, int]:
        al = allocs.get(run.named) or allocs.get(run.bind) or ()
        is_inv = not run.operands and each.axis not in {ax for ax, _ in run.axes}
        scale = loops.tile_scale(base, max_tile, is_inv)
        fb = max((a.live for a in al), default=0)
        tb = loops.scaled_dm(layouts.get(run.output), ext, scale, fb)
        key = run.named if run.named in origins else run.bind
        dm_b, sc = DmScale(ax_keys, scale, is_inv, tb).footprint(joined, key, al, MemorySpace.DM)
        return is_inv, dm_b, sc

    def sub_runs(step: Step) -> list[Run]:
        if isinstance(step, Run):
            return [step]
        return [r for c in step.body for r in sub_runs(c)] if isinstance(step, Each) else []

    inv_dm, body_dm = dict[int, int](), dict[int, int]()
    for i, step in enumerate(each.body):
        if isinstance(step, Run):
            is_inv, dm_b, sc = measure_run(step)
            (inv_dm if is_inv else body_dm)[i] = dm_b if is_inv else dm_b + sc
        elif isinstance(step, Each):
            runs = sub_runs(step)
            body_dm[i] = max((d + s for r in runs for _, d, s in (measure_run(r),)), default=0)

    fused_peak = sum(inv_dm.values()) + max(body_dm.values(), default=0)
    if fused_peak <= (compiler or Compiler()).dm_limit(machine) or not each.body:
        return ()
    best_cut, best_peak = None, fused_peak
    for step in each.body:
        if not isinstance(step, Run) or (split := split_steps(each, step.output, layouts)) is None:
            continue
        p1_inv = sum(inv_dm.get(i, 0) for i in split.phase1)
        p2_inv = sum(inv_dm.get(i, 0) for i in split.phase2)
        if not (p1_inv and p2_inv):
            continue
        p1_pk = p1_inv + max((body_dm.get(i, 0) for i in split.phase1), default=0)
        p2_pk = p2_inv + max((body_dm.get(i, 0) for i in split.phase2), default=0)
        if (peak := max(p1_pk, p2_pk)) < best_peak:
            best_peak, best_cut = peak, step.output
    return (best_cut,) if best_cut is not None else ()


def apply_fission(schedule: ScheduleIr, cuts: tuple[str, ...]) -> ScheduleIr | None:
    """Applies verified single-tensor loop fission cuts; returns `None` if any cut is illegal."""

    def rename_step(step: Step, subs: Mapping[str, str]) -> Step:
        if isinstance(step, Run):
            ops = tuple(
                o.model_copy(update={"name": subs.get(o.name, o.name)}) for o in step.operands
            )
            mvs = tuple(subs.get(m, m) for m in step.move_operands)
            return step.model_copy(update={"operands": ops, "move_operands": mvs})
        if isinstance(step, Each):
            inner = {k: v for k, v in subs.items() if k != step.carry}
            ni = subs.get(step.init, step.init) if step.init is not None else None
            nb = tuple(rename_step(c, inner) for c in step.body)
            return step.model_copy(update={"init": ni, "body": nb})
        return step

    def apply_one(cur: ScheduleIr, cut: str) -> ScheduleIr | None:
        layouts = {t.name: t for t in cur.tensors}
        added, changed = list[ly.Tensor](), False

        def fission_each(each: Each) -> tuple[Each, Each] | None:
            if (split := split_steps(each, cut, layouts)) is None:
                return None
            p1_bind, p1_hbm, p2_load = f"{each.bind or 'phase'}_p1", f"{cut}_hbm", f"{cut}_p2"
            st_ops = (Operand(name=cut), Operand(name=each.carry))
            st_upd = {"bind": p1_hbm, "output": p1_hbm, "operands": st_ops}
            ld_upd = {"bind": p2_load, "output": p2_load, "operands": (Operand(name=p1_bind),)}
            p1_body = (
                *(s for i, s in enumerate(each.body) if i in split.phase1),
                split.store_op.model_copy(update=st_upd),
            )
            p2_subs = {cut: p2_load, each.carry: p1_bind}
            p2_body = (
                split.load_op.model_copy(update=ld_upd),
                *(rename_step(s, p2_subs) for i, s in enumerate(each.body) if i in split.phase2),
            )
            added.extend(
                t.model_copy(update={"name": nm})
                for src, nm in ((cut, p2_load), (split.store_op.output, p1_hbm))
                if (t := layouts.get(src)) is not None
            )
            return (
                each.model_copy(update={"bind": p1_bind, "result": p1_hbm, "body": p1_body}),
                each.model_copy(update={"carry": p1_bind, "init": p1_bind, "body": p2_body}),
            )

        def rewrite(steps: tuple[Step, ...]) -> tuple[Step, ...] | None:
            nonlocal changed
            out: list[Step] = []
            for step in steps:
                if isinstance(step, Run):
                    out.append(step)
                elif isinstance(step, Each):
                    hit = step.tile is not None and step.tile > 0 and any(
                        isinstance(s, Run) and s.output == cut for s in step.body
                    )  # fmt: skip
                    if hit:
                        if (pair := fission_each(step)) is None:
                            return None
                        out.extend(pair)
                        changed = True
                    else:
                        if (sub := rewrite(step.body)) is None:
                            return None
                        out.append(step.model_copy(update={"body": sub}))
                else:
                    tb, eb = rewrite(step.then_body), rewrite(step.else_body)
                    if tb is None or eb is None:
                        return None
                    out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
            return tuple(out)

        if (new_body := rewrite(cur.body)) is None or not changed:
            return None
        unique = tuple(t for t in added if t.name not in layouts)
        return cur.model_copy(update={"tensors": (*cur.tensors, *unique), "body": new_body})

    cur = schedule
    for cut in cuts:
        nxt = apply_one(cur, cut)
        if nxt is None:
            return None
        cur = nxt
    return cur


def split_steps(each: Each, cut: str, layouts: Mapping[str, ly.Tensor]) -> FissionSplit | None:
    """Computes backward slice of `cut` and verifies single-tensor cross-phase cut legality."""
    if not each.body or not all(isinstance(s, Run | Each) for s in each.body):
        return None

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
                load_pair is None
                and len(ops) == 1 and ops[0].name == each.carry
                and loops.is_load(step, layouts)
            ):  # fmt: skip
                load_pair = (i, step)
            elif (
                store_pair is None
                and step.bind == each.result and len(ops) == 2
                and ops[1].name == each.carry and loops.is_store(step, layouts)
            ):  # fmt: skip
                store_pair = (i, step)
        elif isinstance(step, Each) and step.bind:
            prod[step.bind] = i
        uses_by_idx.append(walk_uses((step,), set()))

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
    if (
        load_idx not in p1 or store_idx not in p2 or not p2
        or {nm for u in p2 for nm in uses_by_idx[u] if prod.get(nm, -1) in p1} != {cut}
    ):  # fmt: skip
        return None
    cut_t, in_t = layouts.get(cut), layouts.get(load_op.output)
    if cut_t is not None and in_t is not None and (
        not isinstance(cut_t, ly.DmTensor) or not isinstance(in_t, ly.DmTensor)
        or cut_t.scalar != in_t.scalar or cut_t.element != in_t.element
    ):  # fmt: skip
        return None
    return FissionSplit(frozenset(p1), frozenset(p2), load_op, store_op)
