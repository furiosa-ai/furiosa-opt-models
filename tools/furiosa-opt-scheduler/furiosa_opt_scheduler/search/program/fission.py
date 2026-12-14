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
    resolved_compiler = compiler or Compiler()
    layouts = {t.name: t for t in schedule.tensors}
    sites, _, tiled = loops.collect_sites(schedule.body, schedule.counts, layouts)
    if len(tiled) != 1:
        return ()
    each = tiled[0]
    if each.tile is None or each.tile <= 0 or loops.max_extent(each, envelope, 1) <= each.tile:
        return ()
    joined = visa.join([site.run for site in sites])
    max_tile = max(loops.tile_candidates(each, envelope, 1))
    ext = {entry.axis: max(1, entry.span.stop - 1) for entry in envelope.axes}

    allocs = joined.group_allocs(MemorySpace.DM)
    base = each.tile if each.tile and each.tile > 0 else 1
    ax_keys = frozenset({each.axis.lower(), each.count.lower()})
    inv_dm, body_dm = dict[int, int](), dict[int, int]()
    for i, step in enumerate(each.body):
        if not isinstance(step, Run):
            continue
        al = allocs.get(step.named) or allocs.get(step.bind) or ()
        is_inv = not step.operands and each.axis not in {ax for ax, _ in step.axes}
        scale = loops.tile_scale(base, max_tile, is_inv)
        tb = loops.scaled_dm(
            layouts.get(step.output), ext, scale, max((a.live for a in al), default=0)
        )
        has_dm = step.named in joined.origin_peak_dm or step.named in joined.origin_output_dm
        key = step.named if has_dm else step.bind
        dm_b, scratch = DmScale(ax_keys, scale, is_inv, tb).footprint(
            joined, key, al, MemorySpace.DM
        )
        if is_inv:
            inv_dm[i] = dm_b
        else:
            body_dm[i] = dm_b + scratch

    fused_peak = sum(inv_dm.values()) + max(body_dm.values(), default=0)
    if fused_peak <= resolved_compiler.dm_limit(machine) or (runs := body_runs(each)) is None:
        return ()
    best_cut, best_peak = None, fused_peak
    for run in runs:
        if (split := split_runs(each, runs, run.output, layouts)) is None:
            continue
        p1_inv = sum(inv_dm.get(i, 0) for i in split.phase1)
        p2_inv = sum(inv_dm.get(i, 0) for i in split.phase2)
        if p1_inv == 0 or p2_inv == 0:
            continue
        peak = max(
            p1_inv + max((body_dm.get(i, 0) for i in split.phase1), default=0),
            p2_inv + max((body_dm.get(i, 0) for i in split.phase2), default=0),
        )
        if peak < best_peak:
            best_peak, best_cut = peak, run.output
    return (best_cut,) if best_cut is not None else ()


def apply_fission(schedule: ScheduleIr, cuts: tuple[str, ...]) -> ScheduleIr | None:
    """Applies verified single-tensor loop fission cuts; returns `None` if any cut is illegal."""

    def fission_each(
        each: Each, cut: str, layouts: Mapping[str, ly.Tensor]
    ) -> tuple[Each, Each, tuple[ly.Tensor, ...]] | None:
        runs = body_runs(each)
        if runs is None or (split := split_runs(each, runs, cut, layouts)) is None:
            return None
        p1_bind, p1_hbm, p2_load = f"{each.bind or 'phase'}_p1", f"{cut}_hbm", f"{cut}_p2"
        p1_runs = [runs[i] for i in range(len(runs)) if i in split.phase1]
        store_upd = {
            "bind": p1_hbm,
            "output": p1_hbm,
            "operands": (Operand(name=cut), Operand(name=each.carry)),
        }
        p1_runs.append(split.store_op.model_copy(update=store_upd))
        load_upd = {"bind": p2_load, "output": p2_load, "operands": (Operand(name=p1_bind),)}
        p2_runs = [split.load_op.model_copy(update=load_upd)]

        def rename(name: str) -> str:
            return p2_load if name == cut else (p1_bind if name == each.carry else name)

        for i, run in enumerate(runs):
            if i in split.phase2:
                ops = tuple(o.model_copy(update={"name": rename(o.name)}) for o in run.operands)
                moves = tuple(rename(m) for m in run.move_operands)
                p2_runs.append(run.model_copy(update={"operands": ops, "move_operands": moves}))
        extra: list[ly.Tensor] = []
        if (cut_t := layouts.get(cut)) is not None:
            extra.append(cut_t.model_copy(update={"name": p2_load}))
        if (hbm_t := layouts.get(split.store_op.output)) is not None:
            extra.append(hbm_t.model_copy(update={"name": p1_hbm}))
        e1 = each.model_copy(update={"bind": p1_bind, "result": p1_hbm, "body": tuple(p1_runs)})
        e2 = each.model_copy(update={"carry": p1_bind, "init": p1_bind, "body": tuple(p2_runs)})
        return e1, e2, tuple(extra)

    def rewrite(
        steps: tuple[Step, ...], cut: str, layouts: Mapping[str, ly.Tensor]
    ) -> tuple[tuple[Step, ...] | None, tuple[ly.Tensor, ...], bool]:
        out, extra, changed = list[Step](), list[ly.Tensor](), False
        for step in steps:
            if isinstance(step, Run):
                out.append(step)
            elif isinstance(step, Each):
                if (
                    step.tile is not None
                    and step.tile > 0
                    and any(isinstance(s, Run) and s.output == cut for s in step.body)
                ):
                    if (res := fission_each(step, cut, layouts)) is None:
                        return None, (), False
                    out.extend((res[0], res[1]))
                    extra.extend(res[2])
                    changed = True
                else:
                    sub, sub_extra, sub_changed = rewrite(step.body, cut, layouts)
                    if sub is None:
                        return None, (), False
                    out.append(step.model_copy(update={"body": sub}))
                    extra.extend(sub_extra)
                    changed = changed or sub_changed
            else:
                tb, tb_extra, tb_ch = rewrite(step.then_body, cut, layouts)
                eb, eb_extra, eb_ch = rewrite(step.else_body, cut, layouts)
                if tb is None or eb is None:
                    return None, (), False
                out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
                extra.extend((*tb_extra, *eb_extra))
                changed = changed or tb_ch or eb_ch
        return tuple(out), tuple(extra), changed

    cur = schedule
    for cut in cuts:
        layouts = {t.name: t for t in cur.tensors}
        new_body, added, changed = rewrite(cur.body, cut, layouts)
        if new_body is None or not changed:
            return None
        existing = {t.name for t in cur.tensors}
        unique = tuple(t for t in added if t.name not in existing)
        cur = cur.model_copy(update={"tensors": (*cur.tensors, *unique), "body": new_body})
    return cur


def body_runs(each: Each) -> list[Run] | None:
    """Returns flat `Run` list if `each.body` contains only `Run` steps, else `None`."""
    if not each.body or not all(isinstance(s, Run) for s in each.body):
        return None
    return [s for s in each.body if isinstance(s, Run)]


def split_runs(
    each: Each, runs: list[Run], cut: str, layouts: Mapping[str, ly.Tensor]
) -> FissionSplit | None:
    """Computes backward slice of `cut` and verifies single-tensor cross-phase cut legality."""
    prod = {r.output: i for i, r in enumerate(runs)}
    if cut not in prod:
        return None
    cut_idx = prod[cut]
    target = runs[cut_idx]
    if loops.is_load(target, layouts) or loops.is_store(target, layouts) or not target.operands:
        return None

    def is_carry_load(r: Run) -> bool:
        return (
            loops.is_load(r, layouts) and len(r.operands) == 1 and r.operands[0].name == each.carry
        )

    def is_carry_store(r: Run) -> bool:
        return (
            loops.is_store(r, layouts)
            and r.bind == each.result
            and len(r.operands) == 2
            and r.operands[1].name == each.carry
        )

    load_idx = next((i for i, r in enumerate(runs) if is_carry_load(r)), None)
    store_idx = next((i for i, r in enumerate(runs) if is_carry_store(r)), None)
    if load_idx is None or store_idx is None:
        return None
    p1, stack = set[int](), [cut_idx]
    while stack:
        u = stack.pop()
        if u not in p1:
            p1.add(u)
            stack.extend(prod[o.name] for o in runs[u].operands if o.name in prod)
    p2 = set(range(len(runs))) - p1
    if load_idx not in p1 or store_idx not in p2 or not p2:
        return None
    if {o.name for u in p2 for o in runs[u].operands if prod.get(o.name, -1) in p1} != {cut}:
        return None
    cut_t, in_t = layouts.get(cut), layouts.get(runs[load_idx].output)
    if (
        cut_t is not None
        and in_t is not None
        and (
            not isinstance(cut_t, ly.DmTensor)
            or not isinstance(in_t, ly.DmTensor)
            or cut_t.scalar != in_t.scalar
            or cut_t.element != in_t.element
        )
    ):
        return None
    return FissionSplit(frozenset(p1), frozenset(p2), runs[load_idx], runs[store_idx])
