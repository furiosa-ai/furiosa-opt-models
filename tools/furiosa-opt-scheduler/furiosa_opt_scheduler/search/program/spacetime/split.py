"""Spatial-to-temporal `split_axis` AST transform on `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import dataclass

from ....ir.schedule import (
    CountDecl,
    Each,
    Index,
    IteratorKind,
    Operand,
    OpKind,
    Run,
    ScheduleIr,
    Step,
    resolve_tile_axis,
)
from ....ir.schedule import rewrite as rw
from ....ir.schedule.layout import DmTensor, HbmTensor, TrfTensor, VrfTensor
from ....ir.schedule.rewrite import SubTile
from ....ir.schedule.tile import tile_tensor_error
from ....ir.schedule.tree import UNIT_CARRY
from ....ir.visa import VisaIr
from ....machine import Machine
from ....result import Ok
from .. import loops
from ..model import Envelope, Target
from .swap import fresh_loop_var, used_loop_vars

__all__ = ["SplitSpec", "apply_subtiles", "split_axis", "subtile_plans"]


@dataclass(frozen=True, slots=True)
class SplitSpec:
    """Target temporal loop parameters for a spatial-to-temporal axis split."""

    axis: str
    tile: int
    count_name: str
    var: str


def split_axis(
    schedule: ScheduleIr,
    axis: str,
    tile: int,
    count_name: str,
    *,
    bound: int | None = None,
) -> ScheduleIr:
    """Wraps contiguous runs carrying `axis` in a tiled temporal `Each` loop."""
    if not axis or not count_name:
        raise ValueError("axis and count_name must be non-empty")
    if tile < 1:
        raise ValueError(f"tile must be >= 1, got {tile}")
    spec = SplitSpec(axis, tile, count_name, fresh_loop_var(axis, used_loop_vars(schedule.body)))
    layouts = {t.name: t for t in schedule.tensors}
    hbm = next((t.name for t in schedule.tensors if isinstance(t, HbmTensor)), UNIT_CARRY)

    def tile_group(group: Sequence[Run], carry_name: str) -> Each | None:
        red_idx = next(
            (
                idx
                for idx in range(len(group) - 1, -1, -1)
                if any(ax == spec.axis and k == IteratorKind.REDUCTION for ax, k in group[idx].axes)
            ),
            None,
        )
        if red_idx is not None:
            red = group[red_idx]
            carry, init, result, bind = f"{red.bind}_acc", "Default::default()", red.bind, red.bind
        else:
            last = group[-1]
            c_lay, r_lay = layouts.get(carry_name), layouts.get(last.output)
            if c_lay is not None and r_lay is not None and type(c_lay) is not type(r_lay):
                return None
            carry, init, result, bind = carry_name, carry_name, last.bind, last.bind
        body: list[Step] = []
        for idx, run in enumerate(group):
            has_var = any(isinstance(p, Index) and p.var == spec.var for p in run.position)
            pos = run.position if has_var else (*run.position, Index(var=spec.var))
            operands = run.operands
            if idx == red_idx and all(opnd.name != carry for opnd in operands):
                operands = (Operand(name=carry), *operands)
            body.append(run.model_copy(update={"position": pos, "operands": operands}))
        return Each(
            axis=spec.axis, tile=spec.tile, count=spec.count_name, var=spec.var,
            carry=carry, bind=bind, init=init, result=result, body=tuple(body),
        )  # fmt: skip

    def split_steps(steps: tuple[Step, ...], carry_name: str) -> tuple[tuple[Step, ...], bool]:
        out, buf, changed = list[Step](), list[Run](), False

        def flush() -> None:
            nonlocal changed
            if not buf:
                return
            hits = [i for i, r in enumerate(buf) if any(ax == spec.axis for ax, _ in r.axes)]
            if not hits:
                out.extend(buf)
            else:
                lo, hi = hits[0], hits[-1]
                tiled = tile_group(buf[lo : hi + 1], carry_name)
                if tiled is None:
                    out.extend(buf)
                else:
                    out.extend(buf[:lo])
                    out.append(tiled)
                    out.extend(buf[hi + 1 :])
                    changed = True
            buf.clear()

        for step in steps:
            if isinstance(step, Run):
                buf.append(step)
                continue
            flush()
            if isinstance(step, Each):
                if step.axis == spec.axis:
                    out.append(step)
                else:
                    sub, sub_ch = split_steps(step.body, step.carry)
                    changed = changed or sub_ch
                    out.append(step.model_copy(update={"body": sub}))
            else:
                tb, t_ch = split_steps(step.then_body, carry_name)
                eb, e_ch = split_steps(step.else_body, carry_name)
                changed = changed or t_ch or e_ch
                out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
        flush()
        return tuple(out), changed

    new_body, changed = split_steps(schedule.body, hbm)
    if not changed:
        return schedule
    has_count = any(c.axis == axis or c.name == count_name for c in schedule.counts)
    decl = CountDecl(axis, count_name, bound)
    counts = schedule.counts if has_count else (*schedule.counts, decl)
    return schedule.model_copy(update={"counts": counts, "body": new_body})


def apply_subtiles(
    schedule: ScheduleIr,
    subtiles: Sequence[SubTile],
    target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
) -> ScheduleIr | None:
    """Applies verified `SubTile` steps sequentially; returns `None` if any step is illegal."""
    cur = schedule
    for rule in subtiles:
        res = rw.apply(cur, rule, target, bounds=bounds)
        if not isinstance(res, Ok):
            return None
        cur = res.value
    return cur


def subtile_plans(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Target,
    *,
    limit: int = 4,
) -> tuple[tuple[ScheduleIr, tuple[SubTile, ...]], ...]:
    """Enumerates `SubTile` plans when wide tiles hit VRF, TRF half-bank, or `reduce_rows`."""
    layouts = {t.name: t for t in schedule.tensors}
    _, _, tiled = loops.collect_sites(schedule.body, schedule.counts, layouts)
    if not tiled:
        return ()
    machine, comp = target.machine, target.compiler
    pe = machine.chip.cluster.pe
    narrow, sram = pe.tu.te.narrow_rows, pe.sram
    t_lim = loops.TileLimits(sram.vrf_usable, comp.slice_dm_limit(machine), pe.tu.te.reduce_rows)
    c_bounds = {k: max(1, b) for ax, nm, b in schedule.counts if b is not None for k in (ax, nm)}
    env_b = {e.axis: max(1, e.span.stop - 1) for e in envelope.axes}
    bounds = {**c_bounds, **env_b}
    plans: list[tuple[ScheduleIr, tuple[SubTile, ...]]] = []

    def body_runs(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r for s in steps for r in (
                (s,) if isinstance(s, Run) else body_runs(s.body) if isinstance(s, Each)
                else (*body_runs(s.then_body), *body_runs(s.else_body))
            )
        ]  # fmt: skip

    def hits_hw_cap(each: Each, width: int, tax: str) -> bool:
        assert each.tile is not None
        runs = body_runs(each.body)
        trf_in = frozenset(o.name for r in runs if r.op_kind is OpKind.CONTRACT for o in r.operands)
        ext = {each.axis: width, tax: width}
        names = {
            k for r in runs for b in (*r.all_outputs(), r.bind, *(o.name for o in r.operands))
            for k in (b, f"{b}_scales", f"{b}_scale")
        }  # fmt: skip
        for nm in names:
            t = layouts.get(nm)
            if not isinstance(t, VrfTensor | TrfTensor | DmTensor) or tax not in t.axes():
                continue
            rt = t.rescale(tax, each.tile, width) if width != each.tile else t
            if tile_tensor_error(rt, tax, machine.chip, ext, trf_half=nm in trf_in) is not None:
                return True
        return False

    for each in tiled:
        if each.tile is None or each.tile < 2:
            continue
        if any(isinstance(c, Each) and c.tile is not None for c in each.body):
            continue
        base = each.tile
        tax = resolve_tile_axis(each, layouts)
        raw = loops.tile_candidates(each, envelope, len(tiled), narrow, layouts)
        kept = frozenset(loops.prune_vrf_tiles(each, raw, visa, t_lim, layouts))
        hi = loops.max_extent(each, envelope, len(tiled), c_bounds)
        if hits_hw_cap(each, base, tax):
            fac = base // 2
            while fac >= max(1, narrow) and base % fac == 0 and len(plans) < limit:
                rule = SubTile(each.axis, fac)
                res = rw.apply(schedule, rule, machine, bounds=bounds)
                if isinstance(res, Ok):
                    plans.append((res.value, (rule,)))
                    break
                fac //= 2
        outer = base * 2
        while outer <= min(hi, 4096) and len(plans) < limit:
            if outer not in kept and (outer in raw or hits_hw_cap(each, outer, tax)):
                rule = SubTile(each.axis, base, outer=outer)
                res = rw.apply(schedule, rule, machine, bounds=bounds)
                if isinstance(res, Ok):
                    plans.append((res.value, (rule,)))
            outer *= 2
    return tuple(plans)
