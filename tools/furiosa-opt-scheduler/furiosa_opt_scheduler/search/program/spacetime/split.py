"""Spatial-to-temporal `split_axis` AST transform on `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ....ir.schedule import (
    CountDecl,
    Each,
    Index,
    IteratorKind,
    Operand,
    Run,
    ScheduleIr,
    Step,
)
from ....ir.schedule.layout import HbmTensor
from ....ir.schedule.tree import UNIT_CARRY
from .swap import fresh_loop_var, used_loop_vars

__all__ = ["SplitSpec", "split_axis"]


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
