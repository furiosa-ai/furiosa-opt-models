"""Unified space-time mapping (`SpaceTime`, `TimeAxis`) and lossless `ScheduleIr` duality."""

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
from ....ir.schedule.layout import HbmTensor, Tensor
from ..model import AxisSwap
from .swap import (
    can_swap,
    fresh_loop_var,
    map_runs,
    project_steps,
    swap_once,
    swap_pair,
    swappable_pairs,
    used_loop_vars,
)

__all__ = [
    "SpaceTime", "SplitSpec", "TimeAxis", "apply_interchange", "can_swap", "from_schedule",
    "interchange", "interchange_plans", "map_runs", "project_steps", "split_axis", "split_plans",
    "swap_once", "swap_pair", "swappable_pairs", "to_schedule",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class TimeAxis:
    """One loop axis coordinate with optional tile width and modulo shift."""

    axis: str
    count: str
    tile: int | None = None
    shift: int = 0


@dataclass(frozen=True, slots=True)
class SpaceTime:
    """Unified space-time mapping pairing ordered `time` loop axes with spatial `Tensor` layout."""

    time: tuple[TimeAxis, ...]
    space: Tensor | None


@dataclass(frozen=True, slots=True)
class SplitSpec:
    """Target temporal loop parameters for a spatial-to-temporal axis split."""

    axis: str
    tile: int
    count_name: str
    var: str


def from_schedule(schedule: ScheduleIr) -> tuple[SpaceTime, ...]:
    """Lifts `Each` nesting, `tile`, `shift`, and spatial `Tensor` layout into `SpaceTime`."""
    layouts = {t.name: t for t in schedule.tensors}
    out: list[SpaceTime] = []

    def visit(run: Run, enc: tuple[Each, ...]) -> Run:
        shifts = {p.var: p.shift for p in run.position if isinstance(p, Index)}
        time = tuple(TimeAxis(e.axis, e.count, e.tile, shifts.get(e.var, 0)) for e in enc)
        out.append(SpaceTime(time, layouts.get(run.output)))
        return run

    map_runs(schedule.body, (), visit)
    return tuple(out)


def to_schedule(schedule: ScheduleIr, mappings: tuple[SpaceTime, ...]) -> ScheduleIr:
    """Projects `SpaceTime` coordinates (order, tile, shift, hoist, space) onto `ScheduleIr`."""
    orig = from_schedule(schedule)
    if len(mappings) != len(orig):
        raise ValueError(f"expected {len(orig)} SpaceTime entries, got {len(mappings)}")
    cur = schedule
    for swap in swappable_pairs(cur.body):
        rel = [
            ax
            for o, t in zip(orig, mappings, strict=True)
            if {swap.outer, swap.inner} <= {x.axis for x in o.time}
            and {swap.outer, swap.inner} <= set(ax := [x.axis for x in t.time])
        ]
        if rel and all(ax.index(swap.inner) < ax.index(swap.outer) for ax in rel):
            cur = apply_interchange(cur, (swap,)) or cur
    upd = {m.space.name: m.space for m in mappings if m.space is not None}
    tensors = tuple(upd.get(t.name, t) for t in cur.tensors)
    body, _ = project_steps(cur.body, (), mappings, 0)
    return cur.model_copy(update={"tensors": tensors, "body": body})


def split_axis(schedule: ScheduleIr, axis: str, tile: int, count_name: str) -> ScheduleIr:
    """Wraps contiguous runs carrying `axis` in a tiled temporal `Each` loop."""
    if not axis or not count_name:
        raise ValueError("axis and count_name must be non-empty")
    if tile < 1:
        raise ValueError(f"tile must be >= 1, got {tile}")
    spec = SplitSpec(axis, tile, count_name, fresh_loop_var(axis, used_loop_vars(schedule.body)))
    hbm = next((t.name for t in schedule.tensors if isinstance(t, HbmTensor)), "acc")

    def tile_group(group: Sequence[Run], carry_name: str) -> Each:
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
            carry, init, result, bind = f"{red.bind}_acc", f"{red.bind}_init", red.bind, red.bind
        else:
            last = group[-1]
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
                out.extend(buf[:lo])
                out.append(tile_group(buf[lo : hi + 1], carry_name))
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
    counts = schedule.counts if has_count else (*schedule.counts, CountDecl(axis, count_name, None))
    return schedule.model_copy(update={"counts": counts, "body": new_body})


def split_plans(
    schedule: ScheduleIr, axis: str, tiles: Sequence[int], count_name: str
) -> tuple[ScheduleIr, ...]:
    """Generates candidate `ScheduleIr` variants by splitting `axis` across positive `tiles`."""
    return tuple(split_axis(schedule, axis, t, count_name) for t in dict.fromkeys(tiles) if t >= 1)


def interchange(schedule: ScheduleIr) -> tuple[ScheduleIr, ...]:
    """Enumerates legal `TimeAxis` permutations of adjacent `Parallel` nested `Each` loops."""
    return tuple(sched for sched, _ in interchange_plans(schedule))


def interchange_plans(
    schedule: ScheduleIr, *, limit: int = 6
) -> tuple[tuple[ScheduleIr, tuple[AxisSwap, ...]], ...]:
    """Enumerates `(schedule, swaps)` over adjacent `Parallel` `Each` loop permutations."""
    plans: list[tuple[ScheduleIr, tuple[AxisSwap, ...]]] = [(schedule, ())]
    seen = {tuple(tuple(ta.axis for ta in st.time) for st in from_schedule(schedule))}
    for cur, swaps in plans:
        for pair in swappable_pairs(cur.body):
            if len(plans) < limit and (nxt := apply_interchange(cur, (pair,))) is not None:
                key = tuple(tuple(ta.axis for ta in st.time) for st in from_schedule(nxt))
                if key not in seen:
                    seen.add(key)
                    plans.append((nxt, (*swaps, pair)))
    return tuple(plans)


def apply_interchange(
    schedule: ScheduleIr, swaps: Sequence[AxisSwap | tuple[str, str]]
) -> ScheduleIr | None:
    """Applies verified adjacent `Parallel` `Each` swaps; returns `None` if any swap is illegal."""
    for raw in swaps:
        pair = raw if isinstance(raw, AxisSwap) else AxisSwap(raw[0], raw[1])
        body, swapped = swap_once(schedule.body, pair)
        if body is None or not swapped:
            return None
        schedule = schedule.model_copy(update={"body": body})
    return schedule
