"""Branch-guard multi-count validation and sound envelope-guided branch pruning."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping

from ...cost import Shape
from ...ir.schedule import Branch, CountLe, Each, Run, ScheduleIr, Step
from .model import Envelope

__all__ = [
    "branch_count_error",
    "each_aliases",
    "max_extent",
    "period_shape",
    "prune_branches",
    "resolve_alias_ops",
    "resolve_extent",
    "split_tuple",
]


def branch_count_error(schedule: ScheduleIr, envelope: Envelope) -> tuple[str, str] | None:
    """Rejects ambiguous or multi-count `CountLe` guards on a shared `envelope` axis."""
    ax_cnts: dict[str, set[str]] = {}
    cnt_axes: dict[str, set[str]] = {}
    for axis, name, _ in schedule.counts:
        ax_cnts.setdefault(axis, set()).add(name)
        cnt_axes.setdefault(name, set()).add(axis)
    env_axes = {entry.axis for entry in envelope.axes}
    used: dict[str, set[str | None]] = {}

    def walk(steps: tuple[Step, ...]) -> tuple[str, str] | None:
        for step in steps:
            if isinstance(step, Each):
                if (err := walk(step.body)) is not None:
                    return err
            elif isinstance(step, Branch):
                guard = step.effective_guard
                if isinstance(guard, CountLe):
                    if guard.count is None and len(ax_cnts.get(guard.axis, ())) > 1:
                        msg = f"ambiguous branch on multi-count axis {guard.axis!r} without count"
                        return (msg, guard.axis)
                    if guard.count is not None and cnt_axes.get(guard.count) != {guard.axis}:
                        msg = f"branch count {guard.count!r} not bound to axis {guard.axis!r}"
                        return (msg, guard.axis)
                    used.setdefault(guard.axis, set()).add(guard.count)
                if (err := walk(step.then_body)) is not None:
                    return err
                if (err := walk(step.else_body)) is not None:
                    return err
        return None

    if (err := walk(schedule.body)) is not None:
        return err
    for entry in envelope.axes:
        if (
            entry.axis in cnt_axes
            and entry.axis not in ax_cnts
            and (hit := sorted(used.keys() & cnt_axes[entry.axis]))
        ):
            msg = f"envelope key {entry.axis!r} is a count name, not branch axis {hit[0]!r}"
            return (msg, hit[0])
    for axis, counts in used.items():
        named = {cnt for cnt in counts if cnt is not None}
        if len(named) > 1:
            return (f"multiple branch counts {sorted(named)} on shared axis {axis!r}", axis)

    def check_top(steps: tuple[Step, ...]) -> tuple[str, str] | None:
        if len(steps) != 1 or not isinstance(top := steps[0], Branch):
            return None
        gd = top.effective_guard
        if not isinstance(gd, CountLe) or gd.tile is not None or gd.trip_offset != 0:
            return (f"unsupported regime branch guard {gd!r}", top.axis)
        if gd.axis not in env_axes:
            return (f"branch axis {gd.axis} missing from envelope", gd.axis)
        return check_top(top.then_body) or check_top(top.else_body)

    return check_top(schedule.body)


def prune_branches(
    schedule: ScheduleIr,
    envelope: Envelope,
    narrowed: Mapping[str, str | None] | None = None,
) -> ScheduleIr:
    """Folds dead `CountLe` branches without cross-count aliasing; preserves `IndexEq` guards."""
    spans = {entry.axis: entry.span for entry in envelope.axes}
    ax_cnts: dict[str, set[str]] = {}
    cnt_axes: dict[str, set[str]] = {}
    for axis, name, _ in schedule.counts:
        ax_cnts.setdefault(axis, set()).add(name)
        cnt_axes.setdefault(name, set()).add(axis)
    br_cnts: dict[str, set[str | None]] = {}

    def scan(steps: tuple[Step, ...]) -> None:
        for step in steps:
            if isinstance(step, Each):
                scan(step.body)
            elif isinstance(step, Branch):
                guard = step.effective_guard
                if isinstance(guard, CountLe):
                    br_cnts.setdefault(guard.axis, set()).add(guard.count)
                scan(step.then_body)
                scan(step.else_body)

    scan(schedule.body)

    def span_for(guard: CountLe) -> range | None:
        if guard.count is not None and cnt_axes.get(guard.count) != {guard.axis}:
            return None
        if guard.count is not None and guard.count in spans:
            return spans[guard.count]
        if (ax_span := spans.get(guard.axis)) is None:
            return None
        unique_ax = len(ax_cnts.get(guard.axis, ())) <= 1
        if guard.count is None:
            return ax_span if unique_ax else None
        if unique_ax:
            return ax_span
        if narrowed is not None and guard.axis in narrowed:
            return ax_span if narrowed[guard.axis] == guard.count else None
        return ax_span if br_cnts.get(guard.axis) == {guard.count} else None

    def walk(steps: tuple[Step, ...]) -> tuple[Step, ...]:
        out: list[Step] = []
        for step in steps:
            if isinstance(step, Run):
                out.append(step)
            elif isinstance(step, Each):
                out.append(step.model_copy(update={"body": walk(step.body)}))
            else:
                guard = step.effective_guard
                sp = span_for(guard) if isinstance(guard, CountLe) else None
                if sp is not None and isinstance(guard, CountLe) and guard.holds(sp.stop - 1):
                    out.extend(walk(step.then_body))
                elif sp is not None and isinstance(guard, CountLe) and not guard.holds(sp.start):
                    out.extend(walk(step.else_body))
                else:
                    tb, eb = walk(step.then_body), walk(step.else_body)
                    out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
        return tuple(out)

    new_body = walk(schedule.body)
    return schedule if new_body == schedule.body else schedule.model_copy(update={"body": new_body})


def period_shape(schedule: ScheduleIr, shape: Shape) -> Shape:
    """Clamps outermost sequential non-tiled `Each` axes to 1 period to match modulo `period`."""
    outer: set[str] = set()

    def walk(steps: tuple[Step, ...]) -> None:
        for step in steps:
            if isinstance(step, Each) and step.tile is None:
                outer.update((step.axis, step.count))
            elif isinstance(step, Branch):
                walk((*step.then_body, *step.else_body))

    walk(schedule.body)
    if not outer or not any(ax in outer and val != 1 for ax, val in shape.axes):
        return shape
    return Shape(tuple((ax, 1 if ax in outer else val) for ax, val in shape.axes))


def resolve_extent(
    each: Each, ext: Mapping[str, int], tiled_count: int, bounds: Mapping[str, int] | None = None
) -> int:  # fmt: skip
    """Resolves runtime extent for `each` from shape extents, bounds, or single-axis fallback."""
    if each.count in ext or each.axis in ext:
        return ext.get(each.count, ext.get(each.axis, 1))
    if bounds and (each.count in bounds or each.axis in bounds):
        return bounds.get(each.count, bounds.get(each.axis, 1))
    if each.tile is not None and tiled_count > 0 and len(ext) == 1:
        return next(iter(ext.values()))
    return each.tile if each.tile and each.tile > 0 else 1


def max_extent(
    each: Each, envelope: Envelope, tiled_count: int, bounds: Mapping[str, int] | None = None
) -> int:  # fmt: skip
    """Returns the largest runtime extent for `each` across `envelope` or declared counts."""
    if envelope.axes:
        hi = {entry.axis: max(1, entry.span.stop - 1) for entry in envelope.axes}
        if (
            each.count in hi
            or each.axis in hi
            or (each.tile is not None and tiled_count > 0 and len(hi) == 1)
        ):
            return max(1, resolve_extent(each, hi, tiled_count, bounds))
    if bounds and (each.count in bounds or each.axis in bounds):
        return max(1, bounds.get(each.count, bounds.get(each.axis, 1)))
    return each.tile if each.tile and each.tile > 0 else 1


def split_tuple(text: str | None) -> tuple[str, ...]:
    """Splits a Rust scalar or tuple binding expression into ordered non-empty tokens."""
    cleaned = (text or "").replace("(", " ").replace(")", " ").replace(",", " ")
    return tuple(tok for tok in cleaned.split() if tok)


def each_aliases(loops: Iterable[Each]) -> dict[str, tuple[str, ...]]:
    """Maps `Each.bind` tokens (including tuple unpacks) to producing `Each.result` tokens."""
    skip = frozenset({"_", "Default::default()", "Carry::zero()"})
    aliases: dict[str, tuple[str, ...]] = {}
    for loop in loops:
        res = loop.result or loop.carry
        if not (loop.bind and res):
            continue
        bt, rt = split_tuple(loop.bind), split_tuple(res)
        if len(bt) == len(rt):
            for b, r in zip(bt, rt, strict=True):
                if b not in skip and r not in skip and b != r:
                    aliases[b] = (r,)
        elif r_ok := tuple(r for r in rt if r not in skip):
            for b in bt:
                if b not in skip:
                    mapped = tuple(r for r in r_ok if r != b)
                    if mapped:
                        aliases[b] = mapped
    return aliases


def resolve_alias_ops(
    tok: str,
    aliases: Mapping[str, tuple[str, ...]],
    by_bind: Mapping[str, int],
    by_out: Mapping[str, int],
) -> tuple[int, ...]:
    """Transitively resolves `tok` through `Each` bind aliases to producer op indices."""
    found, queue, vis = list[int](), deque((tok,)), {tok}
    while queue:
        cur = queue.popleft()
        if (idx := by_bind.get(cur, by_out.get(cur))) is not None:
            found.append(idx)
        else:
            for nxt in aliases.get(cur, ()):
                if nxt not in vis:
                    vis.add(nxt)
                    queue.append(nxt)
    return tuple(dict.fromkeys(found))
