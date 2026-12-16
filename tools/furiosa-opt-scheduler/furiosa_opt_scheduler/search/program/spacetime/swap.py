"""Loop-interchange legality and AST swap helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ....ir.schedule import (
    Branch,
    CountDecl,
    CountLe,
    Each,
    Index,
    IndexEq,
    IteratorKind,
    Run,
    SlotReason,
    Step,
)
from ..model import AxisSwap

__all__ = [
    "can_swap",
    "canonical_slot_pairs",
    "fresh_loop_var",
    "map_runs",
    "swap_once",
    "swap_pair",
    "swappable_pairs",
    "used_loop_vars",
]


def map_runs(
    steps: tuple[Step, ...], enc: tuple[Each, ...], fn: Callable[[Run, tuple[Each, ...]], Run]
) -> tuple[Step, ...]:
    """Applies `fn` to every `Run` in `steps` with its enclosing `Each` stack."""
    out: list[Step] = []
    for step in steps:
        if isinstance(step, Run):
            out.append(fn(step, enc))
        elif isinstance(step, Each):
            out.append(step.model_copy(update={"body": map_runs(step.body, (*enc, step), fn)}))
        else:
            tb, eb = map_runs(step.then_body, enc, fn), map_runs(step.else_body, enc, fn)
            out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
    return tuple(out)


def swap_once(steps: tuple[Step, ...], pair: AxisSwap) -> tuple[tuple[Step, ...] | None, bool]:
    """Swaps the first adjacent `Each` pair matching `pair`, returning `(new_steps, swapped)`."""
    out: list[Step] = []
    done = False
    for step in steps:
        if isinstance(step, Each):
            inn = step.body[0] if len(step.body) == 1 and isinstance(step.body[0], Each) else None
            if not done and inn is not None and AxisSwap(step.axis, inn.axis) == pair:
                if not can_swap(step, inn):
                    return None, False
                out.append(swap_pair(step, inn))
                done = True
            else:
                sub, sub_done = swap_once(step.body, pair)
                if sub is None:
                    return None, False
                done = done or sub_done
                out.append(step.model_copy(update={"body": sub}))
        elif isinstance(step, Branch):
            tb, t_done = swap_once(step.then_body, pair)
            if tb is None:
                return None, False
            eb, e_done = swap_once(step.else_body, pair)
            if eb is None:
                return None, False
            done = done or t_done or e_done
            out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
        else:
            out.append(step)
    return tuple(out), done


def swappable_pairs(steps: tuple[Step, ...]) -> tuple[AxisSwap, ...]:
    """Collects all legal adjacent `Parallel` `AxisSwap` pairs in `steps`."""
    out: list[AxisSwap] = []
    for step in steps:
        if isinstance(step, Each):
            if (
                len(step.body) == 1
                and isinstance(inn := step.body[0], Each)
                and can_swap(step, inn)
            ):
                out.append(AxisSwap(step.axis, inn.axis))
            out.extend(swappable_pairs(step.body))
        elif isinstance(step, Branch):
            out.extend(swappable_pairs((*step.then_body, *step.else_body)))
    return tuple(out)


def can_swap(outer: Each, inner: Each) -> bool:
    """Checks whether adjacent `outer`/`inner` `Each` loops can legally interchange."""
    runs: list[Run] = []
    map_runs(inner.body, (), lambda r, _: (runs.append(r), r)[1])
    axes_all = [ax for r in runs for ax in r.axes]
    loop_vars = (outer.var, inner.var)
    shifted = any(
        isinstance(p, Index) and p.var in loop_vars and p.shift for r in runs for p in r.position
    )
    has_red = any(
        ax in (outer.axis, inner.axis) and k == IteratorKind.REDUCTION for ax, k in axes_all
    )
    has_par = {(outer.axis, IteratorKind.PARALLEL), (inner.axis, IteratorKind.PARALLEL)} <= set(
        axes_all
    )
    return outer.axis != inner.axis and bool(runs) and not shifted and not has_red and has_par


def swap_pair(outer: Each, inner: Each) -> Each:
    """Returns a new loop nest with `outer` and `inner` interchanged and run indices swapped."""

    def swap_pos(run: Run, _: tuple[Each, ...]) -> Run:
        pos = list(run.position)
        ix = {p.var: k for k, p in enumerate(pos) if isinstance(p, Index)}
        if outer.var in ix and inner.var in ix:
            pos[ix[outer.var]], pos[ix[inner.var]] = pos[ix[inner.var]], pos[ix[outer.var]]
        return run.model_copy(update={"position": tuple(pos)})

    outer_upd = {
        "axis": outer.axis, "tile": outer.tile, "count": outer.count,
        "var": outer.var, "trip_offset": outer.trip_offset,
    }  # fmt: skip
    inner_upd = {
        "axis": inner.axis, "tile": inner.tile, "count": inner.count,
        "var": inner.var, "trip_offset": inner.trip_offset,
    }  # fmt: skip
    new_inner = inner.model_copy(update={**outer_upd, "body": map_runs(inner.body, (), swap_pos)})
    return outer.model_copy(update={**inner_upd, "body": (new_inner,)})


def used_loop_vars(steps: tuple[Step, ...]) -> frozenset[str]:
    """Collects all `Each.var` loop variable names currently bound in `steps`."""
    found: set[str] = set()
    for step in steps:
        if isinstance(step, Each):
            found.add(step.var)
            found.update(used_loop_vars(step.body))
        elif isinstance(step, Branch):
            found.update(used_loop_vars(step.then_body))
            found.update(used_loop_vars(step.else_body))
    return frozenset(found)


def fresh_loop_var(axis: str, used: frozenset[str]) -> str:
    """Picks a deterministic loop variable name for `axis` avoiding collisions in `used`."""
    for cand in (axis[0].lower(), axis.lower()):
        if cand not in used:
            return cand
    idx = 0
    while (cand := f"{axis.lower()}_{idx}") in used:
        idx += 1
    return cand


def canonical_slot_pairs(
    steps: tuple[Step, ...],
    counts: Sequence[CountDecl] = (),
) -> tuple[dict[int, frozenset[int]], frozenset[int]]:
    """Matches in-loop `IndexEq` slot branches to immediate post-loop `CountLe` fallbacks."""
    axis_counts: dict[str, set[str]] = {}
    for axis, name, _ in counts:
        axis_counts.setdefault(axis, set()).add(name)

    def strip_var(body: tuple[Step, ...], var: str) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in body:
            match s:
                case Run():
                    pos = tuple(
                        p for p in s.position if not (isinstance(p, Index) and p.var == var)
                    )
                    out.append(s.model_copy(update={"position": pos}))
                case Each():
                    out.append(s.model_copy(update={"body": strip_var(s.body, var)}))
                case Branch():
                    tb, eb = strip_var(s.then_body, var), strip_var(s.else_body, var)
                    out.append(s.model_copy(update={"then_body": tb, "else_body": eb}))
        return tuple(out)

    def has_run(body: tuple[Step, ...]) -> bool:
        return any(
            isinstance(s, Run)
            or (isinstance(s, Each) and has_run(s.body))
            or (isinstance(s, Branch) and (has_run(s.then_body) or has_run(s.else_body)))
            for s in body
        )

    collapsed: dict[int, frozenset[int]] = {}
    fallbacks: set[int] = set()
    for idx, step in enumerate(steps):
        if not isinstance(step, Each):
            continue
        cands = [
            (si, sub.effective_guard.slot, sub)
            for si, sub in enumerate(step.body)
            if isinstance(sub, Branch)
            and isinstance(sub.reason, SlotReason)
            and not sub.else_body
            and isinstance(sub.effective_guard, IndexEq)
            and sub.effective_guard.var == step.var
            and sub.effective_guard.slot == sub.reason.slot
        ]
        cand_idx = {si for si, _, _ in cands}
        if not cands or not any(
            has_run((sub,)) for si, sub in enumerate(step.body) if si not in cand_idx
        ):
            continue
        used_sub: set[int] = set()
        j = idx + 1
        while j < len(steps) and isinstance(fb := steps[j], Branch):
            if not (
                isinstance(fb.reason, SlotReason)
                and not fb.else_body
                and isinstance(g := fb.effective_guard, CountLe)
                and (g.axis, g.threshold, g.tile, g.trip_offset)
                == (step.axis, fb.reason.slot, step.tile, step.trip_offset)
                and (
                    g.count == step.count
                    or (g.count is None and axis_counts.get(step.axis) == {step.count})
                )
            ):
                break
            fb_norm = strip_var(fb.then_body, step.var)
            hit = next(
                (
                    si
                    for si, slot, sub in cands
                    if si not in used_sub
                    and slot == fb.reason.slot
                    and strip_var(sub.then_body, step.var) == fb_norm
                ),
                None,
            )
            if hit is None:
                break
            used_sub.add(hit)
            fallbacks.add(j)
            j += 1
        if used_sub:
            collapsed[idx] = frozenset(used_sub)
    return collapsed, frozenset(fallbacks)
