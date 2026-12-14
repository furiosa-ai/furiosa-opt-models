"""Loop-interchange legality, AST swaps, and SpaceTime projection helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ....ir.schedule import Branch, Each, Index, IteratorKind, Run, Step
from ..model import AxisSwap

if TYPE_CHECKING:
    from . import SpaceTime

__all__ = [
    "can_swap",
    "fresh_loop_var",
    "map_runs",
    "project_steps",
    "swap_once",
    "swap_pair",
    "swappable_pairs",
    "used_loop_vars",
]


def project_steps(
    steps: tuple[Step, ...],
    enc: tuple[Each, ...],
    mappings: tuple[SpaceTime, ...],
    cursor: int,
) -> tuple[tuple[Step, ...], int]:
    """Pure functional projection of `SpaceTime` coordinates onto a step tuple."""
    out: list[Step] = []
    pos_idx = cursor
    for step in steps:
        if isinstance(step, Run):
            st = mappings[pos_idx]
            pos_idx += 1
            by_var = {e.var: t.shift for e in enc for t in st.time if t.axis == e.axis}
            pos = tuple(
                Index(var=p.var, shift=by_var[p.var])
                if isinstance(p, Index) and p.var in by_var
                else p
                for p in step.position
            )
            out.append(step.model_copy(update={"position": pos}))
        elif isinstance(step, Each):
            lo = pos_idx
            sub, pos_idx = project_steps(step.body, (*enc, step), mappings, pos_idx)
            used = mappings[lo:pos_idx]
            tile = next((t.tile for m in used for t in m.time if t.axis == step.axis), step.tile)
            hoist, kept, k = list[Step](), list[Step](), 0
            for child in sub:
                if isinstance(child, Run) and all(ta.axis != step.axis for ta in used[k].time):
                    hp = tuple(p for p in child.position if getattr(p, "var", None) != step.var)
                    hoist.append(child.model_copy(update={"position": hp}))
                else:
                    kept.append(child)
                k += isinstance(child, Run)
            out.extend((*hoist, step.model_copy(update={"tile": tile, "body": tuple(kept)})))
        else:
            tb, pos_idx = project_steps(step.then_body, enc, mappings, pos_idx)
            eb, pos_idx = project_steps(step.else_body, enc, mappings, pos_idx)
            out.append(step.model_copy(update={"then_body": tb, "else_body": eb}))
    return tuple(out), pos_idx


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

    outer_upd = {"axis": outer.axis, "tile": outer.tile, "count": outer.count, "var": outer.var}
    inner_upd = {"axis": inner.axis, "tile": inner.tile, "count": inner.count, "var": inner.var}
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
