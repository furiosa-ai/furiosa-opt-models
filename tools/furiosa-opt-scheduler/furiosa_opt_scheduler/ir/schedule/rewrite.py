"""Pure Kleisli `apply` and forward `replay` over the 5-axis `Rewrite` ADT."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ...machine import Machine
from ...result import Err, Ok, Result, fold
from . import layout as ly
from . import rules as rw
from .rules import (
    CaseSplit,
    Elide,
    Fission,
    Fuse,
    HbmLayout,
    Hoist,
    Interchange,
    ModuloShift,
    PingPong,
    Reorder,
    Residency,
    Rewrite,
    Route,
    SliceFactor,
    SplitAxis,
    SubTile,
    Tile,
    Violation,
)
from .terms import At, Index, IteratorKind
from .tree import Branch, Each, Run, ScheduleIr, Step

__all__ = [
    "CaseSplit", "Elide", "Fission", "Fuse", "HbmLayout", "Hoist", "Interchange", "ModuloShift",
    "PingPong", "Reorder", "Residency", "Rewrite", "Route", "SliceFactor", "SplitAxis", "SubTile",
    "Tile", "Violation", "apply", "replay",
]  # fmt: skip


def apply(
    ir: ScheduleIr, rule: Rewrite, target: Machine | None = None
) -> Result[ScheduleIr, Violation]:
    """Pure Kleisli step applying one 5-axis `Rewrite` rule to `ir` under `target` invariants."""

    def flat_runs(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r for s in steps for r in (
                (s,) if isinstance(s, Run) else flat_runs(s.body) if isinstance(s, Each)
                else (*flat_runs(s.then_body), *flat_runs(s.else_body))
            )
        ]  # fmt: skip

    def map_runs(steps: tuple[Step, ...], fn: Callable[[Run], Run]) -> tuple[Step, ...]:
        return tuple(
            fn(s) if isinstance(s, Run)
            else s.model_copy(update={"body": map_runs(s.body, fn)}) if isinstance(s, Each)
            else s.model_copy(update={
                "then_body": map_runs(s.then_body, fn), "else_body": map_runs(s.else_body, fn),
            }) for s in steps
        )  # fmt: skip

    def edit_block(
        steps: tuple[Step, ...], on_seq: Callable[[tuple[Step, ...]], tuple[Step, ...] | None]
    ) -> tuple[Step, ...]:
        if (hit := on_seq(steps)) is not None:
            return hit
        return tuple(
            s.model_copy(update={"body": edit_block(s.body, on_seq)}) if isinstance(s, Each)
            else s.model_copy(update={
                "then_body": edit_block(s.then_body, on_seq),
                "else_body": edit_block(s.else_body, on_seq),
            }) if isinstance(s, Branch) else s for s in steps
        )  # fmt: skip

    def finish(
        body: tuple[Step, ...], done: bool, err: list[Violation], rname: str, miss: str
    ) -> Result[ScheduleIr, Violation]:
        if err:
            return Err(err[0])
        return Ok(ir.model_copy(update={"body": body})) if done else Err(Violation(rname, miss))

    match rule:
        case Tile(axis=ax, factor=fac):
            if fac < 1:
                return Err(Violation("Tile", f"non-positive tile factor {fac}"))
            old_t: list[int] = []

            def rw_tile(steps: tuple[Step, ...], base: int | None) -> tuple[Step, ...]:
                res: list[Step] = []
                for s in steps:
                    if isinstance(s, Each) and s.axis == ax and s.tile is not None:
                        old_t.append(s.tile)
                        upd = {"tile": fac, "body": rw_tile(s.body, s.tile)}
                        res.append(s.model_copy(update=upd))
                    elif isinstance(s, Each):
                        res.append(s.model_copy(update={"body": rw_tile(s.body, base)}))
                    elif isinstance(s, Run) and base is not None:
                        op = ly.rewrite_tile(s.op, fac, base)
                        ta = tuple(ly.rewrite_tile(a, fac, base) for a in s.type_args)
                        res.append(s.model_copy(update={"op": op, "type_args": ta}))
                    elif isinstance(s, Branch):
                        res.append(s.model_copy(update={
                            "then_body": rw_tile(s.then_body, base),
                            "else_body": rw_tile(s.else_body, base),
                        }))  # fmt: skip
                    else:
                        res.append(s)
                return tuple(res)

            body = rw_tile(ir.body, None)
            if not old_t:
                return Err(Violation("Tile", f"no tiled Each for axis {ax!r}"))
            tensors = tuple(t.rescale(ax, old_t[0], fac) for t in ir.tensors)
            bad = next((v for t in tensors if (v := rw.check_capacity(t, "Tile", target))), None)
            return Err(bad) if bad else Ok(ir.model_copy(update={"tensors": tensors, "body": body}))

        case Fission(axis=ax, cut=cut):
            err, done = list[Violation](), [False]

            def on_fis(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
                for i, s in enumerate(seq):
                    if not done[0] and isinstance(s, Each) and s.axis == ax:
                        if cut <= 0 or cut >= len(s.body):
                            err.append(Violation("Fission", f"cut {cut} out of range"))
                            return seq
                        p1, p2 = s.body[:cut], s.body[cut:]
                        d1 = {k for r in flat_runs(p1) for k in (r.bind, *r.all_outputs())}
                        if d1 & {o.name for r in flat_runs(p2) for o in r.operands}:
                            err.append(Violation("Fission", "cross-cut local dependency"))
                            return seq
                        done[0] = True
                        return (
                            *seq[:i], s.model_copy(update={"body": p1}),
                            s.model_copy(update={"body": p2}), *seq[i + 1 :],
                        )  # fmt: skip
                return None

            return finish(edit_block(ir.body, on_fis), done[0], err, "Fission", f"no Each {ax!r}")

        case Fuse(axis=ax, index=idx):
            seen, done = [0], [False]

            def hdr(e: Each) -> tuple[object, ...]:
                return (
                    e.axis, e.count, e.var, e.tile, e.trip_offset,
                    e.carry, e.init, e.bind, e.result,
                )  # fmt: skip

            def on_fuse(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
                for i in range(len(seq) - 1):
                    a, b = seq[i], seq[i + 1]
                    if (
                        not done[0] and isinstance(a, Each) and isinstance(b, Each)
                        and a.axis == ax and hdr(a) == hdr(b)
                    ):  # fmt: skip
                        if seen[0] == idx:
                            done[0] = True
                            return (
                                *seq[:i], a.model_copy(update={"body": (*a.body, *b.body)}),
                                *seq[i + 2 :],
                            )  # fmt: skip
                        seen[0] += 1
                return None

            return finish(edit_block(ir.body, on_fuse), done[0], [], "Fuse", f"no pair #{idx}")

        case Interchange(outer=o_ax, inner=i_ax):
            if o_ax == i_ax:
                return Err(Violation("Interchange", "cannot swap identical axes"))
            err, done = list[Violation](), [False]

            def swap_var(r: Run, ov: str, iv: str) -> Run:
                pos = list(r.position)
                hits = {p.var: k for k, p in enumerate(pos) if isinstance(p, Index)}
                if (oi := hits.get(ov)) is not None and (ii := hits.get(iv)) is not None:
                    pos[oi], pos[ii] = pos[ii], pos[oi]
                return r.model_copy(update={"position": tuple(pos)})

            def on_swap(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
                for i, s in enumerate(seq):
                    if (
                        not done[0] and isinstance(s, Each) and s.axis == o_ax
                        and len(s.body) == 1 and isinstance(inn := s.body[0], Each)
                        and inn.axis == i_ax
                    ):  # fmt: skip
                        runs = flat_runs(inn.body)
                        if any(
                            ax in (o_ax, i_ax) and k == IteratorKind.REDUCTION
                            for r in runs for ax, k in r.axes
                        ) or any(
                            isinstance(p, Index) and p.var in (s.var, inn.var) and p.shift
                            for r in runs for p in r.position
                        ):  # fmt: skip
                            err.append(Violation("Interchange", "reduction or shifted axis"))
                            return seq
                        ov, iv = s.var, inn.var
                        nb = map_runs(inn.body, lambda r, ov=ov, iv=iv: swap_var(r, ov, iv))
                        done[0] = True
                        sw = inn.model_copy(update={"body": (s.model_copy(update={"body": nb}),)})
                        return (*seq[:i], sw, *seq[i + 1 :])
                return None

            return finish(
                edit_block(ir.body, on_swap), done[0], err, "Interchange", f"no ({o_ax!r},{i_ax!r})"
            )
        case Elide(axis=ax):
            bmap = {k: c.bound for c in ir.counts if c.bound is not None for k in (c.name, c.axis)}
            err, done = list[Violation](), [False]

            def drop_var(r: Run, var: str, sub: dict[str, str]) -> Run:
                pos = tuple(
                    At(step=0) if isinstance(p, Index) and p.var == var else p for p in r.position
                )
                ops = tuple(
                    o.model_copy(update={"name": sub.get(o.name, o.name)}) for o in r.operands
                )
                return r.model_copy(update={"position": pos, "operands": ops})

            def on_elide(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
                for i, s in enumerate(seq):
                    if not done[0] and isinstance(s, Each) and s.axis == ax:
                        b, t = bmap.get(s.count, bmap.get(s.axis)), s.tile
                        tr = (
                            ((b + t - 1) // t if t and t > 0 else b) + s.trip_offset
                            if b is not None else -1
                        )  # fmt: skip
                        if tr != 1:
                            err.append(Violation("Elide", f"axis {ax!r} trips={tr} != 1"))
                            return seq
                        sub, sv = ({s.carry: s.init} if s.carry and s.init else {}), s.var
                        nb = map_runs(s.body, lambda r, sv=sv, sub=sub: drop_var(r, sv, sub))
                        done[0] = True
                        return (*seq[:i], *nb, *seq[i + 1 :])
                return None

            return finish(edit_block(ir.body, on_elide), done[0], err, "Elide", f"no Each {ax!r}")
        case Residency():
            return rw.rewrite_residency(ir, rule, target)
        case _:
            return Err(Violation(type(rule).__name__, "rewrite not lowered"))


def replay(
    source: ScheduleIr, steps: Sequence[Rewrite], target: Machine | None = None
) -> Result[ScheduleIr, Violation]:
    """Replays a sequence of 5-axis `Rewrite`s forward from `source` via `result.fold`."""
    return fold(source, steps, lambda cur, rule: apply(cur, rule, target))
