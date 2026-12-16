"""Pure Kleisli `apply` and forward `replay` over the 5-axis `Rewrite` ADT."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections.abc import Mapping as PyMapping

from ...machine import Machine
from ...result import Err, Ok, Result, fold
from . import layout as ly
from . import rules as rw
from . import space_rules as sp
from . import temporal as tp
from . import transfer_rules as tr
from .rules import (
    CaseSplit,
    Elide,
    Fission,
    Fuse,
    HbmLayout,
    Hoist,
    InsertTransfer,
    Interchange,
    ModuloShift,
    PingPong,
    RemoveTransfer,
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
from .terms import Index, IteratorKind, OpKind
from .tile import rewrite_tile_steps, tile_tensor_error
from .tree import Each, Run, ScheduleIr, Step

__all__ = [
    "CaseSplit", "Elide", "Fission", "Fuse", "HbmLayout", "Hoist", "InsertTransfer",
    "Interchange", "ModuloShift", "PingPong", "RemoveTransfer", "Reorder", "Residency",
    "Rewrite", "Route", "SliceFactor", "SplitAxis", "SubTile", "Tile", "Violation", "apply",
    "replay",
]  # fmt: skip


def apply(
    ir: ScheduleIr,
    rule: Rewrite,
    target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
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

    def finish(
        body: tuple[Step, ...], done: bool, err: list[Violation], rname: str, miss: str
    ) -> Result[ScheduleIr, Violation]:
        if err:
            return Err(err[0])
        return Ok(ir.model_copy(update={"body": body})) if done else Err(Violation(rname, miss))

    match rule:
        case Tile(axis=ax, factor=fac, index=idx):
            if fac < 1:
                return Err(Violation("Tile", f"non-positive tile factor {fac}"))
            body, hit = rewrite_tile_steps(ir.body, ax, fac, {t.name: t for t in ir.tensors}, idx)
            if hit is None:
                return Err(Violation("Tile", f"no tiled Each for axis {ax!r}"))
            touched = hit[2]
            tensors = tuple(
                t
                if isinstance(t, ly.HbmTensor) or (touched is not None and t.name not in touched)
                else t.rescale(hit[1], hit[0], fac)
                for t in ir.tensors
            )
            trf_in = frozenset(
                o.name
                for r in flat_runs(ir.body)
                if r.op_kind is OpKind.CONTRACT
                for o in r.operands
            )
            t_bounds = {**(bounds or {}), hit[1]: fac}
            bad = next(
                (
                    Violation("Tile", msg)
                    for orig_t, nt in zip(ir.tensors, tensors, strict=True)
                    if nt != orig_t
                    and target is not None
                    and (
                        msg := tile_tensor_error(
                            nt, hit[1], target.chip, t_bounds, trf_half=nt.name in trf_in
                        )
                    )
                ),
                None,
            )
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

            return finish(
                sp.map_blocks(ir.body, on_fis), done[0], err, "Fission", f"no Each {ax!r}"
            )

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

            return finish(sp.map_blocks(ir.body, on_fuse), done[0], [], "Fuse", f"no pair #{idx}")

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
                sp.map_blocks(ir.body, on_swap), done[0], err, "Interchange", f"no ({o_ax},{i_ax})"
            )
        case Elide():
            return sp.elide_each(ir, rule, bounds)
        case SplitAxis():
            return sp.split_axis(ir, rule)
        case SubTile():
            return sp.sub_tile(ir, rule)
        case Residency():
            return rw.residency(ir, rule, target, bounds)
        case SliceFactor():
            return sp.slice_factor(ir, rule, target, bounds)
        case HbmLayout():
            return sp.hbm_layout(ir, rule)
        case Route():
            return tp.route(ir, rule)
        case InsertTransfer():
            return tr.insert_transfer(ir, rule, target)
        case RemoveTransfer():
            return tr.remove_transfer(ir, rule)
        case Reorder():
            return tp.reorder(ir, rule)
        case Hoist():
            return tp.hoist(ir, rule)
        case ModuloShift():
            return tp.modulo_shift(ir, rule)
        case PingPong():
            return tp.ping_pong(ir, rule, target, bounds)
        case CaseSplit():
            return sp.case_split(ir, rule)


def replay(
    source: ScheduleIr,
    steps: Sequence[Rewrite],
    target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[ScheduleIr, Violation]:
    """Replays a sequence of 5-axis `Rewrite`s forward from `source` via `result.fold`."""
    return fold(source, steps, lambda cur, rule: apply(cur, rule, target, bounds))
