"""Axis 1 (`Sequence`) tiling rewrites: `Tile` and `Split`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ....machine import Machine
from ....result import Err, Ok, Result
from .. import layout as ly
from ..ir import (
    AxisParam,
    Branch,
    Carry,
    Empty,
    End,
    Fold,
    MappingParam,
    Op,
    Opaque,
    Param,
    ScheduleIr,
    Start,
    Stmt,
    TensorParam,
    ValId,
    Violation,
)
from .clone import check_capacity
from .common import IdPool, collect_defs, collect_uses, subst_vals

__all__ = ["Split", "Tile", "apply_split", "apply_tile"]


@dataclass(frozen=True, slots=True)
class Tile:
    """Changes the tile width of a tiled `Fold(axis)` and rescales loop-local layouts."""

    axis: str
    factor: int
    index: int | None = None


@dataclass(frozen=True, slots=True)
class Split:
    """Tiles an untiled `Fold(axis)` or sub-tiles a tiled `Fold(axis)` by `factor`."""

    axis: str
    factor: int
    inner_axis: str = ""
    index: int | None = None


def apply_tile(
    ir: ScheduleIr,
    rule: Tile,
    target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[ScheduleIr, Violation]:
    """Rewrites tile width of `Fold(axis)` to `rule.factor` and rescales touched layouts."""
    if rule.factor < 1:
        return Err(Violation("Tile", f"non-positive tile factor {rule.factor}"))
    hit: list[tuple[int, str, frozenset[ValId]]] = []
    seen = [0]

    def rescale_param(p: Param, sym: str, old: int, new: int) -> Param:
        match p:
            case AxisParam(axis=ax) if ax.symbol == sym:
                return AxisParam(axis=ax.model_copy(update={"size": new}))
            case MappingParam(mapping=m):
                nm = m.rescale(sym, old, new)
                return p if nm is m else MappingParam(mapping=nm)
            case TensorParam(tensor=t) if not isinstance(t, ly.HbmTensor | Opaque):
                nt = t.rescale(sym, old, new)
                return p if nt is t else TensorParam(tensor=nt)
            case _:
                return p

    def resolve_sym(fold: Fold, old: int, vids: frozenset[ValId]) -> str:
        sizes: dict[str, int] = {}
        for v in vids:
            t = ir.values[v]
            if not isinstance(t, ly.HbmTensor | Opaque):
                for sym, sz in t.axis_sizes().items():
                    sizes[sym] = max(sizes.get(sym, 0), sz)
        if fold.axis in sizes:
            return fold.axis
        cands = sorted(sym for sym, sz in sizes.items() if sz == old)
        if not cands:
            return fold.axis
        low = fold.axis.lower()
        return next((c for c in cands if low in c.lower()), cands[0])

    def walk(stmts: tuple[Stmt, ...], active: tuple[str, int] | None) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for st in stmts:
            match st:
                case Fold(axis=ax, tile=old_t, carries=carries, body=body) if (
                    ax == rule.axis and old_t is not None
                ):
                    idx, seen[0] = seen[0], seen[0] + 1
                    if rule.index is None or idx == rule.index:
                        vids = frozenset(
                            collect_defs(body)
                            | collect_uses(body)
                            | {v for c in carries for v in (c.init, c.param, c.result, c.out)}
                        )
                        sym = resolve_sym(st, old_t, vids)
                        hit.append((old_t, sym, vids))
                        nb = walk(body, (sym, old_t))
                        out.append(st.model_copy(update={"tile": rule.factor, "body": nb}))
                    else:
                        out.append(st.model_copy(update={"body": walk(body, active)}))
                case Fold(body=body):
                    out.append(st.model_copy(update={"body": walk(body, active)}))
                case Op(params=params) if active is not None:
                    np = tuple(rescale_param(p, active[0], active[1], rule.factor) for p in params)
                    out.append(st.model_copy(update={"params": np}))
                case Branch(then_body=tb, else_body=eb):
                    out.append(
                        st.model_copy(
                            update={"then_body": walk(tb, active), "else_body": walk(eb, active)}
                        )
                    )
                case Empty() | Op():
                    out.append(st)
        return tuple(out)

    body = walk(ir.body, None)
    if not hit:
        return Err(Violation("Tile", f"no tiled Fold for axis {rule.axis!r}"))
    old_t, sym, vids = hit[0]
    t_bounds = {**(bounds or {}), sym: rule.factor}
    values = dict(ir.values)
    for vid in vids:
        cur = values[vid]
        if isinstance(cur, ly.HbmTensor | Opaque):
            continue
        upd = cur.rescale(sym, old_t, rule.factor)
        if upd != cur and (bad := check_capacity(upd, "Tile", target, t_bounds)) is not None:
            return Err(bad)
        values[vid] = upd
    return Ok(ir.model_copy(update={"values": values, "body": body}))


def apply_split(ir: ScheduleIr, rule: Split) -> Result[ScheduleIr, Violation]:
    """Splits an untiled `Fold` into a tiled `Fold`, or sub-tiles a tiled `Fold` cleanly."""
    if rule.factor < 1:
        return Err(Violation("Split", f"non-positive split factor {rule.factor}"))
    pool = IdPool.of(ir)
    err, done, seen = list[Violation](), [False], [0]

    def walk(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for st in stmts:
            match st:
                case Fold(axis=ax, tile=cur_t, carries=carries, body=body) if (
                    not done[0] and ax == rule.axis
                ):
                    idx, seen[0] = seen[0], seen[0] + 1
                    if rule.index is not None and idx != rule.index:
                        out.append(st.model_copy(update={"body": walk(body)}))
                        continue
                    if cur_t is None:
                        done[0] = True
                        out.append(st.model_copy(update={"tile": rule.factor}))
                    elif rule.factor >= cur_t or cur_t % rule.factor != 0:
                        err.append(Violation("Split", f"{rule.factor} does not divide {cur_t}"))
                        out.append(st)
                    else:
                        in_ax = rule.inner_axis or f"{ax}Sub"
                        subs: dict[ValId, ValId] = {}
                        in_c, out_c = list[Carry](), list[Carry]()
                        for c in carries:
                            ip = pool.fresh_val(pool.values[c.param])
                            io = pool.fresh_val(pool.values[c.out])
                            subs[c.param] = ip
                            in_c.append(
                                Carry(
                                    init=c.param,
                                    param=ip,
                                    result=subs.get(c.result, c.result),
                                    out=io,
                                )
                            )
                            out_c.append(Carry(init=c.init, param=c.param, result=io, out=c.out))
                        inner = Fold(
                            axis=in_ax,
                            tile=rule.factor,
                            start=Start(axis=in_ax),
                            end=End(axis=in_ax),
                            var=f"{st.var}_sub",
                            carries=tuple(in_c),
                            body=subst_vals(body, subs),
                        )
                        done[0] = True
                        out.append(
                            st.model_copy(update={"carries": tuple(out_c), "body": (inner,)})
                        )
                case Fold(body=body):
                    out.append(st.model_copy(update={"body": walk(body)}))
                case Branch(then_body=tb, else_body=eb):
                    out.append(st.model_copy(update={"then_body": walk(tb), "else_body": walk(eb)}))
                case Empty() | Op():
                    out.append(st)
        return tuple(out)

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Split", f"no Fold for axis {rule.axis!r}"))
    return Ok(ir.model_copy(update={"values": pool.values, "body": body}))
