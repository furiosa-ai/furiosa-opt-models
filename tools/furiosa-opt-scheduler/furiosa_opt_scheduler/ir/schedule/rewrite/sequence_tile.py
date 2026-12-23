"""Axis 1 (`Sequence`) tiling rewrites: `Tile` and `Split`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ....machine import Machine
from ....result import Err, Ok, Result
from ..algebra import rewrite_stmts_ctx, rewrite_stmts_result
from ..ir import (
    AxisParam,
    Carry,
    End,
    Fold,
    Hbm,
    MappingParam,
    Op,
    Opaque,
    OpId,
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
from .sequence_intro import introduce_fold

__all__ = ["Split", "Tile", "apply_split", "apply_tile"]


@dataclass(frozen=True, slots=True)
class Tile:
    """Changes the tile width of `Fold(axis)` or introduces a new `Fold(axis)` over `span`."""

    axis: str
    factor: int
    index: int | None = None
    span: tuple[OpId, ...] = ()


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
    """Rewrites tile width of `Fold(axis)` or introduces `Fold(axis, factor)` over `rule.span`."""
    if rule.factor < 1:
        return Err(Violation("Tile", f"non-positive tile factor {rule.factor}"))
    if rule.span:
        return introduce_fold(ir, rule.axis, rule.factor, rule.span, (target, bounds))
    hit: list[tuple[int, str, frozenset[ValId]]] = []
    seen = [0]

    def rescale_param(p: Param, sym: str, old: int, new: int) -> Param:
        match p:
            case AxisParam(axis=ax) if ax.symbol == sym:
                return AxisParam(axis=ax.model_copy(update={"size": new}))
            case MappingParam(mapping=m):
                nm = m.rescale(sym, old, new)
                return p if nm is m else MappingParam(mapping=nm)
            case TensorParam(tensor=t) if not isinstance(t, Opaque) and (
                not isinstance(t, Hbm) or sym in t.axes()
            ):
                nt = t.rescale(sym, old, new)
                return p if nt is t else TensorParam(tensor=nt)
            case _:
                return p

    def resolve_sym(fold: Fold, old: int, vids: frozenset[ValId]) -> str:
        sizes: dict[str, int] = {}
        for v in vids:
            t = ir.values[v]
            if not isinstance(t, Hbm | Opaque):
                for sym, sz in t.axis_sizes().items():
                    sizes[sym] = max(sizes.get(sym, 0), sz)
        if fold.axis in sizes:
            return fold.axis
        cands = sorted(sym for sym, sz in sizes.items() if sz == old)
        if not cands:
            return fold.axis
        low = fold.axis.lower()
        return next((c for c in cands if low in c.lower()), cands[0])

    def tile_step(
        st: Stmt, active: tuple[str, int] | None
    ) -> tuple[tuple[Stmt, ...] | None, tuple[str, int] | None]:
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
                    nb = rewrite_stmts_ctx(body, (sym, old_t), tile_step)
                    return (st.model_copy(update={"tile": rule.factor, "body": nb}),), active
            case Op(params=params) if active is not None:
                np = tuple(rescale_param(p, active[0], active[1], rule.factor) for p in params)
                return (st.model_copy(update={"params": np}),), active
            case _:
                pass
        return None, active

    body = rewrite_stmts_ctx(ir.body, None, tile_step)
    if not hit:
        return Err(Violation("Tile", f"no tiled Fold for axis {rule.axis!r}"))
    old_t, sym, vids = hit[0]
    t_bounds = {**(bounds or {}), sym: rule.factor}
    values = dict(ir.values)
    for vid in vids:
        cur = values[vid]
        if isinstance(cur, Opaque) or (isinstance(cur, Hbm) and sym not in cur.axes()):
            continue
        upd = cur.rescale(sym, old_t, rule.factor)
        if isinstance(cur, Hbm):
            values[vid] = upd
            continue
        if upd != cur and (bad := check_capacity(upd, "Tile", target, t_bounds)) is not None:
            return Err(bad)
        values[vid] = upd
    return Ok(ir.model_copy(update={"values": values, "body": body}))


def apply_split(ir: ScheduleIr, rule: Split) -> Result[ScheduleIr, Violation]:
    """Splits an untiled `Fold` into a tiled `Fold`, or sub-tiles a tiled `Fold` cleanly."""
    if rule.factor < 1:
        return Err(Violation("Split", f"non-positive split factor {rule.factor}"))
    pool = IdPool.of(ir)
    done, seen = False, 0

    def split_step(st: Stmt) -> Result[tuple[Stmt, ...] | None, Violation]:
        nonlocal done, seen
        if not done and isinstance(st, Fold) and st.axis == rule.axis:
            idx, seen = seen, seen + 1
            if rule.index is not None and idx != rule.index:
                return Ok(None)
            cur_t = st.tile
            if cur_t is None:
                done = True
                return Ok((st.model_copy(update={"tile": rule.factor}),))
            if rule.factor >= cur_t or cur_t % rule.factor != 0:
                return Err(Violation("Split", f"{rule.factor} does not divide {cur_t}"))
            in_ax = rule.inner_axis or f"{st.axis}Sub"
            subs: dict[ValId, ValId] = {}
            in_c, out_c = list[Carry](), list[Carry]()
            for c in st.carries:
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
                body=subst_vals(st.body, subs),
            )
            done = True
            return Ok((st.model_copy(update={"carries": tuple(out_c), "body": (inner,)}),))
        return Ok(None)

    match rewrite_stmts_result(ir.body, split_step):
        case Err() as err:
            return err
        case Ok(body):
            if not done:
                return Err(Violation("Split", f"no Fold for axis {rule.axis!r}"))
            return Ok(ir.model_copy(update={"values": pool.values, "body": body}))
