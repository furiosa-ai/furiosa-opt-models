"""Generalized Axis-1 `SubTile` rewrite lowering with outer widening and invariant lifting."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...machine import Machine
from ...result import Err, Ok, Result
from . import layout as ly
from .method import is_dma_method
from .names import collect_locals, unpack_names
from .rules import SubTile, Violation
from .terms import CountDecl, Index, OpKind, OpRole
from .tile import resolve_tile_axis, rewrite_tile, tile_tensor_error
from .tree import Branch, Each, Run, ScheduleIr, Step

__all__ = ["sub_tile"]


def sub_tile(
    ir: ScheduleIr, rule: SubTile, target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[ScheduleIr, Violation]:  # fmt: skip
    """Sub-tiles a tiled `Each(axis)` into nested `(outer, axis+'Sub')`, lifting invariant loads."""
    if rule.factor < 1:
        return Err(Violation("SubTile", f"non-positive factor {rule.factor}"))
    layouts = {t.name: t for t in ir.tensors}
    err, done = list[Violation](), [False]
    meta: list[tuple[int, int, str, CountDecl, frozenset[str]]] = []

    def flat_runs(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r for s in steps for r in (
                (s,) if isinstance(s, Run) else flat_runs(s.body) if isinstance(s, Each)
                else (*flat_runs(s.then_body), *flat_runs(s.else_body))
            )
        ]  # fmt: skip

    def rescale_runs(steps: tuple[Step, ...], base: int, fac: int, tax: str) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                op = rewrite_tile(s.op, fac, base, tax)
                ta = tuple(rewrite_tile(a, fac, base, tax) for a in s.type_args)
                out.append(s.model_copy(update={"op": op, "type_args": ta}))
            elif isinstance(s, Each):
                out.append(s.model_copy(update={"body": rescale_runs(s.body, base, fac, tax)}))
            else:
                out.append(s.model_copy(update={
                    "then_body": rescale_runs(s.then_body, base, fac, tax),
                    "else_body": rescale_runs(s.else_body, base, fac, tax),
                }))  # fmt: skip
        return tuple(out)

    def walk(seq: tuple[Step, ...]) -> tuple[Step, ...]:
        for i, s in enumerate(seq):
            if not done[0] and isinstance(s, Each) and s.axis == rule.axis and s.tile is not None:
                if any(isinstance(c, Each) and c.tile is not None for c in s.body):
                    err.append(Violation("SubTile", f"{rule.axis!r} is already sub-tiled"))
                    return seq
                eff_outer = rule.outer if rule.outer is not None else s.tile
                if rule.factor >= eff_outer or eff_outer % rule.factor != 0:
                    err.append(Violation("SubTile", f"{rule.factor} does not divide {eff_outer}"))
                    return seq
                pre, inn = list[Step](), list[Step]()
                dep_loc = set(unpack_names(s.carry))
                res_set = frozenset(unpack_names(s.result))
                for st in s.body:
                    is_st = False
                    if isinstance(st, Run):
                        hbm_o = isinstance(layouts.get(st.output), ly.HbmTensor)
                        is_st = st.role is OpRole.STORE or (is_dma_method(st.method) and hbm_o)
                    inv = (
                        isinstance(st, Run) and not is_st
                        and s.axis not in {ax for ax, _ in st.axes}
                        and not any(isinstance(p, Index) and p.var == s.var for p in st.position)
                        and st.bind not in res_set and not (res_set & set(st.all_outputs()))
                        and not any(o.name in dep_loc for o in st.operands)
                    )  # fmt: skip
                    if inv:
                        pre.append(st)
                    else:
                        inn.append(st)
                        dep_loc.update(collect_locals((st,)))
                if not inn:
                    err.append(Violation("SubTile", "no tile-dependent body to sub-tile"))
                    return seq
                tax = resolve_tile_axis(s, layouts)
                inn_t = tuple(inn)
                if rule.factor != s.tile:
                    inn_t = rescale_runs(inn_t, s.tile, rule.factor, tax)
                touched = frozenset(
                    k for r in flat_runs(inn_t)
                    for b in (*r.all_outputs(), r.bind, *(o.name for o in r.operands))
                    for k in (b, f"{b}_scales", f"{b}_scale")
                )  # fmt: skip
                sub_ax, sub_cnt, sub_var = f"{s.axis}Sub", f"{s.count}_sub", f"{s.var}_sub"
                inner = Each(
                    axis=sub_ax, tile=rule.factor, count=sub_cnt, var=sub_var, carry=s.carry,
                    init=s.carry if s.has_carry else None, bind=s.result if s.has_carry else None,
                    result=s.result, body=inn_t, tile_axis=tax,
                )  # fmt: skip
                decl = CountDecl(sub_ax, sub_cnt, eff_outer)
                meta.append((s.tile, rule.factor, tax, decl, touched))
                done[0] = True
                outer_e = s.model_copy(update={"tile": eff_outer, "body": (*pre, inner)})
                return (*seq[:i], outer_e, *seq[i + 1 :])
        return tuple(
            s.model_copy(update={"body": walk(s.body)}) if isinstance(s, Each)
            else s.model_copy(update={
                "then_body": walk(s.then_body), "else_body": walk(s.else_body),
            }) if isinstance(s, Branch) else s for s in seq
        )  # fmt: skip

    body = walk(ir.body)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("SubTile", f"no tiled Each for axis {rule.axis!r}"))
    orig_t, fac, tax, decl, touched = meta[0]
    tensors = ir.tensors
    if fac != orig_t:
        tensors = tuple(
            t if isinstance(t, ly.HbmTensor) or t.name not in touched
            else t.rescale(tax, orig_t, fac) for t in ir.tensors
        )  # fmt: skip
        trf_in = frozenset(
            o.name for r in flat_runs(body) if r.op_kind is OpKind.CONTRACT for o in r.operands
        )
        t_bounds = {**(bounds or {}), tax: fac}
        bad: Violation | None = None
        if target is not None:
            for ot, nt in zip(ir.tensors, tensors, strict=True):
                if nt != ot:
                    msg = tile_tensor_error(
                        nt, tax, target.chip, t_bounds, trf_half=nt.name in trf_in
                    )
                    if msg is not None:
                        bad = Violation("SubTile", msg)
                        break
        if bad is not None:
            return Err(bad)
    counts = (*tuple(c for c in ir.counts if (c.axis, c.name) != (decl.axis, decl.name)), decl)
    return Ok(ir.model_copy(update={"counts": counts, "tensors": tensors, "body": body}))
