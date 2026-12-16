"""Iteration-split, space-layout, and piecewise rewrite lowering helpers."""

from __future__ import annotations

from collections.abc import Callable

from ...machine import Machine
from ...result import Err, Ok, Result
from ..mapping import Broadcast, Stride
from . import layout as ly
from .rules import (
    CaseSplit,
    HbmLayout,
    SliceFactor,
    SplitAxis,
    SubTile,
    Violation,
    check_capacity,
)
from .terms import CountDecl, CountLe
from .tree import Branch, Each, ScheduleIr, Step

__all__ = [
    "case_split",
    "hbm_layout",
    "map_blocks",
    "slice_factor",
    "split_axis",
    "sub_tile",
]


def map_blocks(
    steps: tuple[Step, ...], on_seq: Callable[[tuple[Step, ...]], tuple[Step, ...] | None]
) -> tuple[Step, ...]:
    """Applies `on_seq` to the first matching block in `steps`."""
    if (hit := on_seq(steps)) is not None:
        return hit
    return tuple(
        s.model_copy(update={"body": map_blocks(s.body, on_seq)})
        if isinstance(s, Each)
        else s.model_copy(
            update={
                "then_body": map_blocks(s.then_body, on_seq),
                "else_body": map_blocks(s.else_body, on_seq),
            }
        )
        if isinstance(s, Branch)
        else s
        for s in steps
    )


def split_axis(ir: ScheduleIr, rule: SplitAxis) -> Result[ScheduleIr, Violation]:
    """Splits an untiled axis into tiled `Each(axis, tile=factor, count=inner)`."""
    if rule.factor < 1 or not rule.inner:
        return Err(Violation("SplitAxis", f"invalid split ({rule.factor}, {rule.inner!r})"))
    done = [False]

    def on_seq(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
        for i, s in enumerate(seq):
            if not done[0] and isinstance(s, Each) and s.axis == rule.axis and s.tile is None:
                done[0] = True
                upd = {"tile": rule.factor, "count": rule.inner}
                return (*seq[:i], s.model_copy(update=upd), *seq[i + 1 :])
        return None

    body = map_blocks(ir.body, on_seq)
    if not done[0]:
        return Err(Violation("SplitAxis", f"no untiled Each for axis {rule.axis!r}"))
    counts = (
        ir.counts
        if any(c.name == rule.inner for c in ir.counts)
        else (*ir.counts, CountDecl(rule.axis, rule.inner, None))
    )
    return Ok(ir.model_copy(update={"counts": counts, "body": body}))


def sub_tile(ir: ScheduleIr, rule: SubTile) -> Result[ScheduleIr, Violation]:
    """Sub-tiles a tiled `Each(axis, tile=T)` by `factor` (`T % factor == 0`, `factor < T`)."""
    if rule.factor < 1:
        return Err(Violation("SubTile", f"non-positive factor {rule.factor}"))
    err, done = list[Violation](), [False]

    def on_seq(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
        for i, s in enumerate(seq):
            if not done[0] and isinstance(s, Each) and s.axis == rule.axis and s.tile is not None:
                if rule.factor >= s.tile or s.tile % rule.factor != 0:
                    err.append(Violation("SubTile", f"{rule.factor} does not divide {s.tile}"))
                    return seq
                inner = Each(
                    axis=f"{s.axis}Sub",
                    tile=rule.factor,
                    count=f"{s.count}_sub",
                    var=f"{s.var}_sub",
                    carry=s.carry,
                    init=s.carry,
                    result=s.result,
                    body=s.body,
                )
                done[0] = True
                return (*seq[:i], s.model_copy(update={"body": (inner,)}), *seq[i + 1 :])
        return None

    body = map_blocks(ir.body, on_seq)
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("SubTile", f"no tiled Each for axis {rule.axis!r}"))
    return Ok(ir.model_copy(update={"body": body}))


def slice_factor(
    ir: ScheduleIr, rule: SliceFactor, target: Machine | None
) -> Result[ScheduleIr, Violation]:
    """Updates slice partitioning factor of one on-chip tensor, checking hardware limits."""
    if rule.factor < 1 or (rule.factor & (rule.factor - 1)) != 0:
        return Err(Violation("SliceFactor", f"non-power-of-two factor {rule.factor}"))
    found, out = False, list[ly.Tensor]()
    for t in ir.tensors:
        if t.name != rule.tensor:
            out.append(t)
            continue
        if not isinstance(t, ly.DmTensor | ly.TrfTensor | ly.VrfTensor):
            return Err(Violation("SliceFactor", f"{rule.tensor!r} has no slice mapping"))
        found = True
        nt = t.model_copy(update={"slice": Broadcast(size=rule.factor)})
        if (bad := check_capacity(nt, "SliceFactor", target)) is not None:
            return Err(bad)
        out.append(nt)
    if not found:
        return Err(Violation("SliceFactor", f"unknown tensor {rule.tensor!r}"))
    return Ok(ir.model_copy(update={"tensors": tuple(out)}))


def hbm_layout(ir: ScheduleIr, rule: HbmLayout) -> Result[ScheduleIr, Violation]:
    """Updates HBM stride layout of one `HbmTensor`."""
    if rule.stride < 1:
        return Err(Violation("HbmLayout", f"non-positive stride {rule.stride}"))
    found, out = False, list[ly.Tensor]()
    for t in ir.tensors:
        if t.name != rule.tensor:
            out.append(t)
            continue
        if not isinstance(t, ly.HbmTensor):
            return Err(Violation("HbmLayout", f"{rule.tensor!r} is not an HbmTensor"))
        found = True
        out.append(t.model_copy(update={"element": Stride(inner=t.element, stride=rule.stride)}))
    if not found:
        return Err(Violation("HbmLayout", f"unknown tensor {rule.tensor!r}"))
    return Ok(ir.model_copy(update={"tensors": tuple(out)}))


def case_split(ir: ScheduleIr, rule: CaseSplit) -> Result[ScheduleIr, Violation]:
    """Splits `ir.body` into a hardware-justified `Branch(axis <= threshold)` piecewise schedule."""
    if rule.threshold < 0:
        return Err(Violation("CaseSplit", f"negative threshold {rule.threshold}"))
    if not any(c.axis == rule.axis for c in ir.counts):
        return Err(Violation("CaseSplit", f"unknown count axis {rule.axis!r}"))
    br = Branch(
        axis=rule.axis,
        threshold=rule.threshold,
        reason=rule.reason,
        then_body=ir.body,
        else_body=ir.body,
        guard=CountLe(axis=rule.axis, threshold=rule.threshold),
    )
    return Ok(ir.model_copy(update={"body": (br,)}))
