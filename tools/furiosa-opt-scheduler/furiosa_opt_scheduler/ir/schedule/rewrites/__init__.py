"""Pure 3-axis `(Sequence, Tensor, Method)` monadic rewrite engine and forward `replay`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence

from ....machine import Machine
from ....result import Derivation, Result, fold
from ..ir import ScheduleIr, Violation
from .method import MethodRewrite, SetMethod, apply_method
from .sequence import (
    CaseSplit,
    Elide,
    Fission,
    Fuse,
    Hoist,
    Interchange,
    Reorder,
    SequenceRewrite,
    Shift,
    Split,
    Tile,
    apply_sequence,
)
from .tensor import InsertTransfer, RemoveTransfer, SetTensor, TensorRewrite, apply_tensor

__all__ = [
    "CaseSplit",
    "Elide",
    "Fission",
    "Fuse",
    "Hoist",
    "InsertTransfer",
    "Interchange",
    "MethodRewrite",
    "RemoveTransfer",
    "Reorder",
    "Rewrite",
    "SequenceRewrite",
    "SetMethod",
    "SetTensor",
    "Shift",
    "Split",
    "TensorRewrite",
    "Tile",
    "Violation",
    "apply",
    "replay",
]

Rewrite = SequenceRewrite | TensorRewrite | MethodRewrite


def apply(
    ir: ScheduleIr,
    rule: Rewrite,
    target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[ScheduleIr, Violation]:
    """Applies one 3-axis `Rewrite` rule to `ir` with exhaustive dispatch."""
    match rule:
        case (
            Tile()
            | Split()
            | Fuse()
            | Fission()
            | Interchange()
            | Elide()
            | Reorder()
            | Hoist()
            | Shift()
            | CaseSplit()
        ):
            return apply_sequence(ir, rule, target, bounds)
        case SetTensor() | InsertTransfer() | RemoveTransfer():
            return apply_tensor(ir, rule, target, bounds)
        case SetMethod():
            return apply_method(ir, rule)


def replay(
    ir: ScheduleIr,
    rules: Sequence[Rewrite],
    target: Machine | None = None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[Derivation[ScheduleIr, Rewrite], Violation]:
    """Replays `rules` forward from `ir` via monadic `fold` and `Derivation.step`."""
    return fold(
        Derivation(ir),
        rules,
        lambda deriv, rule: deriv.step(rule, lambda cur: apply(cur, rule, target, bounds)),
    )
