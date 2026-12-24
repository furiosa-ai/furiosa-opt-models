"""3-axis monadic search spaces `(sequence, tensor, method)` with lazy catalog imports."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...cost.events import Shape
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ...space import Space
from ..program.records import TransferKind, TransferPlan
from .operand import LayoutChoice
from .proof import AxisRange, Envelope, Proof, dedup_space, filter_space, of_space, pure_space
from .proof import reduce_space as reduce_space
from .sequence import fold_tiles, hoistable_ops, loop_nests, shift_caps

__all__ = [
    "AxisRange",
    "Envelope",
    "LayoutChoice",
    "Proof",
    "TransferKind",
    "dedup_space",
    "filter_space",
    "fold_tiles",
    "hoistable_ops",
    "legal_methods",
    "loop_nests",
    "of_space",
    "pure_space",
    "reduce_space",
    "shift_caps",
    "tensor_choices",
    "transfer_alternatives",
]


def legal_methods(
    op: sc.Op,
    choice: LayoutChoice,
    visa: VisaIr,
    machine: Machine,
    scope: tuple[sc.ScheduleIr, PyMapping[str, int]] | None = None,
) -> Space[mt.ExecMethod, Proof]:
    """Lazily invokes Axis-3 method catalog enumeration."""
    from .method import legal_methods as run_methods

    return run_methods(op, choice, visa, machine, scope=scope)


def tensor_choices(
    op: sc.Op, ir: sc.ScheduleIr, visa: VisaIr, shape: Shape, machine: Machine
) -> Space[LayoutChoice, Proof]:
    """Lazily invokes Axis-2 tensor choice catalog enumeration."""
    from .tensor import tensor_choices as run_tensor

    return run_tensor(op, ir, visa, shape, machine)


def transfer_alternatives(
    src: sc.ValueType, dst: sc.ValueType, shape: Shape, machine: Machine
) -> Space[TransferPlan, Proof]:
    """Lazily invokes boundary transfer catalog enumeration."""
    from .transfer import transfer_alternatives as run_xfer

    return run_xfer(src, dst, shape, machine)
