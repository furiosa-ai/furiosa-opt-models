"""5-axis orthogonal `Rewrite` ADT definitions, `Violation`, and space-axis residency helpers."""

from __future__ import annotations

from dataclasses import dataclass

from ...machine import Machine
from ...result import Err, Ok, Result
from ..mapping import Broadcast
from ..work import MemorySpace
from . import layout as ly
from .method import ExecMethod
from .terms import BranchReason
from .tree import ScheduleIr

__all__ = [
    "CaseSplit", "Elide", "Fission", "Fuse", "HbmLayout", "Hoist", "InsertTransfer",
    "Interchange", "ModuloShift", "PingPong", "RemoveTransfer", "Reorder", "Residency",
    "Rewrite", "Route", "SliceFactor", "SplitAxis", "SubTile", "Tile", "Violation",
    "check_capacity", "residency",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class Violation:
    """Failed rewrite precondition or hardware capacity invariant."""

    rule: str
    reason: str


@dataclass(frozen=True, slots=True)
class Tile:
    axis: str
    factor: int


@dataclass(frozen=True, slots=True)
class SplitAxis:
    axis: str
    factor: int
    inner: str


@dataclass(frozen=True, slots=True)
class Fission:
    axis: str
    cut: int


@dataclass(frozen=True, slots=True)
class Fuse:
    axis: str
    index: int = 0


@dataclass(frozen=True, slots=True)
class SubTile:
    axis: str
    factor: int


@dataclass(frozen=True, slots=True)
class Interchange:
    outer: str
    inner: str


@dataclass(frozen=True, slots=True)
class Elide:
    axis: str


@dataclass(frozen=True, slots=True)
class Residency:
    tensor: str
    memory: MemorySpace


@dataclass(frozen=True, slots=True)
class SliceFactor:
    tensor: str
    factor: int


@dataclass(frozen=True, slots=True)
class HbmLayout:
    tensor: str
    stride: int


@dataclass(frozen=True, slots=True)
class Route:
    bind: str
    method: ExecMethod


@dataclass(frozen=True, slots=True)
class InsertTransfer:
    producer: str
    consumer: str
    tensor: str
    dst: ly.Tensor
    method: ExecMethod


@dataclass(frozen=True, slots=True)
class RemoveTransfer:
    bind: str


@dataclass(frozen=True, slots=True)
class Reorder:
    scope: str
    order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Hoist:
    bind: str
    axis: str


@dataclass(frozen=True, slots=True)
class ModuloShift:
    bind: str
    offset: int


@dataclass(frozen=True, slots=True)
class PingPong:
    bind: str
    slots: int = 2


@dataclass(frozen=True, slots=True)
class CaseSplit:
    axis: str
    threshold: int
    reason: BranchReason


Rewrite = (
    Tile
    | SplitAxis
    | Fission
    | Fuse
    | SubTile
    | Interchange
    | Elide
    | Residency
    | SliceFactor
    | HbmLayout
    | Route
    | InsertTransfer
    | RemoveTransfer
    | Reorder
    | Hoist
    | ModuloShift
    | PingPong
    | CaseSplit
)


def check_capacity(tensor: ly.Tensor, rule_name: str, target: Machine | None) -> Violation | None:
    """Checks hardware memory capacity invariants for `tensor` on `target`."""
    if target is None:
        return None
    sram = target.chip.cluster.pe.sram
    if isinstance(tensor, ly.TrfTensor) and tensor.slice_size() > sram.trf:
        return Violation(rule_name, f"{tensor.name} TRF {tensor.slice_size()} > {sram.trf}")
    if isinstance(tensor, ly.VrfTensor) and tensor.slice_size() > sram.vrf_usable:
        return Violation(rule_name, f"{tensor.name} VRF {tensor.slice_size()} > {sram.vrf_usable}")
    if isinstance(tensor, ly.DmTensor) and (
        tensor.slice_size() > sram.dm or tensor.per_chip_size() > target.chip.dm
    ):
        return Violation(rule_name, f"{tensor.name} DM exceeds chip capacity")
    return None


def residency(
    ir: ScheduleIr, rule: Residency, target: Machine | None
) -> Result[ScheduleIr, Violation]:
    """Rewrites residency of one named tensor in `ir.tensors`, checking hardware limits."""
    one = Broadcast(size=1)
    found = False
    out: list[ly.Tensor] = []
    for t in ir.tensors:
        if t.name != rule.tensor:
            out.append(t)
            continue
        if isinstance(t, ly.DpeTensor):
            return Err(Violation("Residency", f"cannot relocate DpeTensor {rule.tensor!r}"))
        found = True
        has_cs = isinstance(t, ly.DmTensor | ly.TrfTensor | ly.VrfTensor)
        cl = t.cluster if has_cs else one
        sl = t.slice if has_cs else one
        ln = t.lane if isinstance(t, ly.TrfTensor) else one
        match rule.memory:
            case MemorySpace.HBM:
                nt: ly.Tensor = ly.HbmTensor(
                    name=t.name, scalar=t.scalar, chip=t.chip, element=t.element
                )
            case MemorySpace.DM:
                nt = ly.DmTensor(
                    name=t.name,
                    scalar=t.scalar,
                    chip=t.chip,
                    cluster=cl,
                    slice=sl,
                    element=t.element,
                )
            case MemorySpace.TRF:
                nt = ly.TrfTensor(
                    name=t.name,
                    scalar=t.scalar,
                    chip=t.chip,
                    cluster=cl,
                    slice=sl,
                    lane=ln,
                    element=t.element,
                )
            case MemorySpace.VRF:
                nt = ly.VrfTensor(
                    name=t.name,
                    scalar=t.scalar,
                    chip=t.chip,
                    cluster=cl,
                    slice=sl,
                    element=t.element,
                )
            case _:
                return Err(Violation("Residency", f"unsupported memory {rule.memory}"))
        if (bad := check_capacity(nt, "Residency", target)) is not None:
            return Err(bad)
        out.append(nt)
    if not found:
        return Err(Violation("Residency", f"unknown tensor {rule.tensor!r}"))
    return Ok(ir.model_copy(update={"tensors": tuple(out)}))
