"""5-axis orthogonal `Rewrite` ADT definitions, `Violation`, and space-axis residency helpers."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ...machine import Machine
from ...result import Err, Ok, Result
from ..mapping import Broadcast
from ..work import MemorySpace
from . import layout as ly
from .format import strip_pipeline_suffix
from .lower import dm_to_hbm, hbm_to_dm
from .method import ExecMethod
from .terms import BranchReason
from .tree import Branch, Each, Run, ScheduleIr, Step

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
    index: int | None = None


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
    outer: int | None = None


@dataclass(frozen=True, slots=True)
class Interchange:
    outer: str
    inner: str


@dataclass(frozen=True, slots=True)
class Elide:
    axis: str
    index: int | None = None


@dataclass(frozen=True, slots=True)
class Residency:
    tensor: str
    memory: MemorySpace
    layout: ly.Tensor | None = None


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
    consumers: tuple[str, ...] = ()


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
    store: str | None = None


@dataclass(frozen=True, slots=True)
class ModuloShift:
    bind: str
    offset: int
    axis: str = ""
    shifts: tuple[tuple[str, int], ...] = ()
    require_exit: bool = False


@dataclass(frozen=True, slots=True)
class PingPong:
    bind: str
    slots: int = 2
    axis: str = ""
    binds: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CaseSplit:
    axis: str
    threshold: int
    reason: BranchReason


Rewrite = (
    Tile | SplitAxis | Fission | Fuse | SubTile | Interchange | Elide | Residency | SliceFactor
    | HbmLayout | Route | InsertTransfer | RemoveTransfer | Reorder | Hoist | ModuloShift
    | PingPong | CaseSplit
)  # fmt: skip


def check_capacity(
    tensor: ly.Tensor,
    rule_name: str,
    target: Machine | None,
    bounds: PyMapping[str, int] | None = None,
) -> Violation | None:
    """Checks hardware memory capacity invariants for `tensor` on `target`."""
    if target is None:
        return None
    sram = target.chip.cluster.pe.sram
    if isinstance(tensor, ly.TrfTensor) and tensor.slice_size(bounds) > sram.trf:
        return Violation(rule_name, f"{tensor.name} TRF {tensor.slice_size(bounds)} > {sram.trf}")
    if isinstance(tensor, ly.VrfTensor) and tensor.slice_size(bounds) > sram.vrf_usable:
        return Violation(
            rule_name, f"{tensor.name} VRF {tensor.slice_size(bounds)} > {sram.vrf_usable}"
        )
    if isinstance(tensor, ly.DmTensor) and (
        tensor.slice_size(bounds) > sram.dm or tensor.per_chip_size(bounds) > target.chip.dm
    ):
        return Violation(rule_name, f"{tensor.name} DM exceeds chip capacity")
    return None


def residency(
    ir: ScheduleIr, rule: Residency, target: Machine | None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[ScheduleIr, Violation]:  # fmt: skip
    """Rewrites residency/layout of one named tensor in `ir.tensors`, checking hardware limits."""
    one, found, changed, out = Broadcast(size=1), False, False, list[ly.Tensor]()
    for t in ir.tensors:
        if t.name != rule.tensor:
            out.append(t)
            continue
        if isinstance(t, ly.DpeTensor):
            return Err(Violation("Residency", f"cannot relocate DpeTensor {rule.tensor!r}"))
        found = True
        if rule.layout is not None:
            nt: ly.Tensor = rule.layout.model_copy(update={"name": t.name})
        else:
            has_cs = isinstance(t, ly.DmTensor | ly.TrfTensor | ly.VrfTensor)
            cl, sl = (t.cluster, t.slice) if has_cs else (one, one)
            ln = t.lane if isinstance(t, ly.TrfTensor) else one
            match rule.memory:
                case MemorySpace.HBM:
                    nt = (
                        dm_to_hbm(t) if isinstance(t, ly.DmTensor)
                        else t if isinstance(t, ly.HbmTensor) else ly.HbmTensor(
                            name=t.name, scalar=t.scalar, chip=t.chip, element=t.element
                        )
                    )  # fmt: skip
                case MemorySpace.DM:
                    nt = hbm_to_dm(t) if isinstance(t, ly.HbmTensor) else ly.DmTensor(
                        name=t.name, scalar=t.scalar, chip=t.chip,
                        cluster=cl, slice=sl, element=t.element,
                    )  # fmt: skip
                case MemorySpace.TRF:
                    nt = ly.TrfTensor(
                        name=t.name, scalar=t.scalar, chip=t.chip,
                        cluster=cl, slice=sl, lane=ln, element=t.element,
                    )  # fmt: skip
                case MemorySpace.VRF:
                    nt = ly.VrfTensor(
                        name=t.name, scalar=t.scalar, chip=t.chip,
                        cluster=cl, slice=sl, element=t.element,
                    )  # fmt: skip
                case _:
                    return Err(Violation("Residency", f"unsupported memory {rule.memory}"))
        if (bad := check_capacity(nt, "Residency", target, bounds)) is not None:
            return Err(bad)
        changed = changed or nt != t
        out.append(nt)
    if not found:
        return Err(Violation("Residency", f"unknown tensor {rule.tensor!r}"))

    def mark_synth(steps: tuple[Step, ...]) -> tuple[Step, ...]:
        return tuple(
            s.model_copy(update={"synthesized_dst": True})
            if isinstance(s, Run) and strip_pipeline_suffix(s.output) == rule.tensor
            else s.model_copy(update={"body": mark_synth(s.body)}) if isinstance(s, Each)
            else s.model_copy(update={
                "then_body": mark_synth(s.then_body), "else_body": mark_synth(s.else_body),
            }) if isinstance(s, Branch) else s for s in steps
        )  # fmt: skip

    return Ok(ir.model_copy(
        update={"tensors": tuple(out), "body": mark_synth(ir.body) if changed else ir.body}
    ))  # fmt: skip
