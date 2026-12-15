"""Strict `ScheduleIr` AST schema mirroring Rust `forward::<Quote>`."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping as PyMapping
from enum import StrEnum
from functools import reduce
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple

from pydantic import AfterValidator, Field

from ..schema import STRICT, StrictModel
from ..work import ComputeUnit, MemorySpace
from .layout import SwitchConfig, Tensor, rewrite_tile

__all__ = [
    "STRICT", "Access", "At", "AxisBinding", "Branch", "BranchReason",
    "CapacityReason", "CountDecl", "CrossoverReason", "Dma", "Each", "Index",
    "IteratorKind", "OpRole", "Operand", "Position", "Run", "ScheduleIr",
    "Step", "StrictModel", "SwitchConfig", "Tu",
]  # fmt: skip


class ScheduleIr(StrictModel):
    """Strict consumer schema for `forward::<Quote>` JSON; leaves expand from `VisaIr`."""

    family: str
    chips: int
    counts: tuple[CountDecl, ...]
    tensors: tuple[Tensor, ...]
    body: tuple[Step, ...]

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            family: str,
            chips: int,
            counts: tuple[CountDecl | tuple[str, str, int | None], ...],
            tensors: tuple[Tensor, ...],
            body: tuple[Step, ...],
        ) -> None: ...

    def trip_counts(self, extents: PyMapping[str, int]) -> dict[str, int]:
        """Computes effective execution counts per step name and binding at `extents`."""

        def tiled(steps: tuple[Step, ...]) -> int:
            return sum(
                int(s.tile is not None) + tiled(s.body)
                if isinstance(s, Each)
                else max(tiled(s.then_body), tiled(s.else_body))
                if isinstance(s, Branch)
                else 0
                for s in steps
            )

        solo = next(iter(extents.values())) if tiled(self.body) == 1 and len(extents) == 1 else 1
        cb = {k: max(1, b) for ax, nm, b in self.counts if b is not None for k in (ax, nm)}

        def walk(
            body: tuple[Step, ...], factor: int, enc: tuple[tuple[str, int], ...]
        ) -> Counter[str]:
            def one(step: Step) -> Counter[str]:
                match step:
                    case Run():
                        axes = {ax for ax, _ in step.axes}
                        divs = (t for ax, t in reversed(enc) if ax not in axes and t > 1)
                        eff = factor if step.operands else reduce(lambda a, b: a // b, divs, factor)
                        keys = (step.named,) if step.bind == step.named else (step.named, step.bind)
                        return Counter(dict.fromkeys(keys, eff))
                    case Each():
                        fb = cb.get(step.axis, cb.get(step.count, solo)) if step.tile else 1
                        ext = extents.get(step.axis, extents.get(step.count, fb))
                        tile = step.tile
                        trips = (ext + tile - 1) // tile if tile and tile > 0 else ext
                        if trips <= 0:
                            return Counter()
                        nxt = (*enc, (step.axis, trips)) if tile is not None else enc
                        return walk(step.body, factor * trips, nxt)
                    case Branch():
                        take = extents.get(step.axis, 0) <= step.threshold
                        return walk(step.then_body if take else step.else_body, factor, enc)

            return sum((one(step) for step in body), Counter[str]())

        return dict(walk(self.body, 1, ()))


class CountDecl(NamedTuple):
    axis: str
    name: str
    bound: int | None = None


class IteratorKind(StrEnum):
    PARALLEL, REDUCTION = "Parallel", "Reduction"


class AxisBinding(NamedTuple):
    axis: str
    kind: IteratorKind


AxisEntry = Annotated[AxisBinding | tuple[str, IteratorKind], AfterValidator(AxisBinding._make)]


class OpRole(StrEnum):
    COMPUTE, LOAD, STORE, STAGE = "Compute", "Load", "Store", "Stage"


class Run(StrictModel):
    """One atomic leaf invocation keyed by `load::Named::NAME`; commands come from `VisaIr`."""

    kind: Literal["Run"] = "Run"
    bind: str
    op: str
    named: str
    position: tuple[Position, ...]
    operands: tuple[Operand, ...]
    output: str
    outputs: tuple[str, ...] = ()
    role: OpRole = OpRole.COMPUTE
    type_args: tuple[str, ...] = ()
    leaf: str | None = None
    move_operands: tuple[str, ...] = ()
    axes: tuple[AxisEntry, ...] = ()
    tu: Tu | None = None
    dma: Dma | None = None
    switch: SwitchConfig | None = None

    def all_outputs(self) -> tuple[str, ...]:
        """Returns all unique output tensor names produced by this invocation."""
        return tuple(dict.fromkeys((self.output, *self.outputs)))

    def format_op(self, tile: int | None, base_tile: int | None = None) -> str:
        op = rewrite_tile(self.op, tile, base_tile) if tile else self.op
        if "<" in op or not self.type_args:
            return op
        args = [rewrite_tile(a, tile, base_tile) if tile else a for a in self.type_args]
        return f"{op}<{', '.join(args)}>"

    def format_args(self) -> str:
        moves = frozenset(self.move_operands)
        ops = tuple(o.name if o.name in moves else f"&{o.name}" for o in self.operands)
        parts = (*ops, f'Leaf::<"{self.leaf}">') if self.leaf is not None else ops
        return "()" if not parts else parts[0] if len(parts) == 1 else f"({', '.join(parts)})"


class Each(StrictModel):
    """One `each` loop over an axis and optional tile size."""

    kind: Literal["Each"] = "Each"
    axis: str
    tile: int | None
    count: str
    var: str
    carry: str
    body: tuple[Step, ...]
    bind: str | None = None
    init: str | None = None
    result: str | None = None

    @property
    def has_carry(self) -> bool:
        return self.carry != UNIT_CARRY

    @property
    def has_init_carry(self) -> bool:
        return self.has_carry and (self.init is None or self.init != UNIT_CARRY)


class Branch(StrictModel):
    """Hardware-derived runtime regime branch inside one bucket-free function."""

    kind: Literal["Branch"] = "Branch"
    axis: str
    threshold: int
    reason: BranchReason
    then_body: tuple[Step, ...]
    else_body: tuple[Step, ...]


Step = Run | Each | Branch


class Index(StrictModel):
    kind: Literal["Index"] = "Index"
    var: str
    shift: int = 0

    def format_rust(self) -> str:
        if self.shift == 0:
            return self.var
        return f"{self.var} {'+' if self.shift > 0 else '-'} Shift::<{abs(self.shift)}>"


class At(StrictModel):
    kind: Literal["At"] = "At"
    step: int

    def format_rust(self) -> str:
        return "First" if self.step == 0 else "Last" if self.step == -1 else f"At::<{self.step}>"


Position = Index | At


class Operand(StrictModel):
    name: str
    access: Access = Field(default_factory=lambda: Access.AFFINE)


class CapacityReason(StrictModel):
    kind: Literal["Capacity"] = "Capacity"
    resource: MemorySpace
    limit: int

    def format_rust(self) -> str:
        return f'BranchReason::Capacity {{ resource: "{self.resource}", limit: {self.limit} }}'


class CrossoverReason(StrictModel):
    kind: Literal["Crossover"] = "Crossover"
    low_label: str
    high_label: str

    def format_rust(self) -> str:
        lo, hi = self.low_label, self.high_label
        return f'BranchReason::Crossover {{ low_label: "{lo}", high_label: "{hi}" }}'


BranchReason = CapacityReason | CrossoverReason


class Access(StrEnum):
    AFFINE, INDIRECT = "Affine", "Indirect"


UNIT_CARRY = "()"
Tu = ComputeUnit


class Dma(StrEnum):
    TENSOR, PCIE = "Tensor", "Pcie"


for model in (ScheduleIr, Run, Each, Branch, Operand):
    model.model_rebuild()
