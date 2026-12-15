"""Strict `ScheduleIr` AST schema mirroring Rust `forward::<Quote>`."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping as PyMapping
from enum import StrEnum
from functools import reduce
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple

from pydantic import AfterValidator, Field, model_validator

from ..schema import STRICT, StrictModel
from ..work import ComputeUnit
from . import method as sm
from .layout import SwitchConfig, Tensor, rewrite_tile
from .method import (
    ClusterSwapMethod,
    DirectMethod,
    Dma,
    ExecMethod,
    HbmMulticastMethod,
    PdmaMethod,
    SwitchMethod,
    TdmaMethod,
)
from .terms import (
    Access,
    At,
    BranchReason,
    CapacityReason,
    CrossoverReason,
    Index,
    Operand,
    Position,
)

__all__ = [
    "STRICT", "Access", "At", "AxisBinding", "Branch", "BranchReason", "CapacityReason",
    "ClusterSwapMethod", "CountDecl", "CrossoverReason", "DirectMethod", "Dma", "Each",
    "ExecMethod", "HbmMulticastMethod", "Index", "IteratorKind", "OpRole", "Operand", "PdmaMethod",
    "Position", "Run", "ScheduleIr", "Step", "StrictModel", "SwitchConfig", "SwitchMethod",
    "TdmaMethod", "Tu",
]  # fmt: skip


class ScheduleIr(StrictModel):
    """Strict consumer schema for `forward::<Quote>` JSON; leaves expand from `VisaIr`."""

    family: str
    chips: int = Field(ge=1)
    counts: tuple[CountDecl, ...]
    tensors: tuple[Tensor, ...]
    body: tuple[Step, ...]

    if TYPE_CHECKING:

        def __init__(
            self, *, family: str, chips: int,
            counts: tuple[CountDecl | tuple[str, str, int | None], ...],
            tensors: tuple[Tensor, ...], body: tuple[Step, ...],
        ) -> None: ...  # fmt: skip

    def trip_counts(self, extents: PyMapping[str, int]) -> dict[str, int]:
        """Computes effective execution counts per step name and binding at `extents`."""

        def tiled(steps: tuple[Step, ...]) -> int:
            return sum(
                int(s.tile is not None) + tiled(s.body) if isinstance(s, Each)
                else max(tiled(s.then_body), tiled(s.else_body)) if isinstance(s, Branch) else 0
                for s in steps
            )  # fmt: skip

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
                        t = step.tile
                        trips = (ext + t - 1) // t if t and t > 0 else ext
                        trips = max(0, trips + step.trip_offset)
                        if trips <= 0:
                            return Counter()
                        nxt = (*enc, (step.axis, trips)) if t is not None else enc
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
    call: str | None = None
    type_args: tuple[str, ...] = ()
    leaf: str | None = None
    move_operands: tuple[str, ...] = ()
    axes: tuple[AxisEntry, ...] = ()
    tu: Tu | None = None
    dma: Dma | None = None
    switch: SwitchConfig | None = None
    exec_method: ExecMethod | None = None

    @model_validator(mode="after")
    def validate_method(self) -> Run:
        derived = sm.resolve_method(self.tu, self.dma, self.switch)
        if self.exec_method is not None and derived is not None and derived != self.exec_method:
            raise ValueError(f"conflicting Run exec_method {self.exec_method} vs wire fields")
        return self

    @property
    def method(self) -> ExecMethod:
        if self.exec_method is not None:
            return self.exec_method
        if (derived := sm.resolve_method(self.tu, self.dma, self.switch)) is not None:
            return derived
        is_io = self.role in (OpRole.LOAD, OpRole.STORE)
        return TdmaMethod() if is_io else DirectMethod(tu=Tu.MAIN)

    def all_outputs(self) -> tuple[str, ...]:
        """Returns all unique output tensor names produced by this invocation."""
        return tuple(dict.fromkeys((self.output, *self.outputs)))

    def format_op(self, tile: int | None, base_tile: int | None = None) -> str:
        op = rewrite_tile(self.op, tile, base_tile) if tile else self.op
        if "<" in op or not self.type_args:
            return op
        args = [rewrite_tile(a, tile, base_tile) if tile else a for a in self.type_args]
        return f"{op}<{', '.join(args)}>"

    def format_ctor(self, tile: int | None, base_tile: int | None = None) -> str:
        op = rewrite_tile(self.op, tile, base_tile) if tile else self.op
        if "<" in op:
            head, tail = op.split("<", 1)
            return f"{head}::<{tail}::new()"
        if not self.type_args:
            return f"{op}::new()"
        args = [rewrite_tile(a, tile, base_tile) if tile else a for a in self.type_args]
        return f"{op}::<{', '.join(args)}>::new()"

    def format_lhs(self) -> str:
        outs = self.outputs
        if len(outs) <= 1:
            return outs[0] if outs else self.bind
        if len(outs) == 2:
            b, s = outs
            if s == f"{b}_scales" or any(
                b.endswith(x) and s == f"{b.removesuffix(x)}_scales{x}"
                for x in ("_init", "_next", "_last")
            ):
                return b
        return f"({', '.join(outs)})"

    def format_args(self) -> str:
        moves = frozenset(self.move_operands)
        ops = tuple(o.name if o.name in moves else f"&{o.name}" for o in self.operands)
        parts = (*ops, f'Leaf::<"{self.leaf}">') if self.leaf is not None else ops
        return "()" if not parts else parts[0] if len(parts) == 1 else f"({', '.join(parts)})"


class Each(StrictModel):
    """One `each` loop over an axis and optional tile size."""

    kind: Literal["Each"] = "Each"
    axis: str
    tile: Annotated[int, Field(ge=1)] | None
    count: str
    var: str
    carry: str
    body: tuple[Step, ...]
    bind: str | None = None
    init: str | None = None
    result: str | None = None
    trip_offset: Annotated[int, Field(le=0)] = 0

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

UNIT_CARRY = "()"
Tu = ComputeUnit

for model in (ScheduleIr, Run, Each, Branch, Operand):
    model.model_rebuild()
