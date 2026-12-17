"""Strict `ScheduleIr` AST schema mirroring Rust `forward::<Quote>`."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping as PyMapping
from functools import reduce
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, model_validator

from ..schema import StrictModel
from ..work import ComputeUnit
from . import method as sm
from . import terms as tm
from .layout import SwitchConfig, Tensor
from .method import DirectMethod, Dma, ExecMethod, TdmaMethod  # fmt: skip
from .tile import format_op_str, run_lhs_args

__all__ = ["UNIT_CARRY", "Branch", "Each", "Run", "ScheduleIr", "Step", "Tu"]


class ScheduleIr(StrictModel):
    """Strict consumer schema for `forward::<Quote>` JSON; leaves expand from `VisaIr`."""

    family: str
    chips: int = Field(ge=1)
    counts: tuple[tm.CountDecl, ...]
    tensors: tuple[Tensor, ...]
    body: tuple[Step, ...]

    if TYPE_CHECKING:

        def __init__(
            self, *, family: str, chips: int,
            counts: tuple[tm.CountDecl | tuple[str, str, int | None], ...],
            tensors: tuple[Tensor, ...], body: tuple[Step, ...],
        ) -> None: ...  # fmt: skip

    def trip_counts_split(
        self, extents: PyMapping[str, int], *, single_period: bool = False
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Computes `(outside_outer, inside_outer)` execution counts per step name and binding."""

        def tiled(steps: tuple[Step, ...]) -> int:
            return sum(
                int(s.tile is not None) + tiled(s.body) if isinstance(s, Each)
                else max(tiled(s.then_body), tiled(s.else_body)) if isinstance(s, Branch) else 0
                for s in steps
            )  # fmt: skip

        solo = next(iter(extents.values())) if tiled(self.body) == 1 and len(extents) == 1 else 1
        ax_cnt = {ax: nm for ax, nm, _ in self.counts}
        cb = {k: max(1, b) for ax, nm, b in self.counts if b is not None for k in (ax, nm)}
        out_c, in_c = Counter[str](), Counter[str]()

        def resolve_ext(ax: str, cnt: str | None, default: int) -> int:
            return extents[cnt] if cnt is not None and cnt in extents else extents.get(
                ax, extents.get(cnt or ax_cnt.get(ax) or "", default)
            )  # fmt: skip

        def locs(seq: tuple[Step, ...], carry: str) -> frozenset[str]:
            sp = carry.translate(str.maketrans("(),", "   ")).split()
            return frozenset(k for k in sp if k != "_").union(*(
                (s.bind, *s.all_outputs()) if isinstance(s, Run)
                else locs(s.body, f"{s.carry} {s.bind or ''}") if isinstance(s, Each)
                else locs((*s.then_body, *s.else_body), "") for s in seq
            ))  # fmt: skip

        def walk(
            body: tuple[Step, ...], factor: int, enc: tuple[tuple[str, str, frozenset[str]], ...],
            dom: PyMapping[str, tuple[int, int | None, frozenset[int]]], flags: tuple[bool, bool],
        ) -> None:  # fmt: skip
            in_loop, in_outer = flags
            for step in body:
                match step:
                    case Run():
                        axes = {ax for ax, _ in step.axes}
                        pvars = {p.var for p in step.position if isinstance(p, tm.Index)}
                        ops = tuple(o.name for o in step.operands)
                        divs = (
                            act for ax, v, loc in reversed(enc)
                            if ax not in axes and (d := dom.get(v)) is not None and d[1] is None
                            and (act := d[0] - len(d[2])) > 1 and (not ops or (
                                step.role != tm.OpRole.STORE and v not in pvars
                                and not loc.intersection(ops)
                            ))
                        )  # fmt: skip
                        eff = reduce(lambda a, b: a // b, divs, factor)
                        bucket = in_c if in_outer else out_c
                        for k in dict.fromkeys((step.named, step.bind)):
                            bucket[k] += eff
                    case Each():
                        t = step.tile
                        fb = cb.get(step.count, cb.get(step.axis, solo)) if t else 1
                        ext = resolve_ext(step.axis, step.count, fb)
                        raw = (ext + t - 1) // t if t and t > 0 else ext
                        trips = max(0, raw + step.trip_offset)
                        if single_period and not in_loop and t is None and trips > 0:
                            trips = 1
                        if trips > 0:
                            lc = locs(step.body, step.carry) if t else frozenset[str]()
                            nxt = (*enc, (step.axis, step.var, lc)) if t is not None else enc
                            nd = {**dom, step.var: (trips, None, frozenset[int]())}
                            walk(step.body, factor * trips, nxt, nd, (True, in_outer or t is None))
                    case Branch():
                        match guard := step.effective_guard:
                            case tm.IndexEq(var=var, slot=slot):
                                f1, r1, td, ed = 0, factor, dom, dom
                                if (entry := dom.get(var)) is not None:
                                    tr, pin, exc = entry
                                    if pin is not None:
                                        f1, r1 = (factor, 0) if pin == slot else (0, factor)
                                    elif 0 <= slot < tr and slot not in exc:
                                        f1 = factor // max(1, tr - len(exc))
                                        r1, td = factor - f1, {**dom, var: (tr, slot, exc)}
                                        ed = {**dom, var: (tr, None, exc | {slot})}
                                if f1:
                                    walk(step.then_body, f1, enc, td, flags)
                                if r1 and step.else_body:
                                    walk(step.else_body, r1, enc, ed, flags)
                            case tm.CountLe(axis=ax, count=cnt):
                                ok = guard.holds(resolve_ext(ax, cnt, 0))
                                arm = step.then_body if ok else step.else_body
                                walk(arm, factor, enc, dom, flags)

        walk(self.body, 1, (), {}, (False, False))
        return dict(out_c), dict(in_c)

    def trip_counts(
        self, extents: PyMapping[str, int], *, single_period: bool = False
    ) -> dict[str, int]:
        oc, ic = self.trip_counts_split(extents, single_period=single_period)
        return dict(Counter(oc) + Counter(ic))


class Run(StrictModel):
    """One atomic leaf invocation keyed by `load::Named::NAME`; commands come from `VisaIr`."""

    kind: Literal["Run"] = "Run"
    bind: str
    op: str
    named: str
    position: tuple[tm.Position, ...]
    operands: tuple[tm.Operand, ...]
    output: str
    outputs: tuple[str, ...] = ()
    role: tm.OpRole = tm.OpRole.COMPUTE
    call: str | None = None
    type_args: tuple[str, ...] = ()
    leaf: str | None = None
    move_operands: tuple[str, ...] = ()
    axes: tuple[tm.AxisEntry, ...] = ()
    tu: Tu | None = None
    dma: Dma | None = None
    switch: SwitchConfig | None = None
    exec_method: ExecMethod | None = None
    synthesized_dst: bool = False
    dst_tensor: str | None = None

    @model_validator(mode="after")
    def validate_method(self) -> Run:
        derived = sm.resolve_method(self.tu, self.dma, self.switch)
        if self.exec_method is not None and derived is not None and derived != self.exec_method:
            raise ValueError(f"conflicting Run exec_method {self.exec_method} vs wire fields")
        if (eff := self.exec_method or derived) and self.op_kind is tm.OpKind.CONTRACT:
            sm.to_contract_method(eff)
        return self

    @property
    def op_kind(self) -> tm.OpKind:
        return tm.OpKind.parse(self.op)

    @property
    def method(self) -> ExecMethod:
        if eff := self.exec_method or sm.resolve_method(self.tu, self.dma, self.switch):
            return eff
        is_io = self.role in (tm.OpRole.LOAD, tm.OpRole.STORE)
        return TdmaMethod() if is_io else DirectMethod(tu=Tu.MAIN)

    def all_outputs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.output, *self.outputs)))

    def format_op(
        self, tile: int | None, base_tile: int | None = None, tile_axis: str | None = None
    ) -> str:
        return format_op_str(self.op, self.type_args, tile, base_tile, tile_axis)[0]

    def format_ctor(
        self, tile: int | None, base_tile: int | None = None, tile_axis: str | None = None
    ) -> str:
        return format_op_str(self.op, self.type_args, tile, base_tile, tile_axis)[1]

    def lhs_names(self) -> tuple[str, ...]:
        return run_lhs_args(self)[0]

    def format_lhs(self) -> str:
        lhs = self.lhs_names()
        return lhs[0] if len(lhs) == 1 else f"({', '.join(lhs)})"

    def format_args(self) -> str:
        return run_lhs_args(self)[1]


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
    tile_axis: str | None = None

    @property
    def has_carry(self) -> bool:
        return self.carry != UNIT_CARRY

    @property
    def has_init_carry(self) -> bool:
        return self.has_carry and (self.init is None or self.init != UNIT_CARRY)


class Branch(StrictModel):
    """Hardware-derived runtime regime or slot branch inside one bucket-free function."""

    kind: Literal["Branch"] = "Branch"
    axis: str
    threshold: int = Field(ge=0)
    reason: tm.BranchReason
    then_body: tuple[Step, ...]
    else_body: tuple[Step, ...]
    guard: tm.BranchGuard | None = None

    @property
    def effective_guard(self) -> tm.BranchGuard:
        return self.guard or tm.CountLe(axis=self.axis, threshold=self.threshold)


Step = Run | Each | Branch
UNIT_CARRY = "()"
Tu = ComputeUnit
for model in (ScheduleIr, Run, Each, Branch, tm.Operand):
    model.model_rebuild()
