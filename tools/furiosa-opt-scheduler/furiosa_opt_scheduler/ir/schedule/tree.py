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
from .layout import SwitchConfig, Tensor, rewrite_tile
from .method import DirectMethod, Dma, ExecMethod, TdmaMethod  # fmt: skip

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
            if cnt is not None and cnt in extents:
                return extents[cnt]
            return extents.get(ax, extents.get(cnt or ax_cnt.get(ax) or "", default))

        def walk(
            body: tuple[Step, ...], factor: int, enc: tuple[tuple[str, str], ...],
            dom: PyMapping[str, tuple[int, int | None, frozenset[int]]], flags: tuple[bool, bool],
        ) -> None:  # fmt: skip
            in_loop, in_outer = flags
            for step in body:
                match step:
                    case Run():
                        axes = {ax for ax, _ in step.axes}
                        divs = (
                            act for ax, v in reversed(enc)
                            if ax not in axes and (d := dom.get(v)) is not None
                            and d[1] is None and (act := d[0] - len(d[2])) > 1
                        )  # fmt: skip
                        eff = factor if step.operands else reduce(lambda a, b: a // b, divs, factor)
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
                            nxt = (*enc, (step.axis, step.var)) if t is not None else enc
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
                                        r1 = factor - f1
                                        td = {**dom, var: (tr, slot, exc)}
                                        ed = {**dom, var: (tr, None, exc | {slot})}
                                if f1:
                                    walk(step.then_body, f1, enc, td, flags)
                                if r1 and step.else_body:
                                    walk(step.else_body, r1, enc, ed, flags)
                            case tm.CountLe(axis=ax, count=cnt):
                                arm = (
                                    step.then_body if guard.holds(resolve_ext(ax, cnt, 0))
                                    else step.else_body
                                )  # fmt: skip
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
        if (eff := self.exec_method or derived) and self.op.split("<", 1)[0] == "Contract":
            sm.to_contract_method(eff)
        return self

    @property
    def method(self) -> ExecMethod:
        if eff := self.exec_method or sm.resolve_method(self.tu, self.dma, self.switch):
            return eff
        io = self.role in (tm.OpRole.LOAD, tm.OpRole.STORE)
        return TdmaMethod() if io else DirectMethod(tu=Tu.MAIN)

    def all_outputs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.output, *self.outputs)))

    def format_op(self, tile: int | None, base_tile: int | None = None) -> str:
        op = rewrite_tile(self.op, tile, base_tile) if tile else self.op
        if "<" in op or not self.type_args:
            return op
        args = (rewrite_tile(a, tile, base_tile) if tile else a for a in self.type_args)
        return f"{op}<{', '.join(args)}>"

    def format_ctor(self, tile: int | None, base_tile: int | None = None) -> str:
        op = rewrite_tile(self.op, tile, base_tile) if tile else self.op
        if "<" in op:
            return f"{op.split('<', 1)[0]}::<{op.split('<', 1)[1]}::new()"
        args = [rewrite_tile(a, tile, base_tile) if tile else a for a in self.type_args]
        return f"{op}::<{', '.join(args)}>::new()" if args else f"{op}::new()"

    def lhs_names(self) -> tuple[str, ...]:
        if self.call in ("write_at", "write2_at") and self.operands:
            return ()
        outs = self.outputs
        if len(outs) <= 1:
            return (nm,) if (nm := outs[0] if outs else self.bind) else ()
        o0, o1 = outs[0], outs[1]
        is_sc = len(outs) == 2 and any(
            o0.endswith(x) and o1 == f"{o0.removesuffix(x)}_scales{x}"
            for x in ("", "_init", "_next", "_last")
        )
        return (o0,) if is_sc else outs

    def format_lhs(self) -> str:
        lhs = self.lhs_names()
        return lhs[0] if len(lhs) == 1 else f"({', '.join(lhs)})"

    def format_args(self) -> str:
        mv = frozenset(self.move_operands)
        ops = tuple(o.name if o.name in mv else f"&{o.name}" for o in self.operands)
        ps = (*ops, f'Leaf::<"{self.leaf}">') if self.leaf is not None else ops
        return "()" if not ps else ps[0] if len(ps) == 1 else f"({', '.join(ps)})"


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
