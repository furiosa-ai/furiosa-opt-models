"""Canonical Rust `forward<S: Sequencer>` printer (dual of `forward::<Quote>`)."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..mapping import Broadcast, Mapping, Pair, Symbol
from ..mapping import render as render_mapping
from .layout import DmTensor, HbmTensor, SpmTensor
from .tree import Branch, Each, Position, Run, ScheduleIr, Step

__all__ = ["Printer", "render"]

StateTensor = HbmTensor | DmTensor | SpmTensor


@dataclass(frozen=True, slots=True)
class Printer:
    """Stateless Rust emitter rendering a `ScheduleIr` into `forward<S: Sequencer>` source."""

    schedule: ScheduleIr
    count_names: PyMapping[str, str]
    hbm_inputs: tuple[HbmTensor, ...]
    state_inputs: tuple[DmTensor | SpmTensor, ...]

    @property
    def has_hbm(self) -> bool:
        return bool(self.hbm_inputs)

    @staticmethod
    def scan(steps: tuple[Step, ...]) -> tuple[frozenset[str], frozenset[str]]:
        prod, refs = set[str](), set[str]()
        for s in steps:
            if isinstance(s, Run):
                prod.update((s.bind, *s.all_outputs()))
                refs.update(o.name for o in s.operands)
            elif isinstance(s, Each):
                if s.bind is not None:
                    prod.add(s.bind)
                if s.init:
                    refs.update(s.init.translate(str.maketrans("(),", "   ")).split())
                p, r = Printer.scan(s.body)
                prod, refs = prod | p, refs | r
            else:
                p, r = Printer.scan((*s.then_body, *s.else_body))
                prod, refs = prod | p, refs | r
        return frozenset(prod), frozenset(refs)

    @classmethod
    def of(cls, schedule: ScheduleIr) -> Printer:
        counts = {k: d.name for d in schedule.counts for k in (d.axis, d.name)}
        prod, refs = cls.scan(schedule.body)
        all_hbm = tuple(t for t in schedule.tensors if isinstance(t, HbmTensor))
        ext_hbm = tuple(t for t in all_hbm if t.name not in prod)
        hbm_in = ext_hbm if ext_hbm else ((all_hbm[0],) if all_hbm else ())
        state_in = tuple(
            t for t in schedule.tensors
            if isinstance(t, DmTensor | SpmTensor) and t.name not in prod and t.name in refs
        )  # fmt: skip
        return cls(schedule, counts, hbm_in, state_in)

    @staticmethod
    def indent(lines: Iterable[str], spaces: int = 4) -> tuple[str, ...]:
        pad = " " * spaces
        return tuple(f"{pad}{line}" for line in lines)

    @staticmethod
    def positions(coords: tuple[Position, ...]) -> str:
        if not coords:
            return "(First,)"
        parts = ", ".join(p.format_rust() for p in coords)
        return f"({parts},)" if len(coords) == 1 else f"({parts})"

    @staticmethod
    def tiles(steps: tuple[Step, ...]) -> tuple[int, ...]:
        found = tuple(
            t for s in steps for t in (
                ((s.tile,) if s.tile is not None else Printer.tiles(s.body))
                if isinstance(s, Each)
                else (*Printer.tiles(s.then_body), *Printer.tiles(s.else_body))
                if isinstance(s, Branch) else ()
            )
        )  # fmt: skip
        return tuple(dict.fromkeys(found))

    @staticmethod
    def counter(steps: tuple[Step, ...], axis: str | None = None) -> str | None:
        for s in steps:
            if isinstance(s, Each):
                if (axis is not None and s.axis == axis) or (axis is None and s.tile is not None):
                    return s.count
                if (inner := Printer.counter(s.body, axis)) is not None:
                    return inner
            elif isinstance(s, Branch):
                if (inner := Printer.counter((*s.then_body, *s.else_body), axis)) is not None:
                    return inner
        return Printer.counter(steps, None) if axis is not None else None

    @staticmethod
    def symbol(node: Mapping) -> str | None:
        if isinstance(node, Symbol):
            return node.symbol
        return Printer.symbol(node.left) if isinstance(node, Pair) else None

    @staticmethod
    def chip(node: Mapping) -> str:
        return "Chip" if isinstance(node, Broadcast) and node.size == 1 else render_mapping(node)

    def alias(self, idx: int, tensor: StateTensor) -> str:
        pascal = "".join(part.capitalize() for part in tensor.name.split("_") if part) or "State"
        if isinstance(tensor, HbmTensor):
            return "OutputHbm" if idx == 0 else f"{pascal}Hbm"
        return f"{pascal}{'Dm' if isinstance(tensor, DmTensor) else 'Spm'}"

    def run(self, step: Run, scope: str, tile: int | None) -> tuple[str, ...]:
        pos, op_ty, args = self.positions(step.position), step.format_op(tile), step.format_args()
        lhs = (
            step.outputs[0]
            if len(step.outputs) == 1
            else f"({', '.join(step.outputs)})" if step.outputs else step.bind
        )  # fmt: skip
        return (f"let {lhs} = {scope}.run::<{op_ty}, _, _>({pos}, {args});",)

    def each(self, step: Each, scope: str, body: tuple[str, ...]) -> tuple[str, ...]:
        prefix = f"let {step.bind} = " if step.bind is not None else ""
        axis_ty = f"Tile<{step.axis}, {step.tile}>" if step.tile is not None else step.axis
        inner = f"{step.axis.lower()}_scope"
        raw = step.init if step.init is not None else step.carry
        init = raw.replace("Default::default()", "Carry::zero()") or "Carry::zero()"
        sub = -step.trip_offset * (step.tile or 1)
        cnt = (
            f"ValidCount::new({step.count}.get().saturating_sub({sub}), {step.count}.name())"
            if sub
            else step.count
        )
        tail = (step.result,) if step.result is not None else ()
        return (
            f"{prefix}{scope}.each::<{axis_ty}, _, _>({cnt}, {init}, "
            f"|{inner}, {step.var}, {step.carry}| {{",
            *self.indent((*body, *tail)),
            "});",
        )

    def branch(
        self, step: Branch, scope: str, tile: int | None, carry: str, is_tail: bool
    ) -> tuple[str, ...]:
        cnt = (
            self.count_names.get(step.axis)
            or self.counter(step.then_body, step.axis)
            or self.counter(step.else_body, step.axis)
            or step.axis
        )
        inp = carry if self.has_hbm else "()"
        then_l = self.block(step.then_body, "then_scope", tile, inp, is_tail)
        else_l = self.block(step.else_body, "else_scope", tile, inp, is_tail)
        head = (f"{cnt},", f"{step.threshold},", f"{step.reason.format_rust()},", f"{inp},")
        arms = (
            f"|then_scope, {inp}| {{", *self.indent(then_l), "},",
            f"|else_scope, {inp}| {{", *self.indent(else_l), "},",
        )  # fmt: skip
        return (f"{scope}.branch(", *self.indent((*head, *arms)), f"){'' if is_tail else ';'}")

    def step(
        self, step: Step, scope: str, tile: int | None, carry: str, is_tail: bool
    ) -> tuple[str, ...]:
        match step:
            case Run():
                return self.run(step, scope, tile)
            case Each():
                inner = f"{step.axis.lower()}_scope"
                eff = step.tile if step.tile is not None else tile
                return self.each(step, scope, self.block(step.body, inner, eff, step.carry, False))
            case Branch():
                return self.branch(step, scope, tile, carry, is_tail)

    def block(
        self, steps: tuple[Step, ...], scope: str, tile: int | None, carry: str, emit_ret: bool
    ) -> tuple[str, ...]:
        sub_tiles = self.tiles(steps) if tile is None else ()
        inferred = sub_tiles[0] if len(sub_tiles) == 1 else tile
        body = tuple(
            line for idx, item in enumerate(steps) for line in self.step(
                item, scope, inferred if isinstance(item, Run) else tile,
                carry, emit_ret and idx == len(steps) - 1,
            )
        )  # fmt: skip
        last = steps[-1] if steps else None
        if emit_ret and isinstance(last, Each | Run) and last.bind is not None:
            raw = last.outputs[0] if isinstance(last, Run) and last.outputs else last.bind
            return (*body, raw.lstrip(" (").split(",", 1)[0].strip().rstrip(")"))
        return body

    def mappings(self) -> tuple[str, ...]:
        decls: list[str] = []
        for i, t in enumerate((*self.hbm_inputs, *self.state_inputs)):
            al, sc, ch = self.alias(i, t), t.scalar.value, self.chip(t.chip)
            el = render_mapping(t.element)
            if isinstance(t, HbmTensor):
                decls.append(f"pub type {al} = HbmTensor<{sc}, {ch}, {el}>;")
            else:
                mid = render_mapping(t.slice if isinstance(t, DmTensor) else t.pe)
                kind = "DmTensor" if isinstance(t, DmTensor) else "SpmTensor"
                cl = render_mapping(t.cluster)
                decls.append(f"pub type {al} = {kind}<{sc}, {ch}, {cl}, {mid}, {el}>;")
        return (
            ("pub mod mapping {", *self.indent(("use super::*;", *decls)), "}", "") if decls else ()
        )

    def emit(self) -> str:
        """Renders the full Rust module for `self.schedule`."""
        leaf = self.schedule.family.rsplit("::", 1)[-1]
        hbm0 = self.hbm_inputs[0] if self.hbm_inputs else None
        row_sym = self.symbol(hbm0.element) if hbm0 is not None else None
        seq = f"Sequencer<{row_sym}>" if row_sym is not None else "Sequencer"
        tensors = (*self.hbm_inputs, *self.state_inputs)
        params = (
            "scope: &mut S",
            *(f"{d.name}: ValidCount<{d.axis}>" for d in self.schedule.counts),
            *(f"{t.name}: S::Handle<mapping::{self.alias(i, t)}>" for i, t in enumerate(tensors)),
        )
        ret = " -> S::Handle<mapping::OutputHbm>" if hbm0 is not None else ""
        sig = (
            (f"pub fn forward<S: {seq}>({', '.join(params)}){ret} {{",)
            if len(params) <= 2
            else (
                f"pub fn forward<S: {seq}>(",
                *self.indent(f"{p}," for p in params),
                f"){ret} {{",
            )
        )
        carry = hbm0.name if hbm0 is not None else "input"
        body = self.block(self.schedule.body, "scope", None, carry, self.has_hbm)
        lines = (
            "// @generated by furiosa-opt-scheduler",
            f"use super::{leaf}_ops::prelude::*;",
            "",
            *self.mappings(),
            *sig,
            *self.indent(body),
            "}",
        )
        return "\n".join(lines) + "\n"


def render(schedule: ScheduleIr) -> str:
    """Renders `schedule` as compiling Rust `forward<S: Sequencer>` source."""
    return Printer.of(schedule).emit()
