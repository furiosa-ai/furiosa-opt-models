"""Canonical Rust `forward<S: Sequencer>` printer (dual of `forward::<Quote>`)."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..mapping import Broadcast
from ..mapping import render as render_mapping
from .layout import DmTensor, HbmTensor, SpmTensor, rewrite_tile
from .tree import Branch, Each, Position, Run, ScheduleIr, Step

__all__ = ["Printer", "render"]

StateTensor = HbmTensor | DmTensor | SpmTensor
SKIP_TOKENS = frozenset(
    {"_", "Default::default", "Default::default()", "Carry::zero", "Carry::zero()"}
)


@dataclass(frozen=True, slots=True)
class Printer:
    """Stateless Rust emitter rendering a `ScheduleIr` into `forward<S: Sequencer>` source."""

    schedule: ScheduleIr
    count_names: PyMapping[str, str]
    hbm_inputs: tuple[HbmTensor, ...]
    state_inputs: tuple[DmTensor | SpmTensor, ...]
    has_leaf: bool = False

    @staticmethod
    def unpack(text: str | None) -> tuple[str, ...]:
        cleaned = (text or "").translate(str.maketrans("(),", "   "))
        return tuple(tok for tok in cleaned.split() if tok not in SKIP_TOKENS)

    @staticmethod
    def scan(
        steps: tuple[Step, ...], bound: frozenset[str] = frozenset()
    ) -> tuple[frozenset[str], frozenset[str], bool]:
        cur, defs, free, leaf = set(bound), set[str](), set[str](), False
        for s in steps:
            if isinstance(s, Run):
                free.update(o.name for o in s.operands if o.name not in cur | SKIP_TOKENS)
                defined = (s.bind, *s.all_outputs())
                cur.update(defined)
                defs.update(defined)
                leaf = leaf or s.leaf is not None
            elif isinstance(s, Each):
                raw_init = s.init if s.init is not None else s.carry
                free.update(tok for tok in Printer.unpack(raw_init) if tok not in cur)
                c_toks, b_toks = Printer.unpack(s.carry), Printer.unpack(s.bind)
                d, f, lf = Printer.scan(s.body, frozenset(cur) | frozenset(c_toks))
                cur.update(b_toks)
                defs |= d | set(c_toks) | set(b_toks)
                free, leaf = free | f, leaf or lf
            else:
                dt, ft, lft = Printer.scan(s.then_body, frozenset(cur))
                de, fe, lfe = Printer.scan(s.else_body, frozenset(cur))
                defs, free, leaf = defs | dt | de, free | ft | fe, leaf or lft or lfe
        return frozenset(defs), frozenset(free), leaf

    @classmethod
    def of(cls, schedule: ScheduleIr) -> Printer:
        counts = {k: d.name for d in schedule.counts for k in (d.axis, d.name)}
        defs, free, leaf = cls.scan(schedule.body)
        all_hbm = tuple(t for t in schedule.tensors if isinstance(t, HbmTensor))
        ext_hbm = tuple(t for t in all_hbm if t.name in free or t.name not in defs)
        hbm_in = ext_hbm or ((all_hbm[0],) if all_hbm else ())
        state_in = tuple(
            t for t in schedule.tensors if isinstance(t, DmTensor | SpmTensor) and t.name in free
        )
        return cls(schedule, counts, hbm_in, state_in, leaf)

    @staticmethod
    def indent(lines: Iterable[str]) -> tuple[str, ...]:
        return tuple(f"    {line}" for line in lines)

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
                inner = Printer.counter((*s.then_body, *s.else_body), axis)
                if inner is not None:
                    return inner
        return Printer.counter(steps, None) if axis is not None else None

    def alias(self, idx: int, tensor: StateTensor) -> str:
        pascal = "".join(p.capitalize() for p in tensor.name.split("_") if p) or "State"
        if isinstance(tensor, HbmTensor):
            return "OutputHbm" if idx == 0 else f"{pascal}Hbm"
        return f"{pascal}{'Dm' if isinstance(tensor, DmTensor) else 'Spm'}"

    def run(self, step: Run, scope: str, tile: int | None) -> tuple[str, ...]:
        pos, lhs = self.positions(step.position), step.format_lhs()
        if step.call == "load":
            raw_d = step.type_args[0] if step.type_args else "_"
            dst = rewrite_tile(raw_d, tile) if tile and step.type_args else raw_d
            return (f'let {lhs} = {scope}.load::<"{step.leaf}", _, {dst}, _>({pos});',)
        if step.call is not None:
            moves = frozenset(step.move_operands)
            ops = [o.name if o.name in moves else f"&{o.name}" for o in step.operands]
            if step.call == "apply":
                j = ", ".join(ops)
                return (f'let {lhs} = {scope}.apply::<"{step.leaf}", _, _, _, _>({pos}, {j});',)
            if step.call in ("write_at", "write2_at") and step.operands:
                wops = ", ".join((f"&mut {step.operands[0].name}", *ops[1:]))
                return (f"{scope}.{step.call}({pos}, {step.format_ctor(tile)}, {wops});",)
            tail = f", {', '.join(ops)}" if ops else ""
            return (f"let {lhs} = {scope}.{step.call}({pos}, {step.format_ctor(tile)}{tail});",)
        op_ty, args = step.format_op(tile), step.format_args()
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
            if sub else step.count
        )  # fmt: skip
        tail = (step.result,) if step.result is not None else ()
        head = f"{prefix}{scope}.each::<{axis_ty}, _, _>({cnt}, {init}, "
        return (
            f"{head}|{inner}, {step.var}, {step.carry}| {{",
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
        inp = carry if self.hbm_inputs else "()"
        then_l = self.block(step.then_body, "then_scope", tile, inp, is_tail)
        else_l = self.block(step.else_body, "else_scope", tile, inp, is_tail)
        head = (f"{cnt},", f"{step.threshold},", f"{step.reason.format_rust()},", f"{inp},")
        arms = (
            f"|then_scope, {inp}| {{", *self.indent(then_l), "},",
            f"|else_scope, {inp}| {{", *self.indent(else_l), "},",
        )  # fmt: skip
        return (f"{scope}.branch(", *self.indent((*head, *arms)), f"){'' if is_tail else ';'}")

    def block(
        self, steps: tuple[Step, ...], scope: str, tile: int | None, carry: str, emit_ret: bool
    ) -> tuple[str, ...]:
        sub_tiles = self.tiles(steps) if tile is None else ()
        inf = sub_tiles[0] if len(sub_tiles) == 1 else tile
        body: list[str] = []
        for idx, it in enumerate(steps):
            if isinstance(it, Run):
                body.extend(self.run(it, scope, inf))
            elif isinstance(it, Each):
                inner, eff = f"{it.axis.lower()}_scope", it.tile if it.tile else tile
                sub = self.block(it.body, inner, eff, it.carry, False)
                body.extend(self.each(it, scope, sub))
            else:
                body.extend(self.branch(it, scope, tile, carry, emit_ret and idx == len(steps) - 1))
        last = steps[-1] if steps else None
        if emit_ret and isinstance(last, Each | Run) and last.bind is not None:
            raw = last.outputs[0] if isinstance(last, Run) and last.outputs else last.bind
            return (*body, raw.lstrip(" (").split(",", 1)[0].strip().rstrip(")"))
        return tuple(body)

    def mappings(self) -> tuple[str, ...]:
        decls: list[str] = []
        for i, t in enumerate((*self.hbm_inputs, *self.state_inputs)):
            ch = (
                "Chip"
                if isinstance(t.chip, Broadcast) and t.chip.size == 1
                else render_mapping(t.chip)
            )
            al, sc, el = self.alias(i, t), t.scalar.value, render_mapping(t.element)
            if isinstance(t, HbmTensor):
                decls.append(f"pub type {al} = HbmTensor<{sc}, {ch}, {el}>;")
            else:
                k = "DmTensor" if isinstance(t, DmTensor) else "SpmTensor"
                cl = render_mapping(t.cluster)
                mid = render_mapping(t.slice if isinstance(t, DmTensor) else t.pe)
                decls.append(f"pub type {al} = {k}<{sc}, {ch}, {cl}, {mid}, {el}>;")
        hdr = ("use super::layout::*;", "use furiosa_opt_std::prelude::*;")
        return ("pub mod mapping {", *self.indent((*hdr, *decls)), "}", "") if decls else ()

    def emit(self) -> str:
        """Renders the full Rust module for `self.schedule`."""
        leaf = self.schedule.family.rsplit("::", 1)[-1]
        hbm0 = self.hbm_inputs[0] if self.hbm_inputs else None
        seq = "Sequencer<Model = Model>" if self.has_leaf else "Sequencer"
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
            else (f"pub fn forward<S: {seq}>(", *self.indent(f"{p}," for p in params), f"){ret} {{")
        )
        carry = hbm0.name if hbm0 is not None else "input"
        body = self.block(self.schedule.body, "scope", None, carry, hbm0 is not None)
        lines = (
            "// @generated by furiosa-opt-scheduler", f"use super::{leaf}_ops::prelude::*;", "",
            *self.mappings(), *sig, *self.indent(body), "}",
        )  # fmt: skip
        return "\n".join(lines) + "\n"


def render(schedule: ScheduleIr) -> str:
    """Renders `schedule` as compiling Rust `forward<S: Sequencer>` source."""
    return Printer.of(schedule).emit()
