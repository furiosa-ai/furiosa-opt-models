"""4-method `Sequencer` Rust unquoter for canonical v1 Typed SSA `SsaSchedule`."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from . import ssa
from .format import render_tensor_type, tensor_alias
from .ssa import SsaSchedule, SsaStep, SsaTensor, ValId
from .ssa_types import InputTyping, fold_moves, is_moved_arg, op_type_args, pack_items

__all__ = ["SsaPrinter", "unquote_ssa"]


@dataclass(frozen=True, slots=True)
class SsaPrinter:
    """Stateless Rust emitter unquoting a v1 `SsaSchedule` onto the 4-method `Sequencer`."""

    schedule: SsaSchedule
    axes: tuple[str, ...]
    axis_range: PyMapping[str, str]
    val_name: PyMapping[ValId, str]
    val_alias: PyMapping[ValId, str]
    produced: frozenset[ValId]
    typing: InputTyping

    @staticmethod
    def indent(lines: Iterable[str]) -> tuple[str, ...]:
        return tuple(f"    {line}" for line in lines)

    @staticmethod
    def range_name(axis: str) -> str:
        low = axis.lower()
        return low if low.endswith("s") else f"{low}s"

    @staticmethod
    def render_ssa_tensor(tensor: SsaTensor) -> str:
        if isinstance(tensor, ssa.ScaledTensor):
            return render_tensor_type(tensor.data, tensor.scale)
        return render_tensor_type(tensor)

    @staticmethod
    def alias_for(tensor: SsaTensor) -> str:
        if isinstance(tensor, ssa.ScaledTensor):
            pascal = "".join(p.capitalize() for p in tensor.name.split("_") if p) or "Scaled"
            return pascal if pascal.endswith("Scaled") else f"{pascal}Scaled"
        return tensor_alias(tensor.name, tensor)

    @classmethod
    def of(cls, schedule: SsaSchedule) -> SsaPrinter:
        axes, produced = list[str](), set(schedule.inputs)

        def note_axis(ax: str) -> None:
            if ax not in axes:
                axes.append(ax)

        def scan(steps: tuple[SsaStep, ...]) -> None:
            for st in steps:
                match st:
                    case ssa.OpStep():
                        for arg in st.args:
                            if isinstance(arg, ssa.IndexRef) and isinstance(
                                arg.index, ssa.Start | ssa.End
                            ):
                                note_axis(arg.index.axis)
                        produced.update(st.outs)
                    case ssa.FoldStep():
                        note_axis(st.axis)
                        for b in (st.start, st.end):
                            if isinstance(b, ssa.Start | ssa.End):
                                note_axis(b.axis)
                        produced.update(v for c in st.carries for v in (c.param, c.out))
                        scan(st.body)
                    case ssa.BranchStep():
                        note_axis(st.axis)
                        produced.update(m.out for m in st.merges)
                        scan((*st.then_body, *st.else_body))

        scan(schedule.body)
        axis_range = {ax: cls.range_name(ax) for ax in axes}
        used_vars, used_aliases = set[str](), set[str]()
        val_name, val_alias = dict[ValId, str](), dict[ValId, str]()
        for vid, tensor in sorted(schedule.tensors.items()):
            vn = tensor.name if tensor.name not in used_vars else f"{tensor.name}_{vid}"
            used_vars.add(vn)
            val_name[vid] = vn
            al = cls.alias_for(tensor)
            while al in used_aliases:
                al = f"{al}{vid}"
            used_aliases.add(al)
            val_alias[vid] = al
        prod = frozenset(produced)
        typing = InputTyping.of(schedule, val_alias, prod)
        return cls(schedule, tuple(axes), axis_range, val_name, val_alias, prod, typing)

    def pack_vals(self, vals: tuple[ValId, ...]) -> str:
        return pack_items(tuple(self.val_name[v] for v in vals))

    def format_index(self, idx: ssa.LoopIndex) -> str:
        match idx:
            case ssa.Start(axis=ax, off=off):
                base = f"{self.axis_range[ax]}.start"
            case ssa.End(axis=ax, off=off):
                base = f"{self.axis_range[ax]}.end"
            case ssa.Loop(var=var, off=off):
                base = var
        return base if off == 0 else (f"{base} + {off}" if off > 0 else f"{base} - {-off}")

    def format_range(self, step: ssa.FoldStep) -> str:
        if (
            isinstance(step.start, ssa.Start) and isinstance(step.end, ssa.End)
            and step.start.axis == step.axis and step.end.axis == step.axis
            and step.start.off == 0 and step.end.off == 0
        ):  # fmt: skip
            return self.axis_range[step.axis]
        return f"{self.format_index(step.start)}..{self.format_index(step.end)}"

    def emit_op(self, step: ssa.OpStep, move_map: PyMapping[ValId, ValId]) -> str:
        if step.op == "Empty" and len(step.outs) == 1:
            vid = step.outs[0]
            return f"let {self.val_name[vid]} = s.empty::<mapping::{self.val_alias[vid]}>();"
        targs = op_type_args(step, self.typing.val_type)
        ctor = f"{step.op}::<{', '.join(targs)}>::new()" if targs else f"{step.op}::new()"
        args = tuple(
            self.format_index(a.index) if isinstance(a, ssa.IndexRef)
            else (
                self.val_name[a.val]
                if is_moved_arg(step, idx, a.val, move_map)
                else f"&{self.val_name[a.val]}"
            )
            for idx, a in enumerate(step.args)
        )  # fmt: skip
        call = f"s.op({ctor}, {pack_items(args)});"
        return f"let {self.pack_vals(step.outs)} = {call}" if step.outs else call

    def emit_steps(
        self, steps: tuple[SsaStep, ...], move_map: PyMapping[ValId, ValId] | None = None
    ) -> tuple[str, ...]:
        moves, emitted_empty = move_map or {}, set[ValId]()
        lines: list[str] = []
        for st in steps:
            match st:
                case ssa.OpStep():
                    for a in st.args:
                        if (
                            isinstance(a, ssa.TensorRef)
                            and a.val not in self.produced | emitted_empty
                        ):
                            emitted_empty.add(a.val)
                            vn, al = self.val_name[a.val], self.val_alias[a.val]
                            lines.append(f"let {vn} = s.empty::<mapping::{al}>();")
                    lines.append(self.emit_op(st, moves))
                case ssa.FoldStep():
                    ax_ty = f"Tile<{st.axis}, {st.tile}>" if st.tile is not None else st.axis
                    rng, cs = self.format_range(st), st.carries
                    for c in cs:
                        if c.init not in self.produced:
                            al = self.val_alias[c.init]
                            lines.append(
                                f"let {self.val_name[c.init]} = s.empty::<mapping::{al}>();"
                            )
                    init_s = self.pack_vals(tuple(c.init for c in cs))
                    param_s = self.pack_vals(tuple(c.param for c in cs)) if cs else "_"
                    prefix = f"let {self.pack_vals(tuple(c.out for c in cs))} = " if cs else ""
                    body = self.emit_steps(st.body, fold_moves(st))
                    tail = (self.pack_vals(tuple(c.result for c in cs)),) if cs else ()
                    hd = (
                        f"{prefix}s.fold::<{ax_ty}, _>({rng}, {init_s}, |s, {st.var}, {param_s}| {{"
                    )
                    lines.extend((hd, *self.indent((*body, *tail)), "});"))
                case ssa.BranchStep():
                    rng, inp_s, ms = self.axis_range[st.axis], self.pack_vals(st.inputs), st.merges
                    arm_p = inp_s if st.inputs else "_"
                    prefix = f"let {self.pack_vals(tuple(m.out for m in ms))} = " if ms else ""
                    then_b = self.emit_steps(st.then_body, moves)
                    else_b = self.emit_steps(st.else_body, moves)
                    then_t = (self.pack_vals(tuple(m.then_val for m in ms)),) if ms else ()
                    else_t = (self.pack_vals(tuple(m.else_val for m in ms)),) if ms else ()
                    lines.append(f"{prefix}s.branch::<{st.axis}, _>(")
                    lines.extend(self.indent((
                        f"{rng},", f"{st.threshold},", f"{inp_s},",
                        f"|s, {arm_p}| {{", *self.indent((*then_b, *then_t)), "},",
                        f"|s, {arm_p}| {{", *self.indent((*else_b, *else_t)), "},",
                    )))  # fmt: skip
                    lines.append(");")
        return tuple(lines)

    def emit(self) -> str:
        """Unquotes `self.schedule` into standalone 4-method `Sequencer` Rust source."""
        leaf = self.schedule.family.rsplit("::", 1)[-1]
        allow = (
            "#![allow(unused_imports, unused_variables, "
            "clippy::too_many_arguments, clippy::type_complexity)]"
        )
        hdr = (
            "// @generated by furiosa-opt-scheduler",
            allow,
            "",
            f"use crate::models::{leaf}::*;",
            "use crate::ops::prelude::*;",
            "use crate::schedule::prelude::*;",
            "use furiosa_opt_std::prelude::*;",
            "use crate::ops::prelude::ClusterSwap;",
            "",
        )
        decls = tuple(
            f"pub type {self.val_alias[v]} = {self.render_ssa_tensor(t)};"
            for v, t in sorted(self.schedule.tensors.items())
        )
        syn_axes = sorted(
            {
                (sym, sz) for t in self.schedule.tensors.values()
                for sym, sz in t.axis_sizes().items() if sz > 0 and sym.endswith(f"_{sz}")
            }
        )  # fmt: skip
        ax_lines = (
            (f"axes![{', '.join(f'{sym} = {sz}' for sym, sz in syn_axes)}];", "")
            if syn_axes else ()
        )  # fmt: skip
        m_body = self.indent(("use super::*;", *decls))
        mod_lines = (*ax_lines, "pub mod mapping {", *m_body, "}", "") if decls else ax_lines
        generics = ", ".join(("S: Sequencer", *self.typing.type_params))
        in_p = tuple(
            f"{self.val_name[v]}: Handle<S, {self.typing.val_type[v]}>"
            for v in self.schedule.inputs
        )
        params = ("s: &mut S", *(f"{self.axis_range[a]}: Range<{a}>" for a in self.axes), *in_p)
        out_tys = tuple(f"Handle<S, {self.typing.val_type[v]}>" for v in self.schedule.outputs)
        ret = f" -> {pack_items(out_tys)}" if out_tys else ""
        bounds = (*self.typing.param_bounds, *self.typing.op_bounds)
        where_l = ("where", *self.indent(f"{b}," for b in bounds), "{") if bounds else ("{",)
        if len(params) <= 2 and not bounds:
            sig = (f"pub fn forward<{generics}>({', '.join(params)}){ret} {{",)
        else:
            p_l = self.indent(f"{p}," for p in params)
            sig = (f"pub fn forward<{generics}>(", *p_l, f"){ret}", *where_l)
        body = self.emit_steps(self.schedule.body)
        tail = (self.pack_vals(self.schedule.outputs),) if self.schedule.outputs else ()
        return "\n".join((*hdr, *mod_lines, *sig, *self.indent((*body, *tail)), "}")) + "\n"


def unquote_ssa(schedule: SsaSchedule) -> str:
    """Unquotes canonical v1 `SsaSchedule` into 4-method `Sequencer` Rust source."""
    return SsaPrinter.of(schedule).emit()
