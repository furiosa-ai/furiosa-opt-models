"""4-method `Sequencer` Rust unquoter for canonical v1 Typed SSA `SsaSchedule`."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from . import ssa
from .format import render_tensor_type, tensor_alias
from .ssa import SsaSchedule, SsaStep, SsaTensor, ValId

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
        return cls(schedule, tuple(axes), axis_range, val_name, val_alias, frozenset(produced))

    def pack(self, items: tuple[str, ...]) -> str:
        return "()" if not items else items[0] if len(items) == 1 else f"({', '.join(items)})"

    def pack_vals(self, vals: tuple[ValId, ...]) -> str:
        return self.pack(tuple(self.val_name[v] for v in vals))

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

    def init_expr(self, vid: ValId) -> str:
        return (
            self.val_name[vid] if vid in self.produced
            else f"s.empty::<mapping::{self.val_alias[vid]}>()"
        )  # fmt: skip

    @staticmethod
    def val_uses(steps: tuple[SsaStep, ...]) -> dict[ValId, int]:
        counts: dict[ValId, int] = {}
        for st in steps:
            match st:
                case ssa.OpStep():
                    for a in st.args:
                        if isinstance(a, ssa.TensorRef):
                            counts[a.val] = counts.get(a.val, 0) + 1
                case ssa.FoldStep():
                    for c in st.carries:
                        counts[c.init] = counts.get(c.init, 0) + 1
                    for k, v in SsaPrinter.val_uses(st.body).items():
                        counts[k] = counts.get(k, 0) + v
                case ssa.BranchStep():
                    for v in st.inputs:
                        counts[v] = counts.get(v, 0) + 1
                    for k, v in SsaPrinter.val_uses((*st.then_body, *st.else_body)).items():
                        counts[k] = counts.get(k, 0) + v
        return counts

    def emit_op(self, step: ssa.OpStep, move_map: PyMapping[ValId, ValId]) -> str:
        if step.op == "Empty" and len(step.outs) == 1:
            vid = step.outs[0]
            return f"let {self.val_name[vid]} = s.empty::<mapping::{self.val_alias[vid]}>();"
        const_vals = tuple(v for _, v in step.const_args)
        dst_vals = tuple(f"mapping::{self.val_alias[v]}" for v in step.outs)
        dst_ty = () if not dst_vals else (self.pack(dst_vals),)
        ctor = f"{step.op}::<{', '.join((*const_vals, *dst_ty, step.method.format_rust()))}>::new()"
        args = tuple(
            self.format_index(a.index) if isinstance(a, ssa.IndexRef)
            else (
                self.val_name[a.val]
                if a.val in move_map and move_map[a.val] in step.outs
                else f"&{self.val_name[a.val]}"
            )
            for a in step.args
        )  # fmt: skip
        call = f"s.op({ctor}, {self.pack(args)});"
        return f"let {self.pack_vals(step.outs)} = {call}" if step.outs else call

    def emit_steps(
        self, steps: tuple[SsaStep, ...], move_map: PyMapping[ValId, ValId] | None = None
    ) -> tuple[str, ...]:
        moves = move_map or {}
        lines: list[str] = []
        for st in steps:
            match st:
                case ssa.OpStep():
                    lines.append(self.emit_op(st, moves))
                case ssa.FoldStep():
                    ax_ty = f"Tile<{st.axis}, {st.tile}>" if st.tile is not None else st.axis
                    rng, cs = self.format_range(st), st.carries
                    init_s = self.pack(tuple(self.init_expr(c.init) for c in cs))
                    param_s = self.pack_vals(tuple(c.param for c in cs)) if cs else "_"
                    prefix = f"let {self.pack_vals(tuple(c.out for c in cs))} = " if cs else ""
                    uses = self.val_uses(st.body)
                    inner_moves = {c.param: c.result for c in cs if uses.get(c.param, 0) == 1}
                    body = self.emit_steps(st.body, inner_moves)
                    tail = (self.pack_vals(tuple(c.result for c in cs)),) if cs else ()
                    hd = f"{prefix}s.fold::<{ax_ty}>({rng}, {init_s}, |s, {st.var}, {param_s}| {{"
                    lines.extend((hd, *self.indent((*body, *tail)), "});"))
                case ssa.BranchStep():
                    rng, inp_s, ms = self.axis_range[st.axis], self.pack_vals(st.inputs), st.merges
                    arm_p = inp_s if st.inputs else "_"
                    prefix = f"let {self.pack_vals(tuple(m.out for m in ms))} = " if ms else ""
                    then_b = self.emit_steps(st.then_body, moves)
                    else_b = self.emit_steps(st.else_body, moves)
                    then_t = (self.pack_vals(tuple(m.then_val for m in ms)),) if ms else ()
                    else_t = (self.pack_vals(tuple(m.else_val for m in ms)),) if ms else ()
                    lines.append(f"{prefix}s.branch::<{st.axis}>(")
                    lines.extend(self.indent((
                        f"{rng},", f"{st.threshold},", f"{inp_s},",
                        f"|s, {arm_p}| {{", *self.indent((*then_b, *then_t)), "},",
                        f"|s, {arm_p}| {{", *self.indent((*else_b, *else_t)), "},",
                    )))  # fmt: skip
                    lines.append(");")
        return tuple(lines)

    def emit(self) -> str:
        """Unquotes `self.schedule` into standalone 4-method `Sequencer` Rust source."""
        decls = tuple(
            f"pub type {self.val_alias[v]} = {self.render_ssa_tensor(t)};"
            for v, t in sorted(self.schedule.tensors.items())
        )
        m_body = self.indent(("use furiosa_opt_std::prelude::*;", *decls))
        mod_lines = ("pub mod mapping {", *m_body, "}", "") if decls else ()
        in_p = tuple(
            f"{self.val_name[v]}: Handle<S, mapping::{self.val_alias[v]}>"
            for v in self.schedule.inputs
        )
        params = ("s: &mut S", *(f"{self.axis_range[a]}: Range<{a}>" for a in self.axes), *in_p)
        out_tys = tuple(f"Handle<S, mapping::{self.val_alias[v]}>" for v in self.schedule.outputs)
        ret = f" -> {self.pack(out_tys)}" if out_tys else ""
        p_l = self.indent(f"{p}," for p in params)
        sig = (
            (f"pub fn forward<S: Sequencer>({', '.join(params)}){ret} {{",)
            if len(params) <= 2
            else ("pub fn forward<S: Sequencer>(", *p_l, f"){ret} {{")
        )
        body = self.emit_steps(self.schedule.body)
        tail = (self.pack_vals(self.schedule.outputs),) if self.schedule.outputs else ()
        lines = (
            "// @generated by furiosa-opt-scheduler", "", *mod_lines, *sig,
            *self.indent((*body, *tail)), "}",
        )  # fmt: skip
        return "\n".join(lines) + "\n"


def unquote_ssa(schedule: SsaSchedule) -> str:
    """Unquotes canonical v1 `SsaSchedule` into 4-method `Sequencer` Rust source."""
    return SsaPrinter.of(schedule).emit()
