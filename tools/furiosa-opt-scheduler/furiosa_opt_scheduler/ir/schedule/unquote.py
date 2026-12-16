"""Canonical Rust `forward<S: Sequencer>` unquoter (dual of `forward::<Quote>`)."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field

from . import format as fmt
from . import terms as tm
from .layout import DmTensor, HbmTensor, SpmTensor, Tensor
from .terms import BlockCtx
from .tree import Branch, Each, Run, ScheduleIr, Step

__all__ = ["BlockCtx", "Printer", "unquote"]

StateTensor = HbmTensor | DmTensor | SpmTensor
SynthDecl = tuple[str, Tensor, Tensor | None, int | None]
SKIP_TOKENS = frozenset(
    {"_", "Default::default", "Default::default()", "Carry::zero", "Carry::zero()"}
)


@dataclass(frozen=True, slots=True)
class Printer:
    """Stateless Rust emitter unquoting a `ScheduleIr` into `forward<S: Sequencer>` source."""

    schedule: ScheduleIr
    count_names: PyMapping[str, str]
    hbm_inputs: tuple[HbmTensor, ...]
    state_inputs: tuple[DmTensor | SpmTensor, ...]
    has_leaf: bool = False
    tensors: PyMapping[str, Tensor] = field(default_factory=dict[str, Tensor])
    synth_decls: tuple[SynthDecl, ...] = ()
    synth_aliases: PyMapping[str, str] = field(default_factory=dict[str, str])

    @staticmethod
    def unpack(text: str | None) -> tuple[str, ...]:
        cleaned = (text or "").translate(str.maketrans("(),", "   "))
        return tuple(tok for tok in cleaned.split() if tok not in SKIP_TOKENS)

    @staticmethod
    def loop_var(step: Each) -> str:
        raw = step.axis.lower()
        return f"{raw}_s" if raw == step.var or raw in Printer.unpack(step.carry) else raw

    @staticmethod
    def scan(
        steps: tuple[Step, ...], bound: frozenset[str] = frozenset()
    ) -> tuple[frozenset[str], frozenset[str], bool]:
        cur, defs, free, leaf = set(bound), set[str](), set[str](), False
        for s in steps:
            if isinstance(s, Run):
                free.update(o.name for o in s.operands if o.name not in cur | SKIP_TOKENS)
                defined = (*s.lhs_names(), *s.all_outputs()) if s.lhs_names() else ()
                cur.update(defined)
                defs.update(defined)
                leaf = leaf or s.leaf is not None
            elif isinstance(s, Each):
                raw_init = s.init if s.init is not None else s.carry
                free.update(tok for tok in Printer.unpack(raw_init) if tok not in cur)
                c_toks, b_toks = Printer.unpack(s.carry), Printer.unpack(s.bind)
                d, f, lf = Printer.scan(s.body, frozenset(cur) | frozenset(c_toks))
                body_bound = cur | set(c_toks) | d
                free.update(tok for tok in Printer.unpack(s.result) if tok not in body_bound)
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
        sk = fmt.synthesized_keys(schedule.body)
        all_hbm = tuple(t for t in schedule.tensors if isinstance(t, HbmTensor))
        ext_hbm = tuple(t for t in all_hbm if t.name in free or t.name not in defs)
        orig_hbm = tuple(t for t in all_hbm if t.name not in sk)
        hbm_in = ext_hbm or orig_hbm[:1]
        s_in = tuple(
            t for t in schedule.tensors if isinstance(t, DmTensor | SpmTensor) and t.name in free
        )
        tmap = {t.name: t for t in schedule.tensors}
        res = {
            t.name: fmt.tensor_alias(t.name, t, i == 0 and isinstance(t, HbmTensor))
            for i, t in enumerate((*hbm_in, *s_in))
        }
        s_decls, s_al = fmt.collect_synthesized(schedule.body, tmap, res)
        return cls(schedule, counts, hbm_in, s_in, leaf, tmap, s_decls, s_al)

    @staticmethod
    def indent(lines: Iterable[str]) -> tuple[str, ...]:
        return tuple(f"    {line}" for line in lines)

    @staticmethod
    def counter(steps: tuple[Step, ...], axis: str | None = None) -> str | None:
        for s in steps:
            if isinstance(s, Each):
                if (axis is not None and s.axis == axis) or (axis is None and s.tile is not None):
                    return s.count
                if (inner := Printer.counter(s.body, axis)) is not None:
                    return inner
            elif isinstance(s, Branch) and (
                inner := Printer.counter((*s.then_body, *s.else_body), axis)
            ):
                return inner
        return Printer.counter(steps, None) if axis is not None else None

    def run(self, step: Run, ctx: BlockCtx, tile: int | None) -> tuple[str, ...]:
        scope, lhs = ctx.scope, step.format_lhs()
        pos = tm.format_positions(step.position, ctx.drained)
        if step.call == "load":
            dst = fmt.format_typed_load(step, tile, self.synth_aliases, self.tensors)
            return (f'let {lhs} = {scope}.load::<"{step.leaf}", _, {dst}, _>({pos});',)
        if step.call is not None:
            moves = frozenset(step.move_operands)
            ops = [o.name if o.name in moves else f"&{o.name}" for o in step.operands]
            if step.call == "apply":
                j = ", ".join(ops)
                return (f'let {lhs} = {scope}.apply::<"{step.leaf}", _, _, _, _>({pos}, {j});',)
            ctor = fmt.format_typed_ctor(step, tile, self.synth_aliases, self.tensors)
            if step.call in ("write_at", "write2_at") and step.operands:
                wops = ", ".join((f"&mut {step.operands[0].name}", *ops[1:]))
                return (f"{scope}.{step.call}({pos}, {ctor}, {wops});",)
            tail = f", {', '.join(ops)}" if ops else ""
            return (f"let {lhs} = {scope}.{step.call}({pos}, {ctor}{tail});",)
        op_ty = fmt.format_typed_op(step, tile, self.synth_aliases, self.tensors)
        return (f"let {lhs} = {scope}.run::<{op_ty}, _, _>({pos}, {step.format_args()});",)

    def each(self, step: Each, scope: str, body: tuple[str, ...]) -> tuple[str, ...]:
        prefix = f"let {step.bind} = " if step.bind is not None else ""
        axis_ty = f"Tile<{step.axis}, {step.tile}>" if step.tile is not None else step.axis
        inner, raw = self.loop_var(step), step.init if step.init is not None else step.carry
        init = raw.replace("Default::default()", "Carry::zero()") or "Carry::zero()"
        cnt = tm.format_count_sub(step.count, -step.trip_offset * (step.tile or 1))
        tail = (step.result,) if step.result is not None else ()
        hd = (
            f"{prefix}{scope}.each::<{axis_ty}, _, _>({cnt}, {init}, "
            f"|{inner}, {step.var}, {step.carry}| {{"
        )
        return (hd, *self.indent((*body, *tail)), "});")

    def branch(self, step: Branch, ctx: BlockCtx) -> tuple[str, ...]:
        if step.then_body == step.else_body:
            return self.block(step.then_body, ctx)
        inp, rsn = (ctx.carry if self.hbm_inputs else "()"), f"{step.reason.format_rust()},"
        match step.effective_guard:
            case tm.IndexEq(var=var, slot=slot):
                head, fn = (f"{var},", f"{slot},", rsn, f"{inp},"), "branch_slot"
            case tm.CountLe(axis=ax, threshold=th, tile=g_tile, trip_offset=g_off, count=g_cnt):
                if th < 0 or (raw_th := th - g_off) < 0:
                    return self.block(step.else_body, ctx)
                cnt = (
                    g_cnt or self.count_names.get(ax) or self.counter(step.then_body, ax)
                    or self.counter(step.else_body, ax) or ax
                )  # fmt: skip
                head, fn = (f"{cnt},", f"{raw_th * (g_tile or 1)},", rsn, f"{inp},"), "branch"
        then_l = self.block(
            step.then_body, BlockCtx("then_branch", ctx.tile, inp, ctx.emit_ret, ctx.drained)
        )
        else_l = self.block(
            step.else_body, BlockCtx("else_branch", ctx.tile, inp, ctx.emit_ret, ctx.drained)
        )
        if [s.replace("then_branch", ctx.scope) for s in then_l] == [
            s.replace("else_branch", ctx.scope) for s in else_l
        ]:
            return self.block(step.then_body, ctx)
        arms = (
            f"|then_branch, {inp}| {{", *self.indent(then_l), "},",
            f"|else_branch, {inp}| {{", *self.indent(else_l), "},",
        )  # fmt: skip
        return (
            f"{ctx.scope}.{fn}(", *self.indent((*head, *arms)), f"){'' if ctx.emit_ret else ';'}",
        )  # fmt: skip

    def block(self, steps: tuple[Step, ...], ctx: BlockCtx) -> tuple[str, ...]:
        sub_tiles = fmt.collect_tiles(steps) if ctx.tile is None else ()
        inf = sub_tiles[0] if len(sub_tiles) == 1 else ctx.tile
        body, drained = list[str](), ctx.drained
        for idx, it in enumerate(steps):
            if isinstance(it, Run):
                body.extend(self.run(it, BlockCtx(ctx.scope, inf, ctx.carry, False, drained), inf))
            elif isinstance(it, Each):
                inner, eff = self.loop_var(it), it.tile if it.tile else ctx.tile
                sub_b = self.block(it.body, BlockCtx(inner, eff, it.carry, False, drained))
                body.extend(self.each(it, ctx.scope, sub_b))
                is_last = bool(it.bind and "_last" in it.bind)
                drained = tm.update_drained(
                    drained, (it.axis, it.count, it.tile or 1), it.trip_offset < 0, is_last
                )
            else:
                tail = ctx.emit_ret and idx == len(steps) - 1
                br_ctx = BlockCtx(ctx.scope, ctx.tile, ctx.carry, tail, drained)
                body.extend(self.branch(it, br_ctx))
        last = steps[-1] if steps else None
        if ctx.emit_ret and isinstance(last, Each | Run) and last.bind is not None:
            raw = last.outputs[0] if isinstance(last, Run) and last.outputs else last.bind
            return (*body, raw.lstrip(" (").split(",", 1)[0].strip().rstrip(")"))
        return tuple(body)

    def mappings(self) -> tuple[str, ...]:
        decls = [
            f"pub type {fmt.tensor_alias(t.name, t, i == 0 and isinstance(t, HbmTensor))} = "
            f"{fmt.render_tensor_type(t, chip_alias=True)};"
            for i, t in enumerate((*self.hbm_inputs, *self.state_inputs))
        ] + [
            f"pub type {a} = {fmt.render_tensor_type(t, s, w)};" for a, t, s, w in self.synth_decls
        ]
        hdr = ("use super::layout::*;", "use furiosa_opt_std::prelude::*;")
        return ("pub mod mapping {", *self.indent((*hdr, *decls)), "}", "") if decls else ()

    def emit(self) -> str:
        """Unquotes `self.schedule` into the full Rust module source."""
        leaf, hbm0 = self.schedule.family.rsplit("::", 1)[-1], next(iter(self.hbm_inputs), None)
        seq = "Sequencer<Model = Model>" if self.has_leaf else "Sequencer"
        tensors = (*self.hbm_inputs, *self.state_inputs)
        params = (
            "scope: &mut S",
            *(f"{d.name}: ValidCount<{d.axis}>" for d in self.schedule.counts),
            *(
                f"{t.name}: S::Handle<mapping::"
                f"{fmt.tensor_alias(t.name, t, i == 0 and isinstance(t, HbmTensor))}>"
                for i, t in enumerate(tensors)
            ),
        )
        ret = " -> S::Handle<mapping::OutputHbm>" if hbm0 is not None else ""
        sig = (
            (f"pub fn forward<S: {seq}>({', '.join(params)}){ret} {{",)
            if len(params) <= 2
            else (f"pub fn forward<S: {seq}>(", *self.indent(f"{p}," for p in params), f"){ret} {{")
        )
        carry = hbm0.name if hbm0 else "input"
        body = self.block(self.schedule.body, BlockCtx("scope", None, carry, hbm0 is not None))
        hdr = ("// @generated by furiosa-opt-scheduler", f"use super::{leaf}_ops::prelude::*;", "")
        return "\n".join((*hdr, *self.mappings(), *sig, *self.indent(body), "}")) + "\n"


def unquote(schedule: ScheduleIr) -> str:
    """Unquotes `schedule` as compiling Rust `forward<S: Sequencer>` source."""
    return Printer.of(schedule).emit()
