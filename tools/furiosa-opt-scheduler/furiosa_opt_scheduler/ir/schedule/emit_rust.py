"""Native 4-method `Sequencer` Rust emitter for canonical `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..mapping import render as render_mapping
from . import ir as sc
from .values import render_value_type

__all__ = ["RustEmitter", "emit_rust", "pack_tuple", "render_value_type"]

TYPED_METHOD_OPS = frozenset({"Transfer", "Contract"})


def pack_tuple(items: tuple[str, ...]) -> str:
    """Packs Rust tuple elements (`()`, `a`, or `(a, b)`)."""
    return "()" if not items else items[0] if len(items) == 1 else f"({', '.join(items)})"


@dataclass(frozen=True, slots=True)
class RustEmitter:
    """Stateless emitter lowering canonical `ScheduleIr` to 4-method `Sequencer` Rust."""

    schedule: sc.ScheduleIr
    axes: tuple[str, ...]
    axis_range: PyMapping[str, str]
    tiled_vars: PyMapping[tuple[str, int], str]
    axis_tile_var: PyMapping[str, str]
    val_name: PyMapping[sc.ValId, str]
    val_alias: PyMapping[sc.ValId, str]
    rescaled_axes: PyMapping[tuple[str, int], str]

    @staticmethod
    def indent(lines: Iterable[str]) -> tuple[str, ...]:
        return tuple(f"    {line}" for line in lines)

    @classmethod
    def of(cls, schedule: sc.ScheduleIr) -> RustEmitter:
        axes, tiled_pairs = list[str](), list[tuple[str, int]]()

        def note(ax: str) -> None:
            if ax not in axes:
                axes.append(ax)

        def scan(stmts: tuple[sc.Stmt, ...]) -> None:
            for st in stmts:
                match st:
                    case sc.Op(args=args):
                        for a in args:
                            if isinstance(a, sc.Idx) and isinstance(a.index, sc.Start | sc.End):
                                note(a.index.axis)
                    case sc.Fold(axis=ax, tile=tile, start=start, end=end, body=body):
                        note(ax)
                        if tile is not None and (ax, tile) not in tiled_pairs:
                            tiled_pairs.append((ax, tile))
                        for b in (start, end):
                            if isinstance(b, sc.Start | sc.End):
                                note(b.axis)
                        scan(body)
                    case sc.Branch(axis=ax, then_body=tb, else_body=eb):
                        note(ax)
                        scan(tb)
                        scan(eb)
                    case sc.Empty():
                        pass

        scan(schedule.body)
        axis_range = {a: a.lower() if a.lower().endswith("s") else f"{a.lower()}s" for a in axes}
        tiled_vars: dict[tuple[str, int], str] = {}
        axis_tile_var: dict[str, str] = {}
        for ax, tile in tiled_pairs:
            tname = "tiles" if len(tiled_pairs) == 1 else f"{ax.lower()}_tiles_{tile}"
            tiled_vars[(ax, tile)] = tname
            axis_tile_var.setdefault(ax, tname)
        val_name = {vid: f"v{vid}" for vid in sorted(schedule.values)}
        val_alias = {vid: f"V{vid}{vt.kind}" for vid, vt in sorted(schedule.values.items())}
        sym_sizes: dict[str, set[int]] = {}
        for vt in schedule.values.values():
            if not isinstance(vt, sc.Opaque):
                for sym, sz in vt.axis_sizes().items():
                    sym_sizes.setdefault(sym, set()).add(sz)
        rescaled = {
            (sym, sz): f"{sym}{sz}"
            for sym, szs in sorted(sym_sizes.items())
            if len(szs) > 1
            for sz in sorted(szs)
            if sz != min(szs)
        }
        return cls(
            schedule, tuple(axes), axis_range, tiled_vars, axis_tile_var,
            val_name, val_alias, rescaled,
        )  # fmt: skip

    def pack_vals(self, vals: tuple[sc.ValId, ...]) -> str:
        return pack_tuple(tuple(self.val_name[v] for v in vals))

    def range_expr(self, axis: str, tile: int | None = None) -> str:
        if tile is not None and (axis, tile) in self.tiled_vars:
            return self.tiled_vars[(axis, tile)]
        return self.axis_tile_var.get(axis, self.axis_range[axis])

    def format_index(self, idx: sc.LoopIndex, tile: int | None = None) -> str:
        match idx:
            case sc.Start(axis=ax, off=off):
                base = f"{self.range_expr(ax, tile)}.start"
            case sc.End(axis=ax, off=off):
                base = f"{self.range_expr(ax, tile)}.end"
            case sc.Loop(var=var, off=off):
                base = var
        return base if off == 0 else (f"{base} + {off}" if off > 0 else f"{base} - {-off}")

    def format_fold_range(self, fold: sc.Fold) -> str:
        rng = self.range_expr(fold.axis, fold.tile)
        if (
            isinstance(fold.start, sc.Start) and isinstance(fold.end, sc.End)
            and fold.start.axis == fold.axis and fold.end.axis == fold.axis
            and fold.start.off == 0 and fold.end.off == 0
        ):  # fmt: skip
            return rng
        s_i, e_i = self.format_index(fold.start, fold.tile), self.format_index(fold.end, fold.tile)
        return f"Range {{ start: {s_i}, end: {e_i} }}"

    def infer_op_tile(self, op: sc.Op, axis: str) -> int | None:
        known = {t for ax, t in self.tiled_vars if ax == axis}
        if len(known) <= 1:
            return next(iter(known), None)
        low = axis.lower()
        for vid in (*op.outs, *(a.val for a in op.args if isinstance(a, sc.Val))):
            vt = self.schedule.values.get(vid)
            if vt is None or isinstance(vt, sc.Hbm | sc.Opaque):
                continue
            for sym, sz in vt.axis_sizes().items():
                if sz in known and low in sym.lower():
                    return sz
        return None

    def format_param(self, param: sc.Param, op: sc.Op) -> str:
        match param:
            case sc.AxisParam(axis=sym):
                return sym.symbol
            case sc.MappingParam(mapping=m):
                return render_mapping(m)
            case sc.TensorParam(tensor=t):
                for vid in op.outs:
                    if self.schedule.values[vid] == t:
                        return f"mapping::{self.val_alias[vid]}"
                return render_value_type(t, self.rescaled_axes)
            case sc.IntParam(value=v):
                return str(v)

    def emit_op(self, op: sc.Op) -> str:
        p_args = [self.format_param(p, op) for p in op.params]
        if op.op in TYPED_METHOD_OPS:
            if not any(isinstance(p, sc.TensorParam) for p in op.params) and op.outs:
                p_args.append(pack_tuple(tuple(f"mapping::{self.val_alias[v]}" for v in op.outs)))
            p_args.append(op.method.format_rust())
        ctor = f"{op.op}::<{', '.join(p_args)}>::new()" if p_args else f"{op.op}::new()"
        aliased = frozenset(arg_i for arg_i, _ in op.aliases)
        args = tuple(
            self.format_index(
                a.index,
                self.infer_op_tile(op, a.index.axis)
                if isinstance(a.index, sc.Start | sc.End)
                else None,
            )
            if isinstance(a, sc.Idx)
            else (self.val_name[a.val] if idx in aliased else f"&{self.val_name[a.val]}")
            for idx, a in enumerate(op.args)
        )
        call = f"s.op({ctor}, {pack_tuple(args)});"
        return f"let {self.pack_vals(op.outs)} = {call}" if op.outs else call

    def emit_stmts(self, stmts: tuple[sc.Stmt, ...]) -> tuple[str, ...]:
        lines: list[str] = []
        for st in stmts:
            match st:
                case sc.Empty(out=vid):
                    al = self.val_alias[vid]
                    lines.append(f"let {self.val_name[vid]} = s.empty::<mapping::{al}>();")
                case sc.Op():
                    lines.append(self.emit_op(st))
                case sc.Fold(carries=cs, body=body):
                    rng = self.format_fold_range(st)
                    init_s = self.pack_vals(tuple(c.init for c in cs))
                    param_s = self.pack_vals(tuple(c.param for c in cs)) if cs else "_"
                    prefix = f"let {self.pack_vals(tuple(c.out for c in cs))} = " if cs else ""
                    tail = (self.pack_vals(tuple(c.result for c in cs)),) if cs else ()
                    hd = f"{prefix}s.fold({rng}, {init_s}, |s, {st.var}, {param_s}| {{"
                    lines.extend((hd, *self.indent((*self.emit_stmts(body), *tail)), "});"))
                case sc.Branch(
                    axis=ax, threshold=th, inputs=inps, merges=ms, then_body=tb, else_body=eb
                ):
                    rng, inp_s = self.axis_range[ax], self.pack_vals(inps)
                    arm_p = inp_s if inps else "_"
                    prefix = f"let {self.pack_vals(tuple(m.out for m in ms))} = " if ms else ""
                    t_tail = (self.pack_vals(tuple(m.then_val for m in ms)),) if ms else ()
                    e_tail = (self.pack_vals(tuple(m.else_val for m in ms)),) if ms else ()
                    lines.extend((
                        f"{prefix}s.branch(",
                        *self.indent((
                            f"{rng},", f"{th},", f"{inp_s},",
                            f"|s, {arm_p}| {{", *self.indent((*self.emit_stmts(tb), *t_tail)), "},",
                            f"|s, {arm_p}| {{", *self.indent((*self.emit_stmts(eb), *e_tail)), "},",
                        )),
                        ");",
                    ))  # fmt: skip
        return tuple(lines)

    def emit(self) -> str:
        """Emits standalone 4-method `Sequencer` Rust source from `self.schedule`."""
        hdr = (
            "// @generated by furiosa-opt-scheduler",
            "#![allow(unused_imports, unused_variables, clippy::too_many_arguments)]",
            "", "pub mod mapping {", "    use super::*;",
        )  # fmt: skip
        ax_d = (
            (f"    axes![{', '.join(f'{n} = {s}' for (_, s), n in self.rescaled_axes.items())}];",)
            if self.rescaled_axes
            else ()
        )
        al = tuple(
            f"    pub type {self.val_alias[v]} = {render_value_type(t, self.rescaled_axes)};"
            for v, t in sorted(self.schedule.values.items())
        )
        rp = tuple(f"{self.axis_range[a]}: Range<{a}>" for a in self.axes)
        ip = tuple(
            f"{self.val_name[v]}: Handle<S, mapping::{self.val_alias[v]}>"
            for v in self.schedule.inputs
        )
        rt = tuple(f"Handle<S, mapping::{self.val_alias[v]}>" for v in self.schedule.outputs)
        td = tuple(
            f"let {tv} = {self.axis_range[a]}.tiled::<{t}>();"
            for (a, t), tv in self.tiled_vars.items()
        )
        body = (*td, *self.emit_stmts(self.schedule.body), self.pack_vals(self.schedule.outputs))
        params = ", ".join(("s: &mut S", *rp, *ip))
        sig = f"pub fn forward<S: Sequencer>({params}) -> {pack_tuple(rt)} {{"
        return "\n".join((*hdr, *ax_d, *al, "}", "", sig, *self.indent(body), "}", ""))


def emit_rust(schedule: sc.ScheduleIr) -> str:
    """Emits verbatim 4-method `Sequencer` Rust directly from canonical `ScheduleIr`."""
    return RustEmitter.of(schedule).emit()
