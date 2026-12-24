"""Native 4-method `Sequencer` Rust emitter for canonical `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from . import ir as sc
from .algebra import iter_stmts
from .unquote_types import METHOD_ONLY_OPS, InputTyping, op_rust_name, op_type_args, pack_tuple
from .values import render_value_type

__all__ = ["PRELUDE_IMPORTS", "RustEmitter", "emit_rust", "pack_tuple", "render_value_type"]

PRELUDE_IMPORTS = (
    "crate::ops::prelude::*",
    "crate::schedule::prelude::*",
    "furiosa_opt_std::prelude::*",
    "crate::ops::prelude::ClusterSwap",
)


@dataclass(frozen=True, slots=True)
class RustEmitter:
    """Stateless emitter lowering canonical `ScheduleIr` to 4-method `Sequencer` Rust."""

    schedule: sc.ScheduleIr
    axes: tuple[str, ...]
    static_axes: frozenset[str]
    axis_range: PyMapping[str, str]
    tiled_vars: PyMapping[tuple[str, int], str]
    axis_tile_var: PyMapping[str, str]
    val_name: PyMapping[sc.ValId, str]
    val_alias: PyMapping[sc.ValId, str]
    rescaled_axes: PyMapping[tuple[str, int], str]
    typing: InputTyping
    imports: tuple[str, ...] = ()

    @staticmethod
    def indent(lines: Iterable[str]) -> tuple[str, ...]:
        return tuple(f"    {line}" for line in lines)

    @classmethod
    def of(cls, schedule: sc.ScheduleIr, imports: tuple[str, ...] = ()) -> RustEmitter:
        axes, branch_axes, tiled_pairs = list[str](), list[str](), list[tuple[str, int]]()

        def note(ax: str) -> None:
            if ax not in axes:
                axes.append(ax)

        for st in iter_stmts(schedule.body):
            match st:
                case sc.Op(args=args):
                    for a in args:
                        if isinstance(a, sc.Idx) and isinstance(a.index, sc.Start | sc.End):
                            note(a.index.axis)
                case sc.Fold(axis=ax, tile=tile, start=start, end=end):
                    note(ax)
                    if tile is not None and (ax, tile) not in tiled_pairs:
                        tiled_pairs.append((ax, tile))
                    for b in (start, end):
                        if isinstance(b, sc.Start | sc.End):
                            note(b.axis)
                case sc.Branch(axis=ax):
                    if ax not in branch_axes:
                        branch_axes.append(ax)
                case sc.Empty():
                    pass
        for ax in branch_axes:
            note(ax)
        axis_range = {a: a.lower() if a.lower().endswith("s") else f"{a.lower()}s" for a in axes}
        tiled_vars, axis_tile_var = dict[tuple[str, int], str](), dict[str, str]()
        for ax, tile in tiled_pairs:
            tname = "tiles" if len(tiled_pairs) == 1 else f"{ax.lower()}_tiles_{tile}"
            tiled_vars[(ax, tile)] = tname
            axis_tile_var.setdefault(ax, tname)
        val_name = {vid: f"v{vid}" for vid in sorted(schedule.values)}
        raw_alias = {vid: f"V{vid}{vt.kind}" for vid, vt in sorted(schedule.values.items())}
        sym_sizes: dict[str, set[int]] = {}
        for vt in schedule.values.values():
            if not isinstance(vt, sc.Opaque):
                for sym, sz in vt.axis_sizes().items():
                    sym_sizes.setdefault(sym, set()).add(sz)
        tiled_syms = {f"{ax}Tile" for ax, _ in tiled_pairs}
        rescaled = {
            (sym, sz): f"{sym}{sz}"
            for sym, szs in sorted(sym_sizes.items()) if len(szs) > 1
            for sz in sorted(szs) if sym in tiled_syms or sz != max(szs)
        }  # fmt: skip
        probe_typing = InputTyping.of(schedule, raw_alias, rescaled)
        canon_by_rhs: dict[str, str] = {}
        val_alias: dict[sc.ValId, str] = {}
        for vid, vt in sorted(schedule.values.items()):
            if probe_typing.val_type[vid].startswith("mapping::"):
                rhs = render_value_type(vt, rescaled)
                val_alias[vid] = canon_by_rhs.setdefault(rhs, raw_alias[vid])
            else:
                val_alias[vid] = raw_alias[vid]
        static_axes = frozenset(ax for ax in axes if ax in sym_sizes and ax not in branch_axes)
        return cls(
            schedule, tuple(axes), static_axes, axis_range, tiled_vars, axis_tile_var,
            val_name, val_alias, rescaled, InputTyping.of(schedule, val_alias, rescaled), imports,
        )  # fmt: skip

    def pack_vals(self, vals: tuple[sc.ValId, ...]) -> str:
        return pack_tuple(tuple(self.val_name[v] for v in vals))

    def range_expr(self, axis: str, tile: int | None = None) -> str:
        if tile is not None and (axis, tile) in self.tiled_vars:
            return self.tiled_vars[(axis, tile)]
        return self.axis_tile_var.get(axis, self.axis_range[axis])

    @staticmethod
    def format_projection(proj: sc.CountProjection) -> str:
        match proj:
            case sc.ElementProjection(index=index):
                return f"CountProjection::element({index})"
            case sc.CeilDivProjection(index=index, unit=unit):
                return f"CountProjection::ceil_div({index}, {unit})"

    def format_count_range(
        self, count: sc.Count, tile: int | None = None, axis: str | None = None
    ) -> str:
        proj_s = self.format_projection(count.projection)
        ax_s = f"::<{axis}>" if axis else ""
        rng = f"Range{ax_s}::from_count(&{self.val_name[count.value]}, {proj_s}, {count.upper})"
        return f"{rng}.tiled::<{tile}>()" if tile is not None else rng

    def format_index(
        self, idx: sc.LoopIndex, tile: int | None = None, axis: str | None = None
    ) -> str:
        match idx:
            case sc.Start(axis=ax, off=off):
                base = f"{self.range_expr(ax, tile)}.start"
            case sc.End(axis=ax, off=off):
                base = f"{self.range_expr(ax, tile)}.end"
            case sc.Loop(var=var, stride=stride, off=off):
                base = var if stride == 1 else f"{var} * {stride}"
            case sc.Count(off=off):
                base = f"{self.format_count_range(idx, tile, axis)}.end"
        return base if off == 0 else (f"{base} + {off}" if off > 0 else f"{base} - {-off}")

    def format_fold_range(self, fold: sc.Fold) -> str:
        rng = self.range_expr(fold.axis, fold.tile)
        if (
            isinstance(fold.start, sc.Start) and isinstance(fold.end, sc.End)
            and fold.start.axis == fold.axis and fold.end.axis == fold.axis
            and fold.start.off == 0 and fold.end.off == 0
        ):  # fmt: skip
            return rng
        if (
            isinstance(fold.start, sc.Start) and isinstance(fold.end, sc.Count)
            and fold.start.axis == fold.axis and fold.start.off == 0 and fold.end.off == 0
        ):  # fmt: skip
            return self.format_count_range(fold.end, fold.tile, fold.axis)
        s_i = self.format_index(fold.start, fold.tile, fold.axis)
        e_i = self.format_index(fold.end, fold.tile, fold.axis)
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

    def emit_op(self, op: sc.Op) -> str:
        p_args = op_type_args(op, self.schedule.values, self.typing.val_type, self.rescaled_axes)
        rust_op = op_rust_name(op)
        suffix = (
            "default()"
            if (p_args and rust_op in METHOD_ONLY_OPS and op.method.format_rust() != "Direct<Main>")
            else "new()"
        )
        ctor = f"{rust_op}::<{', '.join(p_args)}>::{suffix}" if p_args else f"{rust_op}::new()"
        aliased = frozenset(arg_i for arg_i, _ in op.aliases)
        args = tuple(
            self.format_index(
                a.index,
                self.infer_op_tile(op, a.index.axis)
                if isinstance(a.index, sc.Start | sc.End)
                else None,
            )
            if isinstance(a, sc.Idx)
            else f"f32::from_bits({a.bits})"
            if isinstance(a, sc.ScalarArg)
            else (self.val_name[a.val] if idx in aliased else f"&{self.val_name[a.val]}")
            for idx, a in enumerate(op.args)
        )
        call = f"s.op({ctor}, {pack_tuple(args)});"
        return f"let {self.pack_vals(op.outs)} = {call}" if op.outs else call

    def try_emit_branched_shift(
        self, fold: sc.Fold, ep: tuple[sc.Stmt, ...]
    ) -> tuple[str, ...] | None:
        if (
            not isinstance(fold.start, sc.Start)
            or fold.start.off != 0
            or not isinstance(fold.end, sc.End)
            or fold.end.off != -1
            or fold.tile is not None
        ):
            return None
        sh_ops = tuple(
            s
            for s in fold.body
            if isinstance(s, sc.Op)
            and any(
                isinstance(a, sc.Idx)
                and isinstance(a.index, sc.Loop)
                and a.index.var == fold.var
                and a.index.off == 1
                for a in s.args
            )
        )
        if not sh_ops:
            return None
        sh_ids = {op.id for op in sh_ops}
        main_body = tuple(s for s in fold.body if not (isinstance(s, sc.Op) and s.id in sh_ids))
        if len(main_body) != len(ep):
            return None
        sh_outs = {v for op in sh_ops for v in op.outs}
        sh_cs = tuple(c for c in fold.carries if c.result in sh_outs)
        if not sh_cs or len(sh_cs) != len(sh_outs):
            return None
        ep_defs: list[sc.ValId] = []
        ep_uses: set[sc.ValId] = set()

        def scan_ep(sts: tuple[sc.Stmt, ...]) -> None:
            for s in sts:
                if isinstance(s, sc.Empty):
                    ep_defs.append(s.out)
                elif isinstance(s, sc.Op):
                    ep_defs.extend(s.outs)
                    ep_uses.update(a.val for a in s.args if isinstance(a, sc.Val))
                elif isinstance(s, sc.Fold):
                    ep_defs.extend(c.out for c in s.carries)
                    ep_uses.update(c.init for c in s.carries)
                    ep_uses.update(c.result for c in s.carries)
                    scan_ep(s.body)
                else:
                    ep_defs.extend(m.out for m in s.merges)
                    ep_uses.update(s.inputs)
                    scan_ep(s.then_body)
                    scan_ep(s.else_body)

        scan_ep(ep)
        base_cs = tuple(c for c in fold.carries if c.result not in sh_outs)
        ep_live = [v for v in ep_defs if v not in ep_uses]
        ep_by_ty: dict[sc.ValId, sc.ValId] = {}
        used_ep: set[sc.ValId] = set()
        for c in base_cs:
            c_ty = self.schedule.values[c.out]
            hit = next(
                (v for v in ep_live if v not in used_ep and self.schedule.values[v] == c_ty),
                None,
            ) or next(
                (
                    v
                    for v in reversed(ep_defs)
                    if v not in used_ep and self.schedule.values[v] == c_ty
                ),
                None,
            )
            if hit is None:
                return None
            ep_by_ty[c.out] = hit
            used_ep.add(hit)
        out_ids = tuple(c.out if c.result in sh_outs else ep_by_ty[c.out] for c in fold.carries)
        base_r = self.axis_range[fold.axis]
        init_s = self.pack_vals(tuple(c.init for c in fold.carries))
        param_s = self.pack_vals(tuple(c.param for c in fold.carries))
        prefix = f"let {self.pack_vals(out_ids)} = "
        sh_params = tuple(c.param for c in sh_cs)
        sh_res = tuple(c.result for c in sh_cs)
        br_vars = tuple(f"__p_{c.param}" for c in sh_cs)
        br_lhs = pack_tuple(br_vars)
        br_in = self.pack_vals(sh_params)
        br_lines = (
            f"let {br_lhs} = s.branch(",
            *self.indent(
                (
                    f"Range {{ start: {fold.var} + 1, end: {base_r}.end }},",
                    "0,",
                    f"{br_in},",
                    "|_, prev| prev,",
                    "|s, _| {",
                    *self.indent((*(self.emit_op(op) for op in sh_ops), self.pack_vals(sh_res))),
                    "},",
                )
            ),
            ");",
        )
        sh_map = {c.result: bv for c, bv in zip(sh_cs, br_vars, strict=True)}
        tail_s = pack_tuple(
            tuple(sh_map.get(c.result, self.val_name[c.result]) for c in fold.carries)
        )
        hd = f"{prefix}s.fold({base_r}, {init_s}, |s, {fold.var}, {param_s}| {{"
        sh_p_set = set(sh_params)

        def uses_sh_param(stmt: sc.Stmt) -> bool:
            if isinstance(stmt, sc.Op):
                return any(isinstance(a, sc.Val) and a.val in sh_p_set for a in stmt.args)
            if isinstance(stmt, sc.Fold):
                return any(c.init in sh_p_set or c.result in sh_p_set for c in stmt.carries) or any(
                    uses_sh_param(s) for s in stmt.body
                )
            if isinstance(stmt, sc.Branch):
                return (
                    any(v in sh_p_set for v in stmt.inputs)
                    or any(uses_sh_param(s) for s in stmt.then_body)
                    or any(uses_sh_param(s) for s in stmt.else_body)
                )
            return False

        first_sh = next(
            (i for i, s in enumerate(fold.body) if isinstance(s, sc.Op) and s.id in sh_ids),
            len(fold.body),
        )
        last_use = max(
            (
                i
                for i, s in enumerate(fold.body)
                if not (isinstance(s, sc.Op) and s.id in sh_ids) and uses_sh_param(s)
            ),
            default=-1,
        )
        br_pos = max(first_sh, last_use + 1)
        pre_stmts = tuple(
            s for s in fold.body[:br_pos] if not (isinstance(s, sc.Op) and s.id in sh_ids)
        )
        post_stmts = tuple(
            s for s in fold.body[br_pos:] if not (isinstance(s, sc.Op) and s.id in sh_ids)
        )
        inner_lines = (
            *self.emit_stmts(pre_stmts),
            *br_lines,
            *self.emit_stmts(post_stmts),
            tail_s,
        )
        return (hd, *self.indent(inner_lines), "});")

    def emit_stmts(self, stmts: tuple[sc.Stmt, ...]) -> tuple[str, ...]:
        lines: list[str] = []
        for idx, st in enumerate(stmts):
            match st:
                case sc.Empty(out=vid):
                    al = self.val_alias[vid]
                    lines.append(f"let {self.val_name[vid]} = s.empty::<mapping::{al}>();")
                case sc.Op():
                    lines.append(self.emit_op(st))
                case sc.Fold(carries=cs, body=body):
                    if (ep := stmts[idx + 1 :]) and (
                        folded := self.try_emit_branched_shift(st, ep)
                    ) is not None:
                        lines.extend(folded)
                        break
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
        allow = (
            "#![allow(unused_imports, unused_variables, "
            "clippy::too_many_arguments, clippy::type_complexity)]"
        )
        ax_d = (
            (f"axes![{', '.join(f'{n} = {s}' for (_, s), n in self.rescaled_axes.items())}];", "")
            if self.rescaled_axes
            else ()
        )
        seen_al: set[str] = set()
        al_items: list[str] = []
        for v, t in sorted(self.schedule.values.items()):
            if self.typing.val_type[v].startswith("mapping::"):
                alias = self.val_alias[v]
                if alias not in seen_al:
                    seen_al.add(alias)
                    al_items.append(
                        f"    pub type {alias} = {render_value_type(t, self.rescaled_axes)};"
                    )
        mod_lines = ("pub mod mapping {", "    use super::*;", *al_items, "}", "")
        generics = ", ".join(("S: Sequencer", *self.typing.type_params))
        sa = self.static_axes
        rp = tuple(f"{self.axis_range[a]}: Range<{a}>" for a in self.axes if a not in sa)
        vt = self.typing.val_type
        ip = tuple(f"{self.val_name[v]}: Handle<S, {vt[v]}>" for v in self.schedule.inputs)
        rt = tuple(f"Handle<S, {vt[v]}>" for v in self.schedule.outputs)
        params = ("s: &mut S", *rp, *ip)
        bounds = (*self.typing.param_bounds, *self.typing.op_bounds)
        where_l = ("where", *self.indent(f"{b}," for b in bounds), "{") if bounds else ("{",)
        if len(params) <= 2 and not bounds:
            sig = (f"pub fn forward<{generics}>({', '.join(params)}) -> {pack_tuple(rt)} {{",)
        else:
            sig = (
                f"pub fn forward<{generics}>(",
                *self.indent(f"{p}," for p in params),
                f") -> {pack_tuple(rt)}",
                *where_l,
            )
        sd = tuple(
            f"let {self.axis_range[a]} = Range::<ReduceTile>::new({a}::SIZE);"
            for a in self.axes
            if a in sa
        )
        td = tuple(
            f"let {tv} = {self.axis_range[a]}.tiled::<{t}>();"
            for (a, t), tv in self.tiled_vars.items()
        )
        outs = self.pack_vals(self.schedule.outputs)
        body = (*sd, *td, *self.emit_stmts(self.schedule.body), outs)
        base_imports = (
            (*PRELUDE_IMPORTS, "crate::ops::method::ChipSlice")
            if any("ChipSlice" in line for line in (*mod_lines, *sig, *body))
            else PRELUDE_IMPORTS
        )
        uses = tuple(f"use {imp};" for imp in dict.fromkeys((*base_imports, *self.imports)))
        hdr = ("// @generated by furiosa-opt-scheduler", allow, "", *uses, "", *ax_d, *mod_lines)
        return "\n".join((*hdr, *sig, *self.indent(body), "}", ""))


def emit_rust(schedule: sc.ScheduleIr, imports: tuple[str, ...] = ()) -> str:
    """Emits verbatim 4-method `Sequencer` Rust directly from canonical `ScheduleIr`."""
    return RustEmitter.of(schedule, imports).emit()
