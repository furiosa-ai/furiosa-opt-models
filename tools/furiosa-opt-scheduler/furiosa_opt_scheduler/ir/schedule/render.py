"""Canonical Rust `forward<S: Sequencer>` printer (dual of `forward::<Quote>`)."""

from __future__ import annotations

from collections.abc import Iterable

from ..mapping import Broadcast, Mapping, Pair, Symbol
from ..mapping import render as render_mapping
from .layout import HbmTensor
from .tree import Branch, Each, Position, Run, ScheduleIr, Step

__all__ = ["render"]


def render(schedule: ScheduleIr) -> str:
    """Renders `schedule` as compiling Rust `forward<S: Sequencer>` source."""
    leaf = schedule.family.rsplit("::", 1)[-1]
    count_names = {key: decl.name for decl in schedule.counts for key in (decl.axis, decl.name)}
    hbm = next((t for t in schedule.tensors if isinstance(t, HbmTensor)), None)
    input_name = hbm.name if hbm is not None else None
    has_hbm = hbm is not None

    def indent(lines: Iterable[str], spaces: int = 4) -> tuple[str, ...]:
        pad = " " * spaces
        return tuple(f"{pad}{line}" for line in lines)

    def primary_bind(bind: str) -> str:
        text = bind.strip()
        while text.startswith("(") and text.endswith(")"):
            text = text[1:-1].split(",", 1)[0].strip()
        return text

    def format_positions(positions: tuple[Position, ...]) -> str:
        if not positions:
            return "(First,)"
        if len(positions) == 1:
            return f"({positions[0].format_rust()},)"
        return f"({', '.join(p.format_rust() for p in positions)})"

    def collect_tiles(steps: tuple[Step, ...]) -> tuple[int, ...]:
        tiles = tuple(
            tile
            for step in steps
            for tile in (
                ((step.tile,) if step.tile is not None else collect_tiles(step.body))
                if isinstance(step, Each)
                else (*collect_tiles(step.then_body), *collect_tiles(step.else_body))
                if isinstance(step, Branch)
                else ()
            )
        )
        return tuple(dict.fromkeys(tiles))

    def branch_count(steps: tuple[Step, ...], axis: str | None = None) -> str | None:
        for step in steps:
            match step:
                case Each():
                    if (axis is not None and step.axis == axis) or (
                        axis is None and step.tile is not None
                    ):
                        return step.count
                    if (inner := branch_count(step.body, axis)) is not None:
                        return inner
                case Branch():
                    if (inner := branch_count(step.then_body, axis)) is not None:
                        return inner
                    if (inner := branch_count(step.else_body, axis)) is not None:
                        return inner
                case _:
                    pass
        return branch_count(steps, None) if axis is not None else None

    def render_run(step: Run, scope: str, tile: int | None) -> tuple[str, ...]:
        pos = format_positions(step.position)
        op_ty, args = step.format_op(tile), step.format_args()
        lhs = (
            step.outputs[0]
            if len(step.outputs) == 1
            else f"({', '.join(step.outputs)})"
            if step.outputs
            else step.bind
        )
        return (f"let {lhs} = {scope}.run::<{op_ty}, _, _>({pos}, {args});",)

    def render_each(step: Each, scope: str, body: tuple[str, ...]) -> tuple[str, ...]:
        prefix = f"let {step.bind} = " if step.bind is not None else ""
        axis_ty = f"Tile<{step.axis}, {step.tile}>" if step.tile is not None else step.axis
        inner = f"{step.axis.lower()}_scope"
        raw_init = step.init if step.init is not None else step.carry
        init = (
            "Carry::zero()"
            if raw_init in ("Default::default()", "")
            else raw_init.replace("Default::default()", "Carry::zero()")
        )
        tail = (step.result,) if step.result is not None else ()
        return (
            f"{prefix}{scope}.each::<{axis_ty}, _, _>({step.count}, {init}, "
            f"|{inner}, {step.var}, {step.carry}| {{",
            *indent((*body, *tail)),
            "});",
        )

    def render_block(
        steps: tuple[Step, ...],
        scope: str,
        tile: int | None,
        carry: str,
        emit_ret: bool,
    ) -> tuple[str, ...]:
        sub_tiles = collect_tiles(steps) if tile is None else ()
        inferred = sub_tiles[0] if len(sub_tiles) == 1 else tile
        body = tuple(
            line
            for idx, step in enumerate(steps)
            for line in render_step(
                step,
                scope,
                inferred if isinstance(step, Run) else tile,
                carry,
                emit_ret and idx == len(steps) - 1,
            )
        )
        ret_line = (
            (
                primary_bind(
                    steps[-1].outputs[0]
                    if isinstance(steps[-1], Run) and steps[-1].outputs
                    else steps[-1].bind
                ),
            )
            if emit_ret
            and steps
            and isinstance(steps[-1], Each | Run)
            and steps[-1].bind is not None
            else ()
        )
        return (*body, *ret_line)

    def render_step(
        step: Step,
        scope: str,
        tile: int | None,
        carry: str,
        is_tail: bool,
    ) -> tuple[str, ...]:
        match step:
            case Run():
                return render_run(step, scope, tile)
            case Each():
                inner = f"{step.axis.lower()}_scope"
                eff_tile = tile if tile is not None else step.tile
                body = render_block(step.body, inner, eff_tile, step.carry, False)
                return render_each(step, scope, body)
            case Branch():
                cnt = (
                    count_names.get(step.axis)
                    or branch_count(step.then_body, step.axis)
                    or branch_count(step.else_body, step.axis)
                    or step.axis
                )
                inp = carry if has_hbm else "()"
                then_lines = render_block(step.then_body, "then_scope", tile, inp, is_tail)
                else_lines = render_block(step.else_body, "else_scope", tile, inp, is_tail)
                head = (
                    f"{cnt},",
                    f"{step.threshold},",
                    f"{step.reason.format_rust()},",
                    f"{inp},",
                )
                arms = (
                    f"|then_scope, {inp}| {{",
                    *indent(then_lines),
                    "},",
                    f"|else_scope, {inp}| {{",
                    *indent(else_lines),
                    "},",
                )
                return (f"{scope}.branch(", *indent((*head, *arms)), f"){'' if is_tail else ';'}")

    def row_symbol(node: Mapping) -> str | None:
        match node:
            case Symbol():
                return node.symbol
            case Pair():
                return row_symbol(node.left)
            case _:
                return None

    mapping_lines: tuple[str, ...] = ()
    if hbm is not None:
        chip_ty = (
            "Chip"
            if isinstance(hbm.chip, Broadcast) and hbm.chip.size == 1
            else render_mapping(hbm.chip)
        )
        decl = (
            f"pub type OutputHbm = HbmTensor<{hbm.scalar.value}, {chip_ty}, "
            f"{render_mapping(hbm.element)}>;"
        )
        mapping_lines = ("pub mod mapping {", *indent(("use super::*;", decl)), "}", "")

    row_sym = row_symbol(hbm.element) if hbm is not None else None
    seq_bound = f"Sequencer<{row_sym}>" if row_sym is not None else "Sequencer"
    params = (
        "scope: &mut S",
        *(f"{decl.name}: ValidCount<{decl.axis}>" for decl in schedule.counts),
        *((f"{input_name}: S::Handle<mapping::OutputHbm>",) if input_name is not None else ()),
    )
    ret = " -> S::Handle<mapping::OutputHbm>" if input_name is not None else ""
    sig_lines = (
        (f"pub fn forward<S: {seq_bound}>({', '.join(params)}){ret} {{",)
        if len(params) <= 2
        else (f"pub fn forward<S: {seq_bound}>(", *indent(f"{p}," for p in params), f"){ret} {{")
    )
    body_lines = render_block(schedule.body, "scope", None, input_name or "input", has_hbm)
    all_lines = (
        "// @generated by furiosa-opt-scheduler",
        f"use super::{leaf}_ops::prelude::*;",
        "",
        *mapping_lines,
        *sig_lines,
        *indent(body_lines),
        "}",
    )
    return "\n".join(all_lines) + "\n"
