"""`SequenceMapping` coordinate algebra and lossless projection onto `ScheduleIr` steps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ....ir.mapping import At, Mapping, Pair, Shift, Stride, Symbol
from ....ir.schedule import Branch, Each, Index, Position, Run, Step
from .swap import map_runs, used_loop_vars

if TYPE_CHECKING:
    from . import ScheduleMapping

__all__ = [
    "decode_loop",
    "flatten_sequence",
    "pack_sequence",
    "project_steps",
    "sequence_axes",
]


@dataclass(frozen=True, slots=True)
class StepEntry:
    """One `Run` paired with its remaining `SequenceMapping` coordinates and loop shifts."""

    run: Run
    coords: tuple[Mapping, ...]
    shifts: dict[str, int]


def pack_sequence(coords: Sequence[Mapping]) -> Mapping:
    """Packs ordered sequence coordinates into a left-associated `Pair` mapping."""
    if not coords:
        return At(index=0)
    out = coords[0]
    for item in coords[1:]:
        out = Pair(left=out, right=item)
    return out


def flatten_sequence(seq: Mapping) -> tuple[Mapping, ...]:
    """Flattens nested `Pair` coordinates into an ordered outer-to-inner tuple."""
    if isinstance(seq, Pair):
        return (*flatten_sequence(seq.left), *flatten_sequence(seq.right))
    return (seq,)


def decode_loop(node: Mapping) -> tuple[str, int | None, int] | None:
    """Extracts `(axis, tile, shift)` from a loop coordinate, or `None` for non-loops."""
    shift, inner = (node.offset, node.axis) if isinstance(node, Shift) else (0, node)
    if isinstance(inner, Stride) and isinstance(inner.inner, Symbol):
        return inner.inner.symbol, inner.stride, shift
    if isinstance(inner, Symbol):
        return inner.symbol, None, shift
    return None


def sequence_axes(seq: Mapping) -> tuple[str, ...]:
    """Returns ordered loop axis names present in a `SequenceMapping`."""
    return tuple(loop[0] for c in flatten_sequence(seq) if (loop := decode_loop(c)) is not None)


def project_steps(
    steps: tuple[Step, ...],
    mappings: tuple[ScheduleMapping, ...],
) -> tuple[Step, ...]:
    """Rebuilds `steps` losslessly from `SequenceMapping` coordinates (order, loops, shifts)."""
    runs: list[Run] = []
    map_runs(steps, (), lambda r, _: (runs.append(r), r)[1])
    if not runs:
        return steps
    each_by_path: dict[tuple[int, ...], Each] = {}
    each_by_axis: dict[str, Each] = {}
    branch_by_path: dict[tuple[int, ...], Branch] = {}

    def index_templates(body: tuple[Step, ...], path: tuple[int, ...]) -> None:
        for idx, step in enumerate(body):
            sub = (*path, idx)
            if isinstance(step, Each):
                each_by_path[sub] = step
                each_by_axis.setdefault(step.axis, step)
                index_templates(step.body, sub)
            elif isinstance(step, Branch):
                branch_by_path[sub] = step
                index_templates(step.then_body, (*sub, 0))
                index_templates(step.else_body, (*sub, 1))

    index_templates(steps, ())
    all_vars = used_loop_vars(steps)

    def update_run(run: Run, shifts: dict[str, int], enc_vars: frozenset[str]) -> Run:
        pos, seen = list[Position](), set[str]()
        for coord in run.position:
            if isinstance(coord, Index):
                if coord.var in all_vars and coord.var not in enc_vars:
                    continue
                seen.add(coord.var)
                pos.append(Index(var=coord.var, shift=shifts.get(coord.var, coord.shift)))
            else:
                pos.append(coord)
        for var, sh in shifts.items():
            if sh != 0 and var not in seen:
                pos.append(Index(var=var, shift=sh))
        return run.model_copy(update={"position": tuple(pos)})

    def build_block(
        entries: Sequence[StepEntry], path: tuple[int, ...], enc_vars: frozenset[str]
    ) -> tuple[Step, ...]:
        groups: dict[int, list[StepEntry]] = {}
        for entry in entries:
            if not entry.coords or not isinstance(entry.coords[0], At):
                raise ValueError(f"sequence mapping missing At phase coordinate: {entry.coords!r}")
            groups.setdefault(entry.coords[0].index, []).append(
                StepEntry(entry.run, entry.coords[1:], entry.shifts)
            )
        out: list[Step] = []
        for k in sorted(groups):
            grp = groups[k]
            leaves = [e for e in grp if not e.coords]
            nested = [e for e in grp if e.coords]
            for e in leaves:
                out.append(update_run(e.run, e.shifts, enc_vars))
            if not nested:
                continue
            head = nested[0].coords[0]
            if isinstance(head, At):
                btmpl = branch_by_path.get((*path, k)) or next(iter(branch_by_path.values()))
                t_e = [
                    StepEntry(e.run, e.coords[1:], e.shifts)
                    for e in nested
                    if isinstance(e.coords[0], At) and e.coords[0].index == 0
                ]
                e_e = [
                    StepEntry(e.run, e.coords[1:], e.shifts)
                    for e in nested
                    if isinstance(e.coords[0], At) and e.coords[0].index == 1
                ]
                tb = build_block(t_e, (*path, k, 0), enc_vars)
                eb = build_block(e_e, (*path, k, 1), enc_vars)
                out.append(btmpl.model_copy(update={"then_body": tb, "else_body": eb}))
            else:
                loop_h = decode_loop(head)
                if loop_h is None:
                    raise ValueError(f"unexpected sequence coordinate: {head!r}")
                axis, tile, _ = loop_h
                cand = each_by_path.get((*path, k))
                tmpl = cand if (cand is not None and cand.axis == axis) else each_by_axis[axis]
                child_e: list[StepEntry] = []
                for e in nested:
                    dec = decode_loop(e.coords[0])
                    if dec is None or dec[0] != axis:
                        raise ValueError(f"mismatched loop axis {e.coords[0]!r} in {axis!r}")
                    child_e.append(StepEntry(e.run, e.coords[1:], {**e.shifts, tmpl.var: dec[2]}))
                sub_body = build_block(child_e, (*path, k), enc_vars | {tmpl.var})
                out.append(tmpl.model_copy(update={"tile": tile, "body": sub_body}))
        return tuple(out)

    init_entries = [
        StepEntry(run, flatten_sequence(m.sequence), {})
        for run, m in zip(runs, mappings, strict=True)
    ]
    return build_block(init_entries, (), frozenset())
