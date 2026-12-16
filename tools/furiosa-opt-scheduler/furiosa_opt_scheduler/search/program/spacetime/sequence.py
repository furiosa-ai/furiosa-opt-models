"""`SequenceMapping` coordinate algebra and lossless projection onto `ScheduleIr` steps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ....ir import schedule as sc
from ....ir.mapping import At, Mapping, Pair, Shift, Stride, Symbol
from .swap import canonical_slot_pairs, used_loop_vars

if TYPE_CHECKING:
    from . import ScheduleMapping

__all__ = ["decode_loop", "flatten_sequence", "pack_sequence", "project_steps", "sequence_axes"]


@dataclass(frozen=True, slots=True)
class StepEntry:
    """One indexed `Run` paired with its remaining `SequenceMapping` coordinates and shifts."""

    idx: int
    run: sc.Run
    coords: tuple[Mapping, ...]
    shifts: dict[str, int]


def pack_sequence(coords: Sequence[Mapping]) -> Mapping:
    """Packs ordered sequence coordinates into a right-associated `Pair` matching Rust `m![...]`."""
    if not coords:
        return At(index=0)
    out = coords[-1]
    for item in reversed(coords[:-1]):
        out = Pair(left=item, right=out)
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
    steps: tuple[sc.Step, ...],
    mappings: tuple[ScheduleMapping, ...],
    counts: Sequence[sc.CountDecl] = (),
) -> tuple[sc.Step, ...]:
    """Rebuilds `steps` losslessly from `SequenceMapping` coordinates (order, loops, shifts)."""
    runs: list[sc.Run] = []
    run_counts: list[dict[tuple[int, str], str]] = []
    each_by_path: dict[tuple[int, ...], sc.Each] = {}
    each_by_key: dict[tuple[str, str], sc.Each] = {}
    counts_by_axis: dict[str, set[str]] = {}
    branch_by_path: dict[tuple[int, ...], sc.Branch] = {}

    def index_templates(
        body: tuple[sc.Step, ...],
        path: tuple[int, ...],
        active: dict[tuple[int, str], str],
        collapsed_subs: frozenset[int] = frozenset(),
    ) -> None:
        collapsed, fallbacks = canonical_slot_pairs(body, counts)
        for idx, step in enumerate(body):
            if idx in fallbacks:
                continue
            sub = (*path, idx)
            if isinstance(step, sc.Run):
                runs.append(step)
                run_counts.append(active)
            elif isinstance(step, sc.Each):
                each_by_path[sub] = step
                each_by_key.setdefault((step.axis, step.count), step)
                counts_by_axis.setdefault(step.axis, set()).add(step.count)
                occ = sum(1 for _, ax in active if ax == step.axis)
                index_templates(
                    step.body,
                    sub,
                    {**active, (occ, step.axis): step.count},
                    collapsed.get(idx, frozenset()),
                )
            else:
                if idx not in collapsed_subs:
                    branch_by_path[sub] = step
                index_templates(step.then_body, (*sub, 0), active)
                index_templates(step.else_body, (*sub, 1), active)

    index_templates(steps, (), {})
    if not runs:
        return steps
    all_vars = used_loop_vars(steps)

    def update_run(run: sc.Run, shifts: dict[str, int], enc_vars: frozenset[str]) -> sc.Run:
        pos, seen = list[sc.Position](), set[str]()
        for coord in run.position:
            if isinstance(coord, sc.Index):
                if coord.var in all_vars and coord.var not in enc_vars:
                    continue
                seen.add(coord.var)
                pos.append(sc.Index(var=coord.var, shift=shifts.get(coord.var, coord.shift)))
            else:
                pos.append(coord)
        for var, sh in shifts.items():
            if sh != 0 and var not in seen:
                pos.append(sc.Index(var=var, shift=sh))
        return run.model_copy(update={"position": tuple(pos)})

    def resolve_loop(
        axis: str, tile: int | None, nested: Sequence[StepEntry], sub: tuple[int, ...], occ: int,
    ) -> sc.Each:  # fmt: skip
        key = (occ, axis)
        member_counts = {run_counts[e.idx][key] for e in nested if key in run_counts[e.idx]}
        if len(member_counts) > 1:
            raise ValueError(f"conflicting loop counts {sorted(member_counts)!r} for {axis!r}")
        cand = each_by_path.get(sub)
        if len(member_counts) == 1:
            cnt = next(iter(member_counts))
            tmpl = (
                cand
                if cand is not None and (cand.axis, cand.count) == (axis, cnt)
                else each_by_key.get((axis, cnt))
            )
        else:
            known = counts_by_axis.get(axis, set())
            tmpl = (
                cand
                if cand is not None and cand.axis == axis
                else (each_by_key[(axis, next(iter(known)))] if len(known) == 1 else None)
            )
        if tmpl is None:
            raise ValueError(f"unmatched loop template for {(axis, tile)!r} at {sub!r}")
        return tmpl

    def build_block(
        entries: Sequence[StepEntry], path: tuple[int, ...],
        enc_vars: frozenset[str], ax_depth: dict[str, int],
    ) -> tuple[sc.Step, ...]:  # fmt: skip
        groups: dict[int, list[StepEntry]] = {}
        for entry in entries:
            if not entry.coords or not isinstance(entry.coords[0], At):
                raise ValueError(f"sequence mapping missing At phase coordinate: {entry.coords!r}")
            groups.setdefault(entry.coords[0].index, []).append(
                StepEntry(entry.idx, entry.run, entry.coords[1:], entry.shifts)
            )
        out: list[sc.Step] = []
        for k in sorted(groups):
            grp = groups[k]
            leaves = [e for e in grp if not e.coords]
            nested = [e for e in grp if e.coords]
            if leaves and nested:
                raise ValueError(f"mixed leaf and nested coordinates at At({k})")
            if len(leaves) > 1:
                raise ValueError(f"duplicate leaf coordinates at At({k})")
            if leaves:
                out.append(update_run(leaves[0].run, leaves[0].shifts, enc_vars))
                continue
            sub = (*path, k)
            loop_entries = [e for e in nested if decode_loop(e.coords[0]) is not None]
            slot_entries = [e for e in nested if isinstance(e.coords[0], At)]
            if not loop_entries:
                btmpl = branch_by_path.get(sub)
                if btmpl is None:
                    raise ValueError(f"unmatched branch at path {sub!r}")
                t_e, e_e = list[StepEntry](), list[StepEntry]()
                for e in nested:
                    arm = e.coords[0]
                    if not isinstance(arm, At) or arm.index not in (0, 1):
                        raise ValueError(f"invalid branch arm coordinate {arm!r} at {sub!r}")
                    nxt = StepEntry(e.idx, e.run, e.coords[1:], e.shifts)
                    (t_e if arm.index == 0 else e_e).append(nxt)
                tb = build_block(t_e, (*sub, 0), enc_vars, ax_depth)
                eb = build_block(e_e, (*sub, 1), enc_vars, ax_depth)
                out.append(btmpl.model_copy(update={"then_body": tb, "else_body": eb}))
            else:
                loop_h = decode_loop(loop_entries[0].coords[0])
                assert loop_h is not None
                axis, tile, _ = loop_h
                occ = ax_depth.get(axis, 0)
                tmpl = resolve_loop(axis, tile, loop_entries, sub, occ)
                child_e: list[StepEntry] = []
                for e in loop_entries:
                    dec = decode_loop(e.coords[0])
                    if dec is None or dec[0] != axis or dec[1] != tile:
                        raise ValueError(f"mismatched loop {(axis, tile)!r} vs {e.coords[0]!r}")
                    child_e.append(
                        StepEntry(e.idx, e.run, e.coords[1:], {**e.shifts, tmpl.var: dec[2]})
                    )
                inner_vars = enc_vars | {tmpl.var}
                inner_depth = {**ax_depth, axis: occ + 1}
                sub_body = list(build_block(child_e, sub, inner_vars, inner_depth))
                fallbacks: list[sc.Step] = []
                if slot_entries:
                    by_slot: dict[int, list[StepEntry]] = {}
                    for e in slot_entries:
                        at_c = e.coords[0]
                        assert isinstance(at_c, At)
                        by_slot.setdefault(at_c.index, []).append(
                            StepEntry(e.idx, e.run, e.coords[1:], e.shifts)
                        )
                    for slot in sorted(by_slot):
                        reason = sc.SlotReason(slot=slot)
                        in_b = build_block(by_slot[slot], sub, inner_vars, inner_depth)
                        fb_b = build_block(by_slot[slot], sub, enc_vars, ax_depth)
                        sub_body.append(
                            sc.Branch(
                                axis=axis, threshold=slot, reason=reason,
                                guard=sc.IndexEq(var=tmpl.var, slot=slot),
                                then_body=in_b, else_body=(),
                            )
                        )  # fmt: skip
                        fallbacks.append(
                            sc.Branch(
                                axis=axis, threshold=slot, reason=reason,
                                guard=sc.CountLe(
                                    axis=axis, threshold=slot, tile=tile,
                                    trip_offset=tmpl.trip_offset, count=tmpl.count,
                                ),
                                then_body=fb_b, else_body=(),
                            )
                        )  # fmt: skip
                out.append(tmpl.model_copy(update={"tile": tile, "body": tuple(sub_body)}))
                out.extend(fallbacks)
        return tuple(out)

    init_entries = [
        StepEntry(i, run, flatten_sequence(m.sequence), {})
        for i, (run, m) in enumerate(zip(runs, mappings, strict=True))
    ]
    return build_block(init_entries, (), frozenset(), {})
