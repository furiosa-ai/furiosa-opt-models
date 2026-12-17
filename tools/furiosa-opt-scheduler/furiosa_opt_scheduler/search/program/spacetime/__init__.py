"""Unified `SequenceMapping` + `TensorMapping` algebra and lossless `ScheduleIr` duality."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import dataclass

from ....ir import work
from ....ir.mapping import At, Mapping, Shift, Stride, Symbol
from ....ir.schedule import Branch, Each, Index, IndexEq, OpKind, Run, ScheduleIr, Step
from ....ir.schedule.layout import DmTensor, Tensor, TrfTensor
from ....machine import Machine
from ..model import AxisSwap
from .delta import Storage, Transfer, TransferKind, TransferPlan, alternatives, derive_transfer
from .plans import apply_splits, split_plans
from .sequence import decode_loop, flatten_sequence, pack_sequence, project_steps, sequence_axes
from .split import SplitSpec, split_axis
from .swap import can_swap, canonical_slot_pairs, map_runs, swap_once, swap_pair, swappable_pairs
from .tensor_space import (
    ClusterSharding,
    TensorRealization,
    TrfOperand,
    contraction_realizations,
    realization_delta,
)

__all__ = [
    "ClusterSharding", "ScheduleMapping", "SequenceMapping", "SplitSpec", "Storage",
    "TensorMapping", "TensorRealization", "Transfer", "TransferKind", "TransferPlan", "TrfOperand",
    "alternatives", "apply_interchange", "apply_splits", "can_swap", "canonical_slot_pairs",
    "contraction_realizations", "decode_loop", "derive_transfer", "flatten_sequence",
    "from_schedule", "interchange", "interchange_plans", "map_runs", "op_realizations",
    "pack_sequence", "project_steps", "realization_delta", "sequence_axes", "split_axis",
    "split_plans", "swap_once", "swap_pair", "swappable_pairs", "to_schedule",
    "transfer_realizations",
]  # fmt: skip

SequenceMapping = Mapping
TensorMapping = Tensor


@dataclass(frozen=True, slots=True)
class ScheduleMapping:
    """Pairs an operation's `SequenceMapping` coordinate with its `TensorMapping` layout."""

    sequence: SequenceMapping
    tensor: TensorMapping | None

    def __post_init__(self) -> None:
        for coord in flatten_sequence(self.sequence):
            if not isinstance(coord, At) and decode_loop(coord) is None:
                raise ValueError(f"invalid SequenceMapping coordinate: {coord!r}")


def from_schedule(schedule: ScheduleIr) -> tuple[ScheduleMapping, ...]:
    """Lifts `Each`, `Tile`, `Shift`, `Branch`, and phase `At` order into `ScheduleMapping`."""
    layouts = {t.name: t for t in schedule.tensors}
    out: list[ScheduleMapping] = []

    def walk(
        steps: tuple[Step, ...],
        path: tuple[Mapping | Each, ...],
        collapsed_subs: frozenset[int] = frozenset(),
    ) -> None:
        collapsed, fallbacks = canonical_slot_pairs(steps, schedule.counts)
        for idx, step in enumerate(steps):
            if idx in fallbacks:
                continue
            at = At(index=idx)
            match step:
                case Run():
                    shifts = {p.var: p.shift for p in step.position if isinstance(p, Index)}
                    coords: list[Mapping] = []
                    for item in path:
                        if isinstance(item, Each):
                            base: Mapping = Symbol(symbol=item.axis)
                            if item.tile is not None:
                                base = Stride(inner=base, stride=item.tile)
                            sh = shifts.get(item.var, 0)
                            coords.append(Shift(axis=base, offset=sh) if sh != 0 else base)
                        else:
                            coords.append(item)
                    coords.append(at)
                    out.append(ScheduleMapping(pack_sequence(coords), layouts.get(step.output)))
                case Each():
                    walk(step.body, (*path, at, step), collapsed.get(idx, frozenset()))
                case Branch():
                    if idx in collapsed_subs and isinstance(step.effective_guard, IndexEq):
                        slot_path = (*path[:-1], At(index=step.effective_guard.slot))
                        walk(step.then_body, slot_path)
                    else:
                        walk(step.then_body, (*path, at, At(index=0)))
                        walk(step.else_body, (*path, at, At(index=1)))

    walk(schedule.body, ())
    return tuple(out)


def to_schedule(schedule: ScheduleIr, mappings: tuple[ScheduleMapping, ...]) -> ScheduleIr:
    """Projects `ScheduleMapping` (`SequenceMapping` + `TensorMapping`) back onto `ScheduleIr`."""
    orig = from_schedule(schedule)
    if len(mappings) != len(orig):
        raise ValueError(f"expected {len(orig)} ScheduleMapping entries, got {len(mappings)}")
    cur = schedule
    for swap in swappable_pairs(cur.body):
        rel = [
            ax
            for o, t in zip(orig, mappings, strict=True)
            if {swap.outer, swap.inner} <= set(sequence_axes(o.sequence))
            and {swap.outer, swap.inner} <= set(ax := sequence_axes(t.sequence))
        ]
        if rel and all(ax.index(swap.inner) < ax.index(swap.outer) for ax in rel):
            cur = apply_interchange(cur, (swap,)) or cur
    upd = {m.tensor.name: m.tensor for m in mappings if m.tensor is not None}
    tensors = tuple(upd.get(t.name, t) for t in cur.tensors)
    body = project_steps(cur.body, mappings, cur.counts)
    return cur.model_copy(update={"tensors": tensors, "body": body})


def interchange(schedule: ScheduleIr) -> tuple[ScheduleIr, ...]:
    """Enumerates legal loop permutations of adjacent `Parallel` nested `Each` loops."""
    return tuple(sched for sched, _ in interchange_plans(schedule))


def interchange_plans(
    schedule: ScheduleIr, *, limit: int = 6
) -> tuple[tuple[ScheduleIr, tuple[AxisSwap, ...]], ...]:
    """Enumerates `(schedule, swaps)` over adjacent `Parallel` `Each` loop permutations."""
    plans: list[tuple[ScheduleIr, tuple[AxisSwap, ...]]] = [(schedule, ())]
    seen = {tuple(sequence_axes(m.sequence) for m in from_schedule(schedule))}
    for cur, swaps in plans:
        for pair in swappable_pairs(cur.body):
            if len(plans) < limit and (nxt := apply_interchange(cur, (pair,))) is not None:
                key = tuple(sequence_axes(m.sequence) for m in from_schedule(nxt))
                if key not in seen:
                    seen.add(key)
                    plans.append((nxt, (*swaps, pair)))
    return tuple(plans)


def apply_interchange(
    schedule: ScheduleIr, swaps: Sequence[AxisSwap | tuple[str, str]]
) -> ScheduleIr | None:
    """Applies verified adjacent `Parallel` `Each` swaps; returns `None` if any swap is illegal."""
    for raw in swaps:
        pair = raw if isinstance(raw, AxisSwap) else AxisSwap(raw[0], raw[1])
        body, swapped = swap_once(schedule.body, pair)
        if body is None or not swapped:
            return None
        schedule = schedule.model_copy(update={"body": body})
    return schedule


def transfer_realizations(
    run: Run, layouts: PyMapping[str, Tensor], ext_list: Sequence[PyMapping[str, int]],
    machine: Machine,
) -> tuple[tuple[TensorRealization, ...], ...]:  # fmt: skip
    """Enumerates `Switch` vs `HbmMulticast` alternatives for plain or Scaled transfers."""
    if len(run.operands) != 1 or not ext_list:
        return ()
    src_t, dst_t = layouts.get(run.operands[0].name), layouts.get(run.output)
    if (
        not isinstance(src_t, DmTensor) or not isinstance(dst_t, DmTensor | TrfTensor)
        or src_t.scalar != dst_t.scalar
    ):  # fmt: skip
        return ()
    src_sc = layouts.get(f"{src_t.name}_scales") or layouts.get(f"{src_t.name}_scale")
    dst_sc = layouts.get(f"{dst_t.name}_scales") or layouts.get(f"{dst_t.name}_scale")
    flit = machine.chip.cluster.pe.instruction_size

    def alts_for(ext: PyMapping[str, int]) -> tuple[TransferPlan, ...]:
        c_a = Transfer(src_t, dst_t, run.named).alternatives(ext, machine).items
        if not (isinstance(src_sc, DmTensor) and isinstance(dst_sc, DmTensor | TrfTensor)):
            return c_a
        s_a = Transfer(src_sc, dst_sc, f"{run.named}_scale").alternatives(ext, machine).items
        ok = all(
            t.slice_size(ext) > 0 and t.slice_size(ext) % flit == 0
            for t in (src_t, dst_t, src_sc, dst_sc)
        )
        out: list[TransferPlan] = []
        c_sw = next((p for p in c_a if p.kind is TransferKind.SWITCH), None)
        s_sw = next((p for p in s_a if p.kind is TransferKind.SWITCH), None)
        if ok and c_sw is not None and s_sw is not None:
            out.append(TransferPlan(TransferKind.SWITCH, c_sw.switch, (*c_sw.items, *s_sw.items)))
        c_fb = next((p for p in c_a if p.kind is not TransferKind.SWITCH), None)
        s_fb = next((p for p in s_a if p.kind is not TransferKind.SWITCH), None)
        if c_fb is not None and s_fb is not None:
            out.append(TransferPlan(c_fb.kind, c_fb.switch, (*c_fb.items, *s_fb.items)))
        return tuple(out)

    per = tuple(alts_for(ext) for ext in ext_list)
    if (n_alt := min((len(r) for r in per), default=0)) < 2:
        return ()
    c_o, t_a = ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION
    return tuple(
        tuple(
            TensorRealization(
                c_o,
                t_a,
                dst_t,
                dst_t.slice_size(ext) if isinstance(dst_t, TrfTensor) else 0,
                (alts[k],),
                True,
            )
            for alts, ext in zip(per, ext_list, strict=True)
        )
        for k in range(n_alt)
    )


def op_realizations(
    run: Run, layouts: PyMapping[str, Tensor], ext_list: tuple[dict[str, int], ...],
    machine: Machine, items: tuple[work.Item, ...],
) -> tuple[tuple[TensorRealization, ...] | None, ...]:  # fmt: skip
    """Enumerates contraction, transfer, compute-slice, HBM-layout, or scatter realizations."""
    has_dpe = any(isinstance(it, work.Dpe) for it in items)
    has_comp = has_dpe or any(isinstance(it, work.Ve | work.Te) for it in items)
    has_xfer = any(isinstance(it, work.Hbm | work.Switch | work.Sram) for it in items)
    src_t = layouts.get(run.operands[0].name) if len(run.operands) == 1 else None
    dst_t = layouts.get(run.output)
    is_q = src_t is not None and dst_t is not None and src_t.scalar != dst_t.scalar
    if has_dpe:
        has_trf = any(isinstance(layouts.get(o.name), TrfTensor) for o in run.operands)
        reals = contraction_realizations(run, layouts, ext_list, machine, has_dpe)
        return (None, *reals) if (reals and (has_xfer or has_trf)) else (reals or (None,))
    if (not has_comp or (run.op_kind is OpKind.TRANSFER and not is_q)) and (
        x_reals := transfer_realizations(run, layouts, ext_list, machine)
    ):
        return x_reals
    from ...space import layout_space

    if has_comp:
        sf = layout_space.compute_slice_plans(run, layouts, ext_list, machine, items)
        return (None, *sf) if sf else (None,)
    from ..coalesce import tile_load_realizations, tile_store_realizations

    coal = tile_store_realizations(run, layouts, ext_list, machine) or tile_load_realizations(
        run, layouts, ext_list, machine
    )
    hbm_o = layout_space.hbm_layout_plans(run, layouts, ext_list, machine)
    if coal or hbm_o:
        return (None, *coal, *hbm_o)
    sp = layout_space.scatter_plans(run, layouts, ext_list, machine)
    c_o, t_a = ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION
    reals = tuple(tuple(TensorRealization(c_o, t_a, t, 0, (p,), True) for t, p in r) for r in sp)
    return reals or (None,)
