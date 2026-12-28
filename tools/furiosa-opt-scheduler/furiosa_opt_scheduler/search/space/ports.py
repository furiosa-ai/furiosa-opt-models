"""Input layouts that let each slice join operands with fewer axes."""

from __future__ import annotations

from collections.abc import Collection
from itertools import groupby
from math import prod

from ...ir.plan import Factors, Kind, Op, Partition, Plan, Undecided
from ...ir.work import MemorySpace

__all__ = ["align", "replicate"]


def replicate(slices: Factors, axes: Collection[str]) -> Factors | None:
    """Keeps the slice positions of `axes`; a partition can replicate one run of the others."""
    runs = [(kept, list(run)) for kept, run in groupby(slices, lambda a: a in axes)]
    if sum(not kept for kept, _ in runs) != 1:
        return None
    parts: Factors = {}
    for kept, run in runs:
        sizes = {a: slices[a] for a in run}
        parts |= sizes if kept else {"_": prod(sizes.values())}
    return parts


def align(
    plan: Plan[Undecided], parts: dict[str, Partition], registers: Collection[str]
) -> list[Op[Undecided]]:
    """Gives broadcast operands the slice positions of the operand or result they join."""
    tensors = {t.id: t for t in plan.tensors}
    loaded = {
        op.outputs[0]
        for op in plan.ops
        if op.kind == Kind.TRANSFER and tensors[op.inputs[0]].memory == MemorySpace.HBM
    }
    reduced = {op.outputs[0] for op in plan.ops if op.kind == Kind.REDUCE and not op.carry}
    ops: list[Op[Undecided]] = []
    for op in plan.ops:
        ports: dict[str, Partition] = {}
        lead = op.outputs[0]
        if op.kind == Kind.REDUCE:
            lead = max(op.inputs, key=lambda n: len(tensors[n].axes))
        target = parts.get(lead)
        if target and op.kind in (Kind.CONTRACT, Kind.POINTWISE, Kind.REDUCE):
            for name in op.inputs:
                src = parts.get(name)
                split = replicate(target.slice, tensors[name].axes)
                if not src or not split or name == lead or name in registers:
                    continue
                # Loads and reductions can write this layout; other tensors need a route to it.
                stored = op.kind != Kind.CONTRACT and name in loaded | reduced
                if (
                    stored
                    or op.kind != Kind.REDUCE
                    and prod(src.slice.values()) == prod(target.slice.values())
                    and src.cluster == target.cluster
                    and src.slice.keys() <= target.slice.keys()
                    and src.slice.keys().isdisjoint(op.reduce_axes)
                ):
                    ports[name] = src.model_copy(update={"slice": split})
                    if stored and name in loaded:
                        parts[name] = ports[name]
        ops.append(op.model_copy(update={"port_partitions": ports}) if ports else op)
    return ops
