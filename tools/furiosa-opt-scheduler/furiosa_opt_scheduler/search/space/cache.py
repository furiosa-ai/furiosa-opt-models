"""Exact tile-level memoization keys for projections, prepared tiles, and operation candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...ir import mapping as mp
from ...ir import work
from ...ir.plan import Decided, Factors, Layout, Loop, Op, Partition, Plan, Tensor, Undecided
from ...ir.work import MemorySpace
from .choices import Choices
from .legality import Limits, Placement
from .projection import Projection, project
from .resources import Candidate
from .topology import Region

if TYPE_CHECKING:
    from .sequence import Frontier

__all__ = [
    "ChoiceKey",
    "PlanKey",
    "Prepared",
    "cached_groups",
    "full_spaces",
    "op_choices",
    "plan_key",
    "rebind_plan",
    "rebind_tensors",
    "tile_plans",
]

PlaceKey = tuple[str, tuple[tuple[str, int], ...], mp.Scalar, MemorySpace, tuple[mp.Mapping, ...]]
PartKey = tuple[
    tuple[tuple[str, int], ...],
    tuple[tuple[str, int], ...],
    tuple[tuple[str, int], ...],
    tuple[tuple[str, int], ...],
    tuple[str, ...],
]
OpPlanKey = tuple[
    str, str | None, tuple[str, ...], str | int | None, tuple[tuple[str, str], ...],
    mp.Mapping | None, str,
]  # fmt: skip
PlanKey = tuple[
    tuple[
        tuple[
            str, MemorySpace | None, mp.Scalar, tuple[mp.Mapping, ...] | None, tuple[PartKey, ...]
        ],
        ...,
    ],
    tuple[OpPlanKey, ...],
    tuple[tuple[str, int], ...],
    tuple[tuple[str, int], ...],
]
ChoiceKey = tuple[
    tuple[
        str, str | int | None, tuple[str, ...], str, str | None, str | None, str | None, int,
        tuple[str, ...], tuple[str, ...], tuple[str, ...], mp.Scalar, str | None, tuple[str, ...],
        mp.Mapping | None, tuple[int, ...], str | None, int | None, int, int,
        tuple[tuple[str, tuple[mp.Mapping, ...]], ...], tuple[tuple[str, str], ...],
        str | None, str, tuple[tuple[str, str], ...], tuple[tuple[str, int], ...],
        tuple[tuple[str, str], ...], tuple[tuple[str, int], ...], tuple[tuple[str, str], ...],
    ],
    int,
    bool,
    tuple[tuple[PlaceKey, ...], ...],
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class Prepared:
    groups: tuple[tuple[Candidate, ...], ...]
    services: dict[tuple[work.Item, ...], tuple[float, ...]]


def op_choices(
    limits: Limits,
    op: Op[Undecided],
    order: int,
    places: dict[str, tuple[Placement, ...]],
    cache: dict[ChoiceKey, tuple[Candidate, ...]] | None,
) -> tuple[Candidate, ...]:
    """Returns cached `Choices.generate` candidates for one `(op, placements)` tuple."""
    if cache is None:
        return tuple(Choices(limits, op, order).generate(places, True))
    rows = tuple(
        tuple(
            (p.tensor.id, tuple(p.tensor.axes.items()), p.tensor.dtype, p.memory, p.space.levels)
            for p in places[n]
        )
        for n in (*op.inputs, *op.outputs)
    )
    op_sig = (
        op.id, op.packets, op.fused, op.kind.value, op.monoid.op if op.monoid else None,
        op.collective.value if op.collective else None, op.local, op.buffers, op.inputs,
        op.outputs, op.reduce_axes, op.dtype, op.method.value if op.method else None,
        tuple(m.value for m in op.methods), op.sequence, op.shifts, op.stage,
        int(op.stages) if op.stages is not None else None, op.linear, op.sfu,
        tuple((k, v.levels) for k, v in sorted(op.ports.items())),
        tuple((k, v.value) for k, v in sorted(op.routes.items())), op.loop, op.phase,
        tuple(sorted(op.carry.items())), tuple(sorted(op.strip.items())),
        tuple(sorted(op.windows.items())), tuple(sorted(op.offsets.items())),
        tuple((k, v.model_dump_json()) for k, v in sorted(op.port_partitions.items())),
    )  # fmt: skip
    key: ChoiceKey = (op_sig, order, False, rows)
    if (hit := cache.get(key)) is not None:
        return hit
    result = tuple(Choices(limits, op, order).generate(places, False))
    cache[key] = result
    return result


def plan_key(
    tensors: list[Tensor[Undecided]], ops: list[Op[Undecided]], tile: Factors, step: Factors
) -> PlanKey:
    return (
        tuple(
            (
                t.id,
                t.memory,
                t.dtype,
                t.space.levels if t.space else None,
                tuple(
                    (
                        tuple(p.chip.items()), tuple(p.cluster.items()),
                        tuple(p.slice.items()), tuple(p.lane.items()), p.order,
                    )
                    for p in t.partitions
                ),
            )
            for t in tensors
        ),
        tuple(
            (
                op.id,
                op.method.value if op.method else None,
                tuple(m.value for m in op.methods),
                op.packets,
                tuple((k, v.value) for k, v in sorted(op.routes.items())),
                op.sequence,
                op.phase,
            )
            for op in ops
        ),
        tuple(tile.items()),
        tuple(step.items()),
    )  # fmt: skip


def cached_groups(
    items: tuple[list[Tensor[Undecided]], list[Op[Undecided]]],
    tile: Factors,
    loop: Loop[Undecided],
    limits: Limits,
    combine: Frontier | None,
) -> tuple[Prepared, dict[tuple[str, Layout], Layout]] | None:
    """Computes or retrieves cached candidate groups and service tables for one tile."""
    tensors, ops = items
    prepared = combine.prepared if combine else None
    choices = combine.choices if combine else None
    pkey = plan_key(tensors, ops, tile, loop.step) if prepared is not None else None
    if prepared is not None and pkey is not None and pkey in prepared:
        hit = prepared[pkey]
        return (hit, {}) if hit is not None else None
    places: dict[str, tuple[Placement, ...]] = {}
    full: dict[tuple[str, Layout], Layout] = {}
    window = {n for op in ops if op.phase == "window" for n in (*op.inputs, *op.outputs)}
    for t in tensors:
        shape = tile if t.id in window else tile | loop.step
        local = t.model_copy(update={"axes": {a: shape.get(a, n) for a, n in t.axes.items()}})
        if t.memory == MemorySpace.HBM:
            projected: list[Placement] = []
            for p in limits.options(t):
                if placement := project(p, local, limits):
                    full[t.id, placement.space] = p.space
                    projected.append(placement)
            places[t.id] = tuple(projected)
        else:
            places[t.id] = limits.options(local)
        if not places[t.id]:
            if prepared is not None and pkey is not None:
                prepared[pkey] = None
            return None
    groups: list[tuple[Candidate, ...]] = []
    for i, op in enumerate(ops):
        if not (group := op_choices(limits, op, i, places, choices)):
            if prepared is not None and pkey is not None:
                prepared[pkey] = None
            return None
        groups.append(group)
    services = {r.items: r.service(limits.machine) for group in groups for r in group}
    result = Prepared(tuple(groups), services)
    if prepared is not None and pkey is not None:
        prepared[pkey] = result
    return result, full


def full_spaces(
    tensors: list[Tensor[Undecided]],
    tile: Factors,
    loop: Loop[Undecided],
    ops: list[Op[Undecided]],
    limits: Limits,
) -> dict[tuple[str, Layout], Layout]:
    """Recovers full-extent HBM layouts for yielded blocks when local placements were cached."""
    full: dict[tuple[str, Layout], Layout] = {}
    window = {n for op in ops if op.phase == "window" for n in (*op.inputs, *op.outputs)}
    for t in tensors:
        if t.memory != MemorySpace.HBM:
            continue
        shape = tile if t.id in window else tile | loop.step
        local = t.model_copy(update={"axes": {a: shape.get(a, n) for a, n in t.axes.items()}})
        for p in limits.options(t):
            if placement := project(p, local, limits):
                full[t.id, placement.space] = p.space
    return full


def tile_plans(
    region: Region, loop: Loop[Undecided], point: Factors, limits: Limits, split: Factors
) -> tuple[Plan[Undecided], ...]:
    """Generates deduplicated projected tile plans matching `point`."""
    seen: set[str] = set()
    built: list[Plan[Undecided]] = []
    for stage in region.stages(loop):
        if any(t.axes[a] != point[a] for t in stage.tensors for a in t.axes.keys() & point.keys()):
            continue
        for p in Projection(stage, limits, region.common, split).layouts():
            key = p.model_dump_json()
            if key not in seen:
                seen.add(key)
                built.append(p)
    return tuple(built)


def rebind_plan(plan: Plan[Undecided], point: Factors) -> Plan[Undecided]:
    """Updates runtime axis extents on a cached tile plan without recomputing layouts."""
    tensors = tuple(
        t.model_copy(update={"axes": t.axes | {a: point[a] for a in t.axes.keys() & point.keys()}})
        if t.axes.keys() & point.keys()
        else t
        for t in plan.tensors
    )
    return plan.model_copy(update={"tensors": tensors})


def rebind_tensors(
    tensors: dict[str, Tensor[Decided]], point: Factors, limits: Limits
) -> dict[str, Tensor[Decided]]:
    """Updates runtime axis extents and HBM layouts on cached block tensors."""
    updated: dict[str, Tensor[Decided]] = {}
    for name, t in tensors.items():
        if any(t.axes[a] != point[a] for a in t.axes.keys() & point.keys()):
            axes = {a: point.get(a, n) for a, n in t.axes.items()}
            space = limits.partition(axes, Partition()) if t.memory == MemorySpace.HBM else t.space
            updated[name] = t.model_copy(update={"axes": axes, "space": space})
        else:
            updated[name] = t
    return updated
