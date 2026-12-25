from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import prod

from ...cost.events import Event, EventGraph
from ...cost.transfer_synth import Boundary
from ...ir import OpId, work
from ...ir import mapping as mp
from ...ir.plan import Decided, Kind, Method, Op, Plan, PlanError, Tensor, Undecided
from ...ir.work import MemorySpace as Mem
from .legality import Limits, Placement
from .resources import Candidate, Resources

__all__ = ["Choices", "realize"]


@dataclass(frozen=True, slots=True)
class Choices:
    limits: Limits
    op: Op[Undecided]
    order: int

    def generate(self, places: dict[str, tuple[Placement, ...]]) -> Iterator[Candidate]:
        op = self.op
        for row in product(*(places[n] for n in (*op.inputs, *op.outputs))):
            inputs, outputs = row[: len(op.inputs)], row[len(op.inputs) :]
            for method, items, routes in self.methods(inputs, outputs):
                if op.method and method != op.method or not op.routes.items() <= routes.items():
                    continue
                order = mp.At(index=self.order)
                sequences = (
                    (op.sequence,) if op.sequence else (order, mp.Shift(axis=order, offset=-2))
                )
                peak = sum(
                    p.dm
                    if p.memory != Mem.HBM or op.kind == Kind.TRANSFER
                    else p.slices * p.per_slice
                    for p in row
                )
                resources = Resources.measure(items, self.limits.machine, peak)
                for seq in sequences:
                    if not isinstance(seq, mp.At) and not (
                        isinstance(seq, mp.Shift) and isinstance(seq.axis, mp.At)
                    ):
                        raise PlanError(f"{op.id}: expected At(order) with optional Shift")
                    fixed = Op[Decided](
                        id=op.id,
                        kind=op.kind,
                        inputs=op.inputs,
                        outputs=op.outputs,
                        reduce_axes=op.reduce_axes,
                        dtype=op.dtype,
                        stage=op.stage,
                        ports=op.ports,
                        method=method,
                        sequence=seq,
                        routes=routes,
                    )
                    yield Candidate(fixed, inputs, outputs, items, resources)

    def methods(
        self, inputs: tuple[Placement, ...], outputs: tuple[Placement, ...]
    ) -> Iterator[tuple[Method, tuple[work.Item, ...], dict[str, Method]]]:
        op = self.op
        machine = self.limits.machine
        out = outputs[0]

        def load(p: Placement, write: bool) -> work.Hbm:
            direction = (
                work.HbmDirection.WRITE
                if write
                else work.HbmDirection.GATHER
                if op.kind == Kind.INDEX
                else work.HbmDirection.READ
            )
            return work.Hbm(
                op.id,
                p.tensor.volume,
                p.per_slice,
                direction,
                work.Engine.TDMA,
                active_slices=p.slices,
            )

        def routes(p: Placement, target: Placement) -> dict[Method, tuple[work.Item, ...]]:
            t = p.tensor
            if not self.limits.is_legal(target):
                return {}
            boundary = Boundary(t.id, t.dtype, t.axes, t.volume)
            return boundary.routes(p.space, target.space, machine)

        if op.kind == Kind.TRANSFER:
            src = inputs[0]
            if (
                len(inputs) != 1
                or len(outputs) != 1
                or src.tensor.axes != out.tensor.axes
                or src.tensor.dtype != op.dtype
            ):
                raise PlanError(f"{op.id}: transfer requires matching tensor types")
            if src.memory != out.memory:
                if {src.memory, out.memory} == {
                    Mem.DM,
                    Mem.HBM,
                } and src.space.chip == out.space.chip:
                    write = out.memory == Mem.HBM
                    yield Method.TDMA, (load(out if write else src, write),), {}
                return
            for method, items in routes(src, out).items():
                if (
                    method == Method.IDENTITY
                    or src.memory == Mem.DM
                    or src.space.chip != out.space.chip
                ):
                    yield method, items, {}
            return
        sizes: dict[str, int] = {}
        for p in inputs:
            for axis, n in p.tensor.axes.items():
                if sizes.setdefault(axis, n) != n:
                    raise PlanError(f"{op.id}: inconsistent axis {axis}")
        if op.kind != Kind.INDEX and any(
            p.tensor.axes != {a: n for a, n in sizes.items() if a not in op.reduce_axes}
            for p in outputs
        ):
            raise PlanError(f"{op.id}: output axes do not match operation")
        offers: list[dict[Method, tuple[work.Item, ...]]] = []
        for p in inputs:
            port = op.ports.get(
                p.tensor.id, out.space if p.tensor.axes == out.tensor.axes else p.space
            )
            offers.append(routes(p, Placement(p.tensor, p.memory, port)))
        count = prod(sizes.values()) if op.kind != Kind.INDEX else out.tensor.elements
        for edges in product(*(offer.items() for offer in offers)):
            before = tuple(load(p, False) for p in inputs if p.memory == Mem.HBM) + tuple(
                item for _, items in edges for item in items
            )
            after = tuple(load(p, True) for p in outputs if p.memory == Mem.HBM)
            for unit in work.ComputeUnit:
                body: work.Item
                match op.kind:
                    case Kind.CONTRACT:
                        if len(inputs) != 2 or any(
                            p.per_slice > machine.chip.cluster.pe.sram.trf // 2 for p in inputs
                        ):
                            continue
                        body = work.Dpe(op.id, count, op.dtype, unit, active_slices=out.slices)
                    case Kind.POINTWISE | Kind.REDUCE | Kind.INDEX:
                        if any(p.memory == Mem.TRF for p in (*inputs, *outputs)):
                            continue
                        body = work.Ve(
                            op.id,
                            count,
                            len(inputs),
                            unit,
                            dtype=op.dtype,
                            slice_ops=(count + out.slices - 1) // out.slices,
                            reduce_stages=len(op.reduce_axes),
                            commit_bytes=out.per_slice,
                        )
                yield (
                    Method(unit.value),
                    (*before, body, *after),
                    {name: m for name, (m, _) in zip(op.inputs, edges, strict=True)},
                )


def realize(
    source: Plan[Undecided], rows: tuple[Candidate, ...], limits: Limits
) -> tuple[Plan[Decided], EventGraph] | None:
    placements: dict[str, Placement] = {}

    def priority(row: Candidate) -> int:
        seq = row.op.sequence
        if isinstance(seq, mp.Shift) and isinstance(seq.axis, mp.At):
            return seq.axis.index + seq.offset
        assert isinstance(seq, mp.At)
        return seq.index

    ordered = sorted(rows, key=priority)
    remaining = {n for row in rows for n in row.op.outputs}
    deps: dict[str, tuple[int, ...]] = {}
    events: list[Event] = []
    edges: list[tuple[int, int]] = []
    lives: dict[str, list[int]] = {}
    for i, row in enumerate(ordered):
        if remaining.intersection(row.op.inputs):
            return None
        remaining.difference_update(row.op.outputs)
        for p in (*row.inputs, *row.outputs):
            if placements.setdefault(p.tensor.id, p) != p:
                return None
            lives.setdefault(p.tensor.id, [0 if p in row.inputs else i, i])[1] = i
        prior = tuple(dict.fromkeys(k for n in row.op.inputs for k in deps.get(n, ())))
        for item in row.items:
            idx = len(events)
            edges.extend((j, idx) for j in prior)
            events.append(Event(OpId(i), (), item, (row.op.stage or row.op.id,)))
            prior = (idx,)
        for name in row.op.outputs:
            deps[name] = prior
    peak = 0
    for i, row in enumerate(ordered):
        active = [placements[n] for n, (a, b) in lives.items() if a <= i <= b]
        scratch = [
            p
            for p in (*row.inputs, *row.outputs)
            if p.memory == Mem.HBM and row.op.kind != Kind.TRANSFER
        ]
        dm = [p for p in active if p.memory == Mem.DM] + scratch
        peak = max(peak, sum(p.per_slice * p.slices for p in dm))
        sram = limits.machine.chip.cluster.pe.sram
        if not limits.fits(peak) or sum(p.per_slice for p in dm) > limits.compiler.slice_dm_limit(
            limits.machine
        ):
            return None
        if (
            sum(p.per_slice for p in active if p.memory == Mem.TRF) > sram.trf
            or sum(p.per_slice for p in active if p.memory == Mem.VRF) > sram.vrf
        ):
            return None
    ends = {e.op_id: i for i, e in enumerate(events)}
    starts = {e.op_id: i for i, e in reversed(list(enumerate(events)))}
    for i, row in enumerate(ordered):
        first = starts.get(OpId(i))
        if first is None:
            continue
        for j, previous in enumerate(ordered[:i]):
            last = ends.get(OpId(j))
            if last is None:
                continue
            released = {
                p.memory
                for p in (*previous.inputs, *previous.outputs)
                if lives[p.tensor.id][1] == j
            }
            allocated = {p.memory for p in row.outputs}
            if any(p.memory == Mem.HBM for p in (*previous.inputs, *previous.outputs)):
                released.add(Mem.DM)
            if any(p.memory == Mem.HBM for p in (*row.inputs, *row.outputs)):
                allocated.add(Mem.DM)
            if (released & allocated) - {Mem.HBM}:
                edges.append((last, first))
    tensors = tuple(
        Tensor[Decided](
            id=t.id,
            axes=t.axes,
            dtype=t.dtype,
            memory=placements[t.id].memory,
            space=placements[t.id].space,
        )
        for t in source.tensors
    )
    plan = Plan[Decided](chips=source.chips, tensors=tensors, ops=tuple(r.op for r in rows))
    return plan, EventGraph(tuple(events), tuple(edges), work.Memory(dm=peak))
