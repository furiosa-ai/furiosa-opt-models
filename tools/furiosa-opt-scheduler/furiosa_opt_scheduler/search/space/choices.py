from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import product
from math import prod

from ...cost.logical import access
from ...cost.transfer_synth import Boundary
from ...ir import work
from ...ir.plan import Collective, Decided, Kind, Method, Op, PlanError, Undecided
from ...ir.work import MemorySpace as Mem
from .contraction import Contraction
from .legality import Limits, Placement
from .operands import joins, operand
from .packets import orders, vector
from .resources import Candidate, Resources, Service
from .scatter import all_to_all, exchange

__all__ = ["Choices"]


@dataclass(frozen=True, slots=True)
class Choices:
    limits: Limits
    op: Op[Undecided]
    order: int

    def generate(
        self, places: dict[str, tuple[Placement, ...]], storage: bool = False
    ) -> Iterator[Candidate]:
        op = self.op
        for row in product(*(places[n] for n in (*op.inputs, *op.outputs))):
            inputs, outputs = row[: len(op.inputs)], row[len(op.inputs) :]
            for method, items, routes in self.methods(inputs, outputs):
                if op.methods and method not in op.methods:
                    continue
                if op.method and method != op.method or not op.routes.items() <= routes.items():
                    continue
                peak = sum(
                    p.dm
                    if p.memory != Mem.HBM or op.kind == Kind.TRANSFER
                    else p.slices * p.per_slice
                    for p in (inputs if op.kind == Kind.VIEW else row)
                )
                for order, issued in orders(op, inputs, outputs, items, self.limits.machine.chip):
                    resources = Resources.measure(issued, self.limits.machine, peak)
                    commands = tuple(Service.of(item, self.limits.machine) for item in issued)
                    for seq in op.priorities(self.order):
                        fixed = Op[Decided].model_validate(
                            op.model_dump()
                            | {
                                "method": method,
                                "sequence": seq,
                                "routes": routes,
                                "packets": order,
                            }
                        )
                        candidate = Candidate(fixed, inputs, outputs, issued, resources, commands)
                        yield candidate
                        double = op.kind == Kind.TRANSFER and op.shifts == (0,)
                        if storage and not op.sequence and double:
                            yield replace(candidate, op=fixed.model_copy(update={"buffers": 2}))

    def methods(
        self, inputs: tuple[Placement, ...], outputs: tuple[Placement, ...]
    ) -> Iterator[tuple[Method, tuple[work.Item, ...], dict[str, Method]]]:
        op = self.op
        machine = self.limits.machine
        out = outputs[0]
        if op.kind == Kind.VIEW:
            if inputs[0].contains(out, op.offsets):
                yield Method.IDENTITY, (), {}
            return

        ports = {p.tensor.id: p for p in (*inputs, *outputs)}

        def load(p: Placement, write: bool, target: Placement) -> tuple[work.Hbm, ...]:
            window = p.tensor.id in op.windows
            view = ports[access(op, p.tensor.id)]
            if window:
                target = view
            volume = view.volume
            gather = op.kind == Kind.GATHER and p.tensor.id == op.inputs[0]
            direction = work.HbmDirection.WRITE if write else work.HbmDirection.READ
            if gather:
                direction = work.HbmDirection.GATHER
            active = target.slices if target.memory != Mem.HBM else machine.chip.slices
            replicas = (
                max(1, target.per_slice * target.slices // volume)
                if (window or target.tensor.axes == p.tensor.axes) and not write
                else 1
            )
            primary = work.Hbm(
                op.id,
                volume,
                min(p.per_slice, target.per_slice),
                direction,
                work.Engine.TDMA,
                requests=inputs[1].tensor.elements if gather else None,
                active_slices=active,
                replicas=replicas,
            )
            scale_vol = (
                0 if write else view.tensor.dtype.scale_bytes(volume * 8 // view.tensor.dtype.bits)
            )
            if not scale_vol:
                return (primary,)
            scale = work.Hbm(
                op.id,
                max(8, scale_vol),
                max(8, min(p.per_slice, target.per_slice) // 8),
                direction,
                work.Engine.TDMA,
                active_slices=active,
                replicas=replicas,
            )
            return (primary, scale)

        if op.collective:
            if op.collective == Collective.ALL_TO_ALL:
                handled, found = all_to_all(op, inputs[0], out, machine, load)
                if handled:
                    yield from found
                    return
            elif out.memory != Mem.HBM:
                yield from exchange(op, out, machine)
                return

        def routes(p: Placement, target: Placement) -> dict[Method, tuple[work.Item, ...]]:
            t = p.tensor
            boundary = Boundary(t.id, t.dtype, t.axes, t.volume)
            if not self.limits.is_legal(target):
                return {}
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
            for item in src.moves(out, machine, op.id):
                yield Method(item.engine.value), (item,), {}
            if src.memory != out.memory:
                if {src.memory, out.memory} == {
                    Mem.DM,
                    Mem.HBM,
                } and src.space.chip == out.space.chip:
                    write = out.memory == Mem.HBM
                    hbm, dm = (out, src) if write else (src, out)
                    if hbm.per_slice % 8 == 0 and dm.per_slice % 8 == 0:
                        yield Method.TDMA, load(hbm, write, dm), {}
                return
            for method, items in routes(src, out).items():
                if op.collective and not (
                    len(items) == 1
                    and isinstance(items[0], work.Link)
                    and items[0].kind.value == op.collective.value
                ):
                    continue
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
        packed = op.kind == Kind.CONTRACT and len(outputs) == 2 and len(op.fused) == 1
        if op.kind not in (Kind.GATHER, Kind.ROUTE, Kind.SCATTER) and any(
            p.tensor.axes != {a: n for a, n in sizes.items() if a not in op.reduce_axes}
            for p in (outputs[:1] if packed else outputs)
        ):
            raise PlanError(f"{op.id}: output axes do not match operation")
        if any(p.space.chip != out.space.chip for p in outputs[1:]):
            return
        for p in inputs:
            target = operand(op, p, out, self.limits)
            if not target:
                return
            ports[p.tensor.id] = target
        if not joins(op, tuple(ports[n] for n in op.inputs), outputs, self.limits):
            return
        offers = [routes(p, ports[p.tensor.id]) for p in inputs]
        chips = max(p.tensor.volume // p.volume for p in ports.values())
        count = (
            out.tensor.elements if op.kind in (Kind.GATHER, Kind.ROUTE) else prod(sizes.values())
        ) // chips
        slices = max(p.workers for p in ports.values())
        if slices == 1 and all(p.memory == Mem.HBM for p in (*inputs, *outputs)):
            slices = machine.chip.slices
        for edges in product(*(offer.items() for offer in offers)):
            before = tuple(it for p in inputs if p.memory == Mem.HBM for it in load(p, False, out))
            turns = tuple(item for _, items in edges for item in items)
            after = tuple(
                it for p in outputs if p.memory == Mem.HBM for it in load(p, True, inputs[0])
            )
            if op.windows:
                if turns or op.method not in (None, Method.TDMA):
                    continue
                yield (
                    Method.TDMA,
                    before + after,
                    {name: m for name, (m, _) in zip(op.inputs, edges, strict=True)},
                )
                continue
            dpe = machine.chip.cluster.pe.tu.dpe
            for unit in (dpe.unit,) if op.kind == Kind.CONTRACT else work.ComputeUnit:
                match op.kind:
                    case Kind.CONTRACT:
                        dot = Contraction(
                            machine.chip, op, tuple(ports[n] for n in op.inputs), outputs, slices
                        )
                        for label, issued in dot.forms(count, sizes, turns):
                            yield (
                                label,
                                (*before, *issued, *after),
                                {n: m for n, (m, _) in zip(op.inputs, edges, strict=True)},
                            )
                        continue
                    case (
                        Kind.POINTWISE
                        | Kind.REDUCE
                        | Kind.GATHER
                        | Kind.SCATTER
                        | Kind.ROUTE
                        | Kind.TRANSPOSE
                    ):
                        # A switched operand has no buffer, so the command that switches it uses it.
                        if any(p.memory == Mem.TRF for p in (*inputs, *outputs)) or any(
                            isinstance(t, work.Switch) and t.unit != unit for t in turns
                        ):
                            continue
                        body = vector(op, ports, unit, count, slices)
                yield (
                    Method(unit.value),
                    (*before, *turns, body, *after),
                    {name: m for name, (m, _) in zip(op.inputs, edges, strict=True)},
                )
