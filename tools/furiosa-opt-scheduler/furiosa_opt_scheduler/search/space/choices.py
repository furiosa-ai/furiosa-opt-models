from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import prod

from ...cost.transfer_synth import Boundary
from ...ir import mapping as mp
from ...ir import work
from ...ir.plan import Decided, Kind, Method, Op, PlanError, Undecided
from ...ir.work import MemorySpace as Mem
from .legality import Limits, Placement
from .resources import Candidate, Resources

__all__ = ["Choices"]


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
                    (op.sequence,)
                    if op.sequence
                    else tuple(mp.Shift(axis=order, offset=k) if k else order for k in op.shifts)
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
                    fixed = Op[Decided].model_validate(
                        op.model_copy(
                            update={"method": method, "sequence": seq, "routes": routes}
                        ).model_dump()
                    )
                    yield Candidate(fixed, inputs, outputs, items, resources)

    def methods(
        self, inputs: tuple[Placement, ...], outputs: tuple[Placement, ...]
    ) -> Iterator[tuple[Method, tuple[work.Item, ...], dict[str, Method]]]:
        op = self.op
        machine = self.limits.machine
        out = outputs[0]

        ports = {p.tensor.id: p for p in (*inputs, *outputs)}

        def load(p: Placement, write: bool, target: Placement) -> work.Hbm:
            window = op.windows.get(p.tensor.id)
            if window:
                target = ports[window]
            volume = target.volume if window else p.volume
            direction = (
                work.HbmDirection.WRITE
                if write
                else work.HbmDirection.GATHER
                if op.kind == Kind.INDEX and not window
                else work.HbmDirection.READ
            )
            return work.Hbm(
                op.id,
                volume,
                min(p.per_slice, target.per_slice),
                direction,
                work.Engine.TDMA,
                active_slices=target.slices if target.memory != Mem.HBM else machine.chip.slices,
                replicas=max(1, target.per_slice * target.slices // volume)
                if (window or target.tensor.axes == p.tensor.axes) and not write
                else 1,
            )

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
                        yield Method.TDMA, (load(hbm, write, dm),), {}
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
        if op.kind == Kind.REDUCE and not self.limits.reduces(inputs[0], out, op.reduce_axes):
            return
        for p in inputs:
            name = p.tensor.id
            same = p.tensor.axes == out.tensor.axes and p.memory == out.memory == Mem.DM
            port = op.ports.get(name, out.space if same else p.space)
            if name in op.port_partitions:
                target = self.limits.partition(p.tensor.axes, op.port_partitions[name])
                if target is None:
                    return
                port = target
            offers.append(routes(p, Placement(p.tensor, p.memory, port)))
        chip = out.space.chip
        count = (prod(sizes.values()) if op.kind != Kind.INDEX else out.tensor.elements) // (
            chip.allocated(out.tensor.axes) if chip.axes() else 1
        )
        slices = max(p.slices for p in (*inputs, *outputs))
        if slices == 1 and all(p.memory == Mem.HBM for p in (*inputs, *outputs)):
            slices = machine.chip.slices
        inter = any(p.space.slice.axes().intersection(op.reduce_axes) for p in inputs)
        for edges in product(*(offer.items() for offer in offers)):
            before = tuple(load(p, False, out) for p in inputs if p.memory == Mem.HBM)
            turns = tuple(item for _, items in edges for item in items)
            after = tuple(load(p, True, inputs[0]) for p in outputs if p.memory == Mem.HBM)
            if op.windows and not turns and op.method in (None, Method.TDMA):
                yield (
                    Method.TDMA,
                    before + after,
                    {name: m for name, (m, _) in zip(op.inputs, edges, strict=True)},
                )
                continue
            for unit in work.ComputeUnit:
                body: work.Item
                prefix = before + turns
                method = Method(unit.value)
                match op.kind:
                    case Kind.CONTRACT:
                        if len(inputs) != 2 or any(
                            p.memory == Mem.VRF for p in (*inputs, *outputs)
                        ):
                            continue
                        regs = [p for p in inputs if p.memory == Mem.TRF]
                        if len(regs) > 1:
                            continue
                        fetch = None
                        if regs and len(turns) == 1 and isinstance(turns[0], work.Switch):
                            fetch = turns[0]
                            if fetch.unit != unit:
                                continue
                            prefix = before
                            method = Method(f"Switch<{unit.value}>")
                        packets = 0
                        if fetch and fetch.slice_bytes and fetch.slice1 and fetch.slice0:
                            width = machine.chip.cluster.switch.packet_bytes
                            packets = fetch.slice_bytes // width * fetch.slice1 * fetch.slice0
                        rows = machine.chip.cluster.pe.tu.dpe.mac_rows
                        reads = inputs[0].tensor.dtype.byte_size((count + rows - 1) // rows)
                        body = work.Dpe(
                            op.id,
                            count,
                            inputs[0].tensor.dtype,
                            unit,
                            active_slices=slices,
                            inter_slice=inter,
                            fetch=fetch,
                            fetch_packets=packets,
                            read_bytes=reads,
                        )
                        if not regs:
                            reg = inputs[0]
                            if any(
                                a not in reg.tensor.axes or a in op.reduce_axes or sizes[a] % n
                                for a, n in op.strip.items()
                            ):
                                continue
                            parts = prod(sizes[a] // n for a, n in op.strip.items())
                            size, tail = divmod(reg.per_slice, parts)
                            if tail or size % 8 or size > machine.chip.cluster.pe.sram.trf // 2:
                                continue
                            fill = work.Sram(
                                op.id,
                                size * slices,
                                max(1, slices // machine.chip.cluster.pe.slices),
                                False,
                                slice_bytes=size,
                                unit=work.ComputeUnit.SUB,
                            )
                            body = work.Dpe(
                                op.id,
                                count // parts,
                                reg.tensor.dtype,
                                unit,
                                active_slices=slices,
                                inter_slice=inter,
                                read_bytes=reads // parts,
                            )
                            prefix += (fill, body) * (parts - 1) + (fill,)
                        elif op.strip:
                            continue
                    case Kind.POINTWISE | Kind.REDUCE | Kind.INDEX:
                        if any(p.memory == Mem.TRF for p in (*inputs, *outputs)):
                            continue
                        body = work.Ve(
                            op.id,
                            count,
                            sum(p.memory == Mem.VRF for p in inputs),
                            unit,
                            dtype=op.dtype,
                            slice_ops=(count + slices - 1) // slices,
                            reduce_stages=len(op.reduce_axes),
                            inter_slice=inter,
                            linear_stages=op.linear,
                            sfu_ops=op.sfu,
                            commit_bytes=out.per_slice
                            if out.memory != Mem.HBM
                            else out.volume // slices,
                        )
                yield (
                    method,
                    (*prefix, body, *after),
                    {name: m for name, (m, _) in zip(op.inputs, edges, strict=True)},
                )
