from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

from ...ir.graph import Order
from ...ir.plan import (
    Collective,
    Decided,
    Kind,
    Layout,
    Loop,
    Op,
    Plan,
    PlanError,
    Tensor,
    Undecided,
)
from ...ir.work import MemorySpace as Mem
from .legality import Limits
from .tiles import Block, blocks

__all__ = ["Transition", "Path", "Boundary", "regions"]
Boundary = frozenset[tuple[str, Layout]]


def rename(op: Op[Undecided], names: dict[str, str]) -> Op[Undecided]:
    def name(n: str) -> str:
        return names.get(n, n)

    return op.model_copy(
        update={
            "inputs": tuple(map(name, op.inputs)),
            "ports": {name(n): v for n, v in op.ports.items()},
            "routes": {name(n): v for n, v in op.routes.items()},
            "port_partitions": {name(n): v for n, v in op.port_partitions.items()},
            "windows": {name(n): name(v) for n, v in op.windows.items()},
        }
    )


@dataclass(frozen=True, slots=True)
class Transition:
    tensor: Tensor[Undecided]
    src: Layout
    dst: Layout

    @property
    def output(self) -> str:
        return f"{self.tensor.id}_reshard"

    def plan(self, limits: Limits) -> Plan[Undecided]:
        axis, extent = next(iter(self.tensor.axes.items()))
        loop = Loop[Undecided](
            id=f"{self.output}_move", axis=axis, sizes={axis: (extent,)}, tile={axis: extent}
        )
        collective = None
        if self.src.chip.axes():
            collective = Collective.ALL_TO_ALL if self.dst.chip.axes() else Collective.ALL_GATHER
        move = Op[Undecided](
            id=loop.id,
            loop=loop.id,
            kind=Kind.TRANSFER,
            inputs=(self.tensor.id,),
            outputs=(self.output,),
            dtype=self.tensor.dtype,
            reduce_axes=(),
            method=None,
            sequence=None,
            collective=collective,
        )
        src = self.tensor.model_copy(update={"memory": Mem.HBM, "space": self.src})
        dst = src.model_copy(update={"id": self.output, "space": self.dst})
        return Plan[Undecided](
            chips=limits.machine.chips, tensors=(src, dst), ops=(move,), loops=(loop,)
        )

    def price(self, limits: Limits) -> Block | None:
        plan = self.plan(limits)
        return min(blocks(plan, plan.loops[0], limits), key=lambda b: b.cost, default=None)

    def check(self, limits: Limits, loop: Loop[Undecided], rows: Order) -> None:
        expected = self.plan(limits)
        if (
            self.src.chip == self.dst.chip
            or expected.loops != (loop,)
            or len(rows) != 1
            or rows[0].model_copy(update={"method": None, "sequence": None}) != expected.ops[0]
        ):
            raise PlanError("invalid shard transition")


def regions(
    plan: Plan[Undecided], logical: Plan[Undecided], limits: Limits
) -> list[Plan[Undecided]]:
    tensors = {t.id: t for t in plan.tensors}
    original = {t.id for t in logical.tensors}
    pending = {o.id for o in logical.ops}
    aliases: dict[str, str] = {}
    result: list[Plan[Undecided]] = []
    for loop in plan.loops:
        rows = tuple(o for o in plan.ops if o.loop == loop.id)
        names = {n for o in rows for n in (o.id, *o.fused)} & pending
        if not names:
            op = rows[0]
            a, b = tensors[op.inputs[0]], tensors[op.outputs[0]]
            if (
                a.memory != Mem.HBM
                or b.memory != Mem.HBM
                or not a.space
                or not b.space
                or a.id not in original | aliases.keys()
                or b.id in original
                or (a.axes, a.dtype) != (b.axes, b.dtype)
            ):
                raise PlanError("invalid shard boundary")
            Transition(a, a.space, b.space).check(limits, loop, rows)
            aliases[b.id] = aliases.get(a.id, a.id)
            continue
        pending.difference_update(names)
        used = {n for o in rows for n in (*o.inputs, *o.outputs)}
        values = tuple(tensors[n].model_copy(update={"id": aliases.get(n, n)}) for n in used)
        result.append(
            Plan[Undecided](
                chips=plan.chips,
                tensors=values,
                ops=tuple(rename(o, aliases) for o in rows),
                loops=(loop,),
            )
        )
    if pending or aliases.keys() - {n for o in plan.ops for n in o.inputs}:
        raise PlanError("incomplete graph or unused transition")
    return result


class Path(NamedTuple):
    cost: int
    blocks: list[Block]
    aliases: dict[str, str]

    def connect(self, live: Boundary, block: Block, limits: Limits) -> Path | None:
        aliases = self.aliases.copy()
        moves: list[Block] = []
        values: dict[str, Tensor[Decided]] = {}
        for name, src in sorted(live):
            if name not in block.tensors:
                continue
            tensor = block.tensors[name]
            dst = tensor.space
            assert dst
            if src != dst:
                value = Tensor[Undecided](
                    id=aliases.get(name, name),
                    axes=tensor.axes,
                    dtype=tensor.dtype,
                    memory=Mem.HBM,
                    space=src,
                )
                edge = Transition(value, src, dst)
                move = edge.price(limits)
                if not move:
                    return None
                aliases[name] = edge.output
                moves.append(move)
        if aliases.keys() & block.tensors.keys():
            for name, tensor in block.tensors.items():
                key = aliases.get(name, name)
                values[key] = tensor.model_copy(update={"id": key})
            rows = tuple(replace(r, op=rename(r.op, aliases)) for r in block.rows)
            block = replace(block, rows=rows, tensors=values)
        cost = self.cost + block.cost + sum(m.cost for m in moves)
        return Path(cost, [*self.blocks, *moves, block], aliases)
