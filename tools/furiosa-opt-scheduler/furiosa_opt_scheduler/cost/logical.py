from __future__ import annotations

from math import prod

from ..ir.plan import Kind, Op, Plan, Tensor, Undecided
from ..ir.schema import StrictModel
from ..ir.work import MemorySpace
from ..machine import Machine

__all__ = ["Floor", "access", "compulsory"]


def access(op: Op[Undecided], name: str) -> str:
    return op.windows.get(name, name)


def compulsory(plan: Plan[Undecided]) -> dict[str, Tensor[Undecided]]:
    tensors = {t.id: t for t in plan.tensors}
    reads: dict[str, Tensor[Undecided]] = {}
    for op in plan.ops:
        names = (*op.inputs, *op.outputs)
        if op.kind == Kind.VIEW or (
            op.kind == Kind.TRANSFER and all(tensors[n].memory == MemorySpace.HBM for n in names)
        ):
            continue
        for name in names:
            if tensors[name].memory != MemorySpace.HBM:
                continue
            if op.kind == Kind.GATHER and name == op.inputs[0]:
                continue
            view = tensors[access(op, name)]
            if name not in reads or reads[name].volume < view.volume:
                reads[name] = view
    return reads


class Floor(StrictModel):
    array_us: float
    vector_us: float
    hbm_us: float

    @property
    def us(self) -> float:
        return max(self.array_us, self.vector_us, self.hbm_us)

    @classmethod
    def of(cls, plan: Plan[Undecided], repeat: int = 1) -> Floor:
        chip = Machine(chips=plan.chips).chip
        tu = chip.cluster.pe.tu
        tensors = {t.id: t for t in plan.tensors}
        array = vector = 0.0
        for op in plan.ops:
            if op.windows:
                continue
            shape = {a: n for name in op.inputs for a, n in tensors[name].axes.items()}
            count = prod(shape.values())
            match op.kind:
                case Kind.CONTRACT:
                    dpe = tu.dpe
                    cols = dpe.fp8_cols if tensors[op.inputs[0]].dtype.bits <= 8 else dpe.bf16_cols
                    array += count / (dpe.mac_rows * cols)
                case (
                    Kind.POINTWISE
                    | Kind.REDUCE
                    | Kind.GATHER
                    | Kind.ROUTE
                    | Kind.SCATTER
                    | Kind.TRANSPOSE
                ):
                    if op.kind in (Kind.GATHER, Kind.ROUTE):
                        count = tensors[op.outputs[0]].elements
                    ve = tu.ve
                    vector += count * max(
                        op.linear / ve.ways_for(op.dtype.bits),
                        op.sfu / ve.sfu_ops_per_cycle,
                        len(op.reduce_axes) / ve.reduce_ops_per_cycle,
                    )
                case Kind.VIEW | Kind.TRANSFER:
                    continue
        scale = repeat * 1e6 / (plan.chips * chip.slices * chip.tcp_clock)
        volume = sum(t.volume for t in compulsory(plan).values())
        return cls(
            array_us=array * scale,
            vector_us=vector * scale,
            hbm_us=volume * repeat * 1e6 / (chip.hbm.peak * plan.chips),
        )
