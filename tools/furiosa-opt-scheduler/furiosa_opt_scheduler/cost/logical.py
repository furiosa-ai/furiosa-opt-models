from __future__ import annotations

from math import prod

from ..ir.plan import Kind, Plan, Undecided
from ..ir.schema import StrictModel
from ..ir.work import MemorySpace
from ..machine import Machine

__all__ = ["Floor"]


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
        compulsory = {
            n
            for o in plan.ops
            if o.kind not in (Kind.VIEW, Kind.TRANSFER)
            for n in (*o.inputs, *o.outputs)
        }
        gathered = {o.inputs[0] for o in plan.ops if o.kind == Kind.GATHER}
        for o in plan.ops:
            if o.kind == Kind.TRANSFER and any(
                tensors[n].memory != MemorySpace.HBM for n in (*o.inputs, *o.outputs)
            ):
                compulsory.update((*o.inputs, *o.outputs))
        volume = sum(
            t.volume
            for t in plan.tensors
            if t.memory == MemorySpace.HBM and t.id in compulsory - gathered
        )
        return cls(
            array_us=array * scale,
            vector_us=vector * scale,
            hbm_us=volume * repeat * 1e6 / (chip.hbm.peak * plan.chips),
        )
