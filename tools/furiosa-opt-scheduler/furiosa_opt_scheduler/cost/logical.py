from __future__ import annotations

from math import ceil, prod

from ..ir.plan import Kind, Op, Plan, Tensor, Undecided
from ..ir.schema import StrictModel
from ..ir.work import MemorySpace
from ..machine import Machine

__all__ = ["Floor", "access", "compulsory", "dequant_us"]


def dequant_us(plan: Plan[Undecided]) -> float:
    """Lower bound in microseconds for Main VE decode of sub-byte contraction operands."""
    chip = Machine(chips=plan.chips).chip
    tensors = {t.id: t for t in plan.tensors}
    cycles = sum(
        tensors[n].elements * s / chip.cluster.pe.tu.ve.ways
        for op in plan.ops
        if op.kind == Kind.CONTRACT
        for n in op.inputs
        if (s := tensors[n].dtype.dequant_stages())
    )
    return cycles * 1e6 / (plan.chips * chip.slices * chip.tcp_clock)


def access(op: Op[Undecided], name: str) -> str:
    return op.windows.get(name, name)


def compulsory(plan: Plan[Undecided]) -> dict[str, Tensor[Undecided]]:
    tensors = {t.id: t for t in plan.tensors}
    reads: dict[str, Tensor[Undecided]] = {}
    for op in plan.ops:
        names = (*op.inputs, *op.outputs)
        if op.kind == Kind.VIEW or (
            op.kind == Kind.TRANSFER
            and all(tensors[n].memory in (None, MemorySpace.HBM) for n in names)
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
            if op.windows or op.kind == Kind.GATHER:
                continue
            shape = {a: n for name in op.inputs for a, n in tensors[name].axes.items()}
            count = prod(shape.values())
            match op.kind:
                case Kind.CONTRACT:
                    dpe = tu.dpe
                    bits = max(tensors[n].dtype.bits for n in op.inputs)
                    cols = dpe.fp8_cols if bits <= 8 else dpe.bf16_cols
                    dpe_cy = count / (dpe.mac_rows * cols)
                    sub = [t for n in op.inputs if (t := tensors[n]).dtype.dequant_stages()]
                    deq_cy = sum(t.elements * t.dtype.dequant_stages() / tu.ve.ways for t in sub)
                    if len(sub) == 1 and (rate := sub[0].dtype.stream_stages()):
                        rows = prod(n for a, n in shape.items() if a not in sub[0].axes)
                        groups = ceil(rows / dpe.mac_rows)
                        stream_cy = sub[0].elements * groups * rate / tu.ve.ways
                        if stream_cy < dpe_cy + deq_cy:
                            vector += stream_cy
                            continue
                    array += dpe_cy
                    vector += deq_cy
                case Kind.POINTWISE | Kind.REDUCE | Kind.ROUTE | Kind.SCATTER | Kind.TRANSPOSE:
                    if op.kind == Kind.ROUTE:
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
        volume = sum(t.volume + t.dtype.scale_bytes(t.elements) for t in compulsory(plan).values())
        return cls(
            array_us=array * scale,
            vector_us=vector * scale,
            hbm_us=volume * repeat * 1e6 / (chip.hbm.peak * plan.chips),
        )
