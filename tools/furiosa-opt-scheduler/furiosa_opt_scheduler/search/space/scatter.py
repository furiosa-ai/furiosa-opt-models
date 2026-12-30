from __future__ import annotations

from ...ir.plan import Collective, Kind, Op, Plan, Tensor, Undecided
from ...ir.work import MemorySpace

__all__ = ["scatter_axis", "scattered_axes", "sequence_parallel"]


def scatter_axis(axes: dict[str, int], chips: int) -> str | None:
    """Returns the first axis evenly divisible by `chips` for a ReduceScatter split."""
    return next((a for a, n in axes.items() if n % chips == 0), None)


def scattered_axes(
    ops: tuple[Op[Undecided], ...], tensors: dict[str, Tensor[Undecided]], chips: int
) -> dict[str, str]:
    """Maps each tensor produced in a ReduceScatter..AllGather span to its chip-sharded axis."""
    spans: dict[str, str] = {}
    for op in ops:
        if op.collective == Collective.REDUCE_SCATTER:
            dst = tensors[op.outputs[0]]
            if axis := scatter_axis(dst.axes, chips):
                spans[dst.id] = axis
        elif op.collective == Collective.ALL_GATHER:
            continue
        elif op.kind in (Kind.POINTWISE, Kind.REDUCE):
            axes = {spans[n] for n in op.inputs if n in spans}
            if len(axes) == 1:
                (axis,) = axes
                if axis not in op.reduce_axes:
                    for out in op.outputs:
                        if axis in tensors[out].axes:
                            spans[out] = axis
    return spans


def sequence_parallel(plan: Plan[Undecided]) -> Plan[Undecided] | None:
    """Pushes ReduceScatter past token-wise ops so AllGather runs on the narrowed tensor."""
    tensors = {t.id: t for t in plan.tensors}
    chips = plan.chips
    rows: list[Op[Undecided]] = []
    pushed = False
    i = 0
    while i < len(plan.ops):
        op = plan.ops[i]
        if op.collective != Collective.ALL_REDUCE:
            rows.append(op)
            i += 1
            continue
        dst = tensors[op.outputs[0]]
        axis = scatter_axis(dst.axes, chips)
        if not axis:
            return None
        sp_set = {dst.id}
        chain: list[Op[Undecided]] = []
        j = i + 1
        while j < len(plan.ops):
            nxt = plan.ops[j]
            if (
                nxt.collective is None
                and nxt.kind in (Kind.POINTWISE, Kind.REDUCE)
                and axis not in nxt.reduce_axes
                and any(n in sp_set for n in nxt.inputs)
                and all(axis in tensors[o].axes for o in nxt.outputs)
                and all(n in sp_set or axis not in tensors[n].axes for n in nxt.inputs)
            ):
                chain.append(nxt)
                sp_set.update(nxt.outputs)
                j += 1
            else:
                break
        if not chain or len(chain[-1].outputs) != 1:
            return None
        last = chain[-1]
        tail_id = last.outputs[0]
        internal = sp_set - {tail_id}
        outside_reads = {n for o in (*plan.ops[:i], *plan.ops[j:]) for n in o.inputs}
        chain_reads = {n for o in chain for n in o.inputs}
        if not internal.isdisjoint(outside_reads) or not internal <= chain_reads:
            return None
        tail = tensors[tail_id]
        shard_in, shard_out = f"{dst.id}_sp", f"{tail_id}_sp"
        if shard_in in tensors or shard_out in tensors:
            return None
        tensors[shard_in] = dst.model_copy(update={"id": shard_in, "memory": MemorySpace.DM})
        tensors[shard_out] = tail.model_copy(update={"id": shard_out, "memory": MemorySpace.DM})
        remap = {dst.id: shard_in, tail_id: shard_out}
        rows.append(
            op.model_copy(
                update={
                    "id": f"{shard_in}_reduce",
                    "outputs": (shard_in,),
                    "collective": Collective.REDUCE_SCATTER,
                }
            )
        )
        for step in chain:
            rows.append(
                step.model_copy(
                    update={
                        "inputs": tuple(remap.get(n, n) for n in step.inputs),
                        "outputs": tuple(remap.get(n, n) for n in step.outputs),
                    }
                )
            )
        rows.append(
            Op[Undecided](
                id=f"{shard_out}_gather",
                kind=Kind.TRANSFER,
                inputs=(shard_out,),
                outputs=(tail_id,),
                loop=op.loop,
                collective=Collective.ALL_GATHER,
                phase=last.phase,
                dtype=tail.dtype,
                reduce_axes=(),
                method=None,
                sequence=None,
            )
        )
        pushed = True
        i = j
    if not pushed:
        return None
    used = {n for o in rows for n in (*o.inputs, *o.outputs)}
    kept = tuple(v for k, v in tensors.items() if k in used)
    return plan.model_copy(update={"tensors": kept, "ops": tuple(rows)})
