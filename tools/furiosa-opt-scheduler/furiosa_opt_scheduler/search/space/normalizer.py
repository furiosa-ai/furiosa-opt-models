from ...ir.algebra import Monoid
from ...ir.plan import Kind, Op, Plan, Undecided
from ...machine import Machine

__all__ = ["pack"]


def pack(plan: Plan[Undecided]) -> Plan[Undecided] | None:
    tensors = {t.id: t for t in plan.tensors}
    rows = list(plan.ops)
    for dot in rows:
        if dot.kind != Kind.CONTRACT or not dot.monoid or dot.monoid.op != "OnlineSoftmax":
            continue
        weights, values = dot.inputs
        mass = next(
            (
                o
                for o in rows
                if o.inputs == (weights,)
                and o.kind == Kind.REDUCE
                and o.monoid == dot.monoid
                and o.reduce_axes == dot.reduce_axes
            ),
            None,
        )
        if not mass or mass.dtype != dot.dtype:
            continue
        output, total = dot.outputs[0], mass.outputs[0]
        free = tensors[output].axes.keys() - tensors[total].axes.keys()
        if len(free) != 1:
            continue
        axis = next(iter(free))
        packet = Machine(plan.chips).chip.cluster.pe.tu.ve.ways
        if axis not in tensors[values].axes or tensors[values].axes[axis] % packet:
            continue
        if not any(op.outputs == (values,) and op.kind == Kind.TRANSFER for op in rows):
            continue
        # Dot(w, [v, 1]) emits both weighted values and mass; one packet holds the unit column.
        packed = dot.model_copy(
            update={
                "outputs": (output, total),
                "fused": (mass.id,),
                "monoid": Monoid(op="+", identity=0),
            }
        )
        rows.remove(mass)
        rows[rows.index(dot)] = packed
        pending = {total}
        delayed: list[Op[Undecided]] = []
        for op in rows[: rows.index(packed)]:
            if pending.intersection(op.inputs):
                pending.update(op.outputs)
                delayed.append(op)
        for op in delayed:
            rows.remove(op)
        index = rows.index(packed) + 1
        rows[index:index] = delayed
        return plan.model_copy(update={"ops": tuple(rows)})
    return None
