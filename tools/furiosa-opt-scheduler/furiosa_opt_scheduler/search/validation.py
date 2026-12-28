from ..ir.graph import Graph
from ..ir.plan import Collective, Decided, Factors, Method, Plan, PlanError, Undecided
from ..ir.work import MemorySpace

__all__ = ["runtime", "check_loop"]


def runtime(graph: Graph, plan: Plan[Decided]) -> Factors:
    point: Factors = {}
    for axis, samples in graph.runtime.items():
        counts = {t.axes[axis] for t in plan.tensors if axis in t.axes}
        if len(counts) != 1:
            raise PlanError(f"{axis}: expected one logical extent")
        count = counts.pop()
        if not samples[0] <= count <= samples[-1]:
            raise PlanError(f"{axis}: runtime extent {count} outside graph range")
        point[axis] = count
    return point


def check_loop(source: Graph, local: Plan[Undecided]) -> None:
    (loop,) = local.loops
    rows = local.ops
    if loop.shard and (local.chips == 1 or loop.shard not in source.axes):
        raise PlanError("invalid chip shard")
    scattered = {o.outputs[0] for o in rows if o.collective == Collective.REDUCE_SCATTER}
    pins = {v.id: v.space for v in source.tensors if v.space}
    for t in local.tensors:
        if t.id in pins:
            if t.space != pins[t.id]:
                raise PlanError(f"{t.id}: changed pinned layout")
            continue
        assert t.space
        chip = t.space.chip
        axis = loop.shard
        if t.id in scattered:
            axis = next((a for a, n in reversed(t.axes.items()) if n % local.chips == 0), None)
        expected = frozenset([axis]) if axis and axis in t.axes else frozenset[str]()
        axes = (
            t.axes
            if t.memory == MemorySpace.HBM
            else {a: loop.step.get(a) or loop.tile.get(a) or size for a, size in t.axes.items()}
        )
        if chip.axes() != expected or expected and chip.allocated(axes) != local.chips:
            raise PlanError(f"{t.id}: inconsistent chip shard")
        if loop.cluster and t.memory != MemorySpace.HBM:
            cluster = t.space.cluster
            if (loop.cluster in t.axes) != (loop.cluster in cluster.axes()):
                raise PlanError(f"{t.id}: inconsistent cluster shard")
    if source.scan:
        for initial, update in source.scan.feedback.items():
            reads = [o for o in rows if initial in o.inputs]
            expected = update if source.scan.count > 1 else None
            if not reads or any(o.carry.get(initial) != expected for o in reads):
                raise PlanError(f"{initial}: missing or incorrect scan feedback")
    if loop.clock or all(o.method == Method.IDENTITY for o in rows):
        return
    tiled = any((loop.tile[loop.axis] or 0) < t.axes.get(loop.axis, 0) for t in local.tensors)
    if loop.repeat > 1 or tiled and any(o.carry for o in rows):
        raise PlanError("missing periodic schedule")
