from typing import TypeVar

from .graph import Graph, Scan, Step
from .plan import Kind, PlanError

__all__ = ["compose", "validate"]
G = TypeVar("G", bound=Graph)


def validate(graph: Graph) -> None:
    counts = graph.runtime.values()
    if len(counts) > 1 or any(not ns or tuple(sorted(set(ns))) != ns for ns in counts):
        raise PlanError("expected one strictly increasing runtime axis")
    if {a for t in graph.tensors for a in t.axes} != graph.axes.keys() or "_" in graph.axes:
        raise PlanError("unknown, reserved or unused axis")
    sizes = graph.extents
    inputs = {n for op in graph.steps for n in op.inputs}
    if any(len({v.id for v in group}) != len(group) for group in (graph.tensors, graph.steps)):
        raise PlanError("duplicate logical identifier")
    written = {n for op in graph.steps for n in op.outputs}
    for t in graph.tensors:
        wrong = isinstance(t.axes, dict) and any(sizes[a] != n for a, n in t.axes.items())
        if len(set(t.axes)) != len(t.axes) or wrong:
            raise PlanError(f"{t.id}: inconsistent tensor axes")
        if t.id in written & inputs and (t.memory or t.space):
            raise PlanError(f"{t.id}: intermediate placement must be undecided")
    plan = graph.bind({})
    tensors = {t.id: t for t in plan.tensors}
    if graph.scan:
        for src, dst in graph.scan.feedback.items():
            if src not in inputs - written or dst not in written - inputs:
                raise PlanError("feedback must join step boundaries")
            a, b = tensors[src], tensors[dst]
            if a.axes != b.axes or a.dtype != b.dtype:
                raise PlanError("incompatible scan feedback")
    for op in plan.ops:
        axes = {a for n in op.inputs for a in tensors[n].axes} - set(op.reduce_axes)
        if op.kind not in (Kind.GATHER, Kind.SCATTER, Kind.ROUTE, Kind.VIEW) and any(
            tensors[n].axes.keys() != axes for n in op.outputs
        ):
            raise PlanError(f"{op.id}: incompatible output axes")
        if op.kind == Kind.CONTRACT and len(op.inputs) != 2:
            raise PlanError(f"{op.id}: expected two contraction inputs")


def compose(graph: G) -> G:
    values = {v.id: v for v in graph.tensors}
    steps: list[Step] = []
    for node in graph.ops:
        if not isinstance(node, Scan):
            steps.append(node)
            continue
        written = {n for op in node.body for n in op.outputs}
        if not (
            node.feedback.keys() <= set(node.inputs)
            and set(node.feedback.values()) <= set(node.outputs)
            and node.emit.keys() <= set(node.outputs)
            and written | set(node.inputs) <= values.keys()
            and all(len(names) == node.count and names[-1] == n for n, names in node.emit.items())
        ):
            raise PlanError("invalid scan state or emission")
        state: dict[str, str] = {}
        for i in range(node.count):
            prefix = f"{node.id}_{i}_"
            names: dict[str, str] = {}
            for name in written:
                target = name if i == node.count - 1 else prefix + name
                if name in node.emit:
                    target = node.emit[name][i]
                value = values[name].model_copy(
                    update={"id": target, "memory": None, "space": None}
                )
                actual = values.setdefault(target, value)
                if actual.axes != value.axes or actual.dtype != value.dtype:
                    raise PlanError("incompatible scan output")
                names[name] = target
            for op in node.body:
                steps.append(
                    op.model_copy(
                        update={
                            "id": prefix + op.id,
                            "inputs": tuple(state.get(n, names.get(n, n)) for n in op.inputs),
                            "outputs": tuple(names[n] for n in op.outputs),
                        }
                    )
                )
            state = {src: names[dst] for src, dst in node.feedback.items()}
    return type(graph)(
        chips=graph.chips, axes=graph.axes, tensors=tuple(values.values()), ops=tuple(steps)
    )
