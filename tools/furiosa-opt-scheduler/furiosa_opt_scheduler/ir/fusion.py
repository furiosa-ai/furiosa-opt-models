from collections import Counter
from collections.abc import Iterator

from .graph import Fold, Graph, Map, Stage, ZipWith

__all__ = ["variants"]


def variants(graph: Graph) -> Iterator[Graph]:
    yield graph
    if not any(isinstance(op, Map | ZipWith) and op.stages for op in graph.ops):
        return
    uses = Counter(n for op in graph.ops for n in op.inputs)
    order = {op.id: i for i, op in enumerate(graph.ops)}

    def visit(current: Graph, index: int) -> Iterator[Graph]:
        writers = {n: op for op in current.ops for n in op.outputs}
        for target in current.ops:
            if not isinstance(target, Map | ZipWith | Fold) or not target.stages:
                continue
            if isinstance(target, Fold) and (
                target.product
                or target.monoid.op == "OnlineSoftmax"
                or not target.stages & Stage.REDUCE
            ):
                continue
            for name in target.inputs:
                source = writers.get(name)
                if not isinstance(source, Map | ZipWith) or not source.stages:
                    continue
                if order[source.id] < index or uses[name] != 1 or len(source.outputs) != 1:
                    continue
                if source.dtype != target.dtype or len(target.outputs) != 1:
                    continue
                stages = Stage(source.stages).then(target.stages)
                if not stages or source.stages & Stage.REDUCE:
                    continue
                inputs = tuple(
                    x for n in target.inputs for x in (source.inputs if n == name else (n,))
                )
                if len(inputs) > 2 or len(set(inputs)) != len(inputs):
                    continue
                data = target.model_dump() | {
                    "inputs": inputs,
                    "stages": stages,
                    "fused": (*source.fused, source.id, *target.fused),
                    "linear": max(source.linear, target.linear),
                    "sfu": source.sfu + target.sfu,
                }
                fused: Fold | Map | ZipWith
                if isinstance(target, Fold):
                    fused = Fold.model_validate(data)
                elif len(inputs) == 2:
                    fused = ZipWith.model_validate(data | {"kind": "ZipWith"})
                else:
                    fused = Map.model_validate(data)
                ops = tuple(fused if o is target else o for o in current.ops if o is not source)
                tensors = tuple(t for t in current.tensors if t.id != name)
                candidate = current.model_copy(update={"ops": ops, "tensors": tensors})
                yield candidate
                yield from visit(candidate, order[source.id] + 1)

    yield from visit(graph, 0)
