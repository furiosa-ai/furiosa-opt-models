from __future__ import annotations

from ..ir.graph import Graph
from ..ir.plan import Plan, PlanError, Undecided
from ..ir.schema import StrictModel
from ..ir.work import MemorySpace as Mem
from ..machine import Machine
from .certificate import Certificate
from .space.legality import DM_ALIGNMENT_BYTES, Limits
from .space.topology import Region
from .synthesis import Memo, synthesize
from .validation import runtime

__all__ = ["Curve"]


class Point(Certificate):
    count: int

    def verify(self, source: Plan[Undecided] | Graph) -> None:
        if not isinstance(source, Graph) or self.count not in runtime(source, self.plan).values():
            raise PlanError("point label differs from logical extent")
        super().verify(source)


class Curve(StrictModel):
    axis: str
    points: tuple[Point, ...]
    crossings: tuple[int, ...]

    @classmethod
    def of(cls, source: Graph) -> Curve:
        axis, samples = next(iter(source.runtime.items()))
        points: list[Point] = []
        crossings: list[int] = []
        previous = ""
        limits = Limits(Machine(chips=source.chips))
        outputs = {n for o in source.ops for n in o.outputs}
        quantum = 1
        if source.chips == 1 and all(
            not t.space
            and (t.id not in outputs or axis in t.axes)
            and (axis not in t.axes or t.dtype.bits * t.elements % (8 * DM_ALIGNMENT_BYTES) == 0)
            for t in source.bind({axis: 1}).tensors
        ):
            quantum = Region.domain(samples[-1], limits.machine.chip.cluster.pe.tu.dpe.mac_rows)[-1]
        memo: Memo = {}
        starts = range(1 + ((samples[0] - 1) // quantum + 1) * quantum, samples[-1] + 1, quantum)
        for count in sorted(set(samples).union(starts)):
            result = synthesize(source, {axis: count}, memo)
            hbm = {
                i: {"axes", "space"} if t.memory == Mem.HBM and source.chips == 1 else {"axes"}
                for i, t in enumerate(result.plan.tensors)
            }
            signature = result.plan.model_dump_json(exclude={"tensors": hbm})
            if previous and previous != signature:
                crossings.append(count)
            if count in samples or previous != signature:
                points.append(Point(count=count, plan=result.plan, proof=result.proof))
            previous = signature
        return cls(axis=axis, points=tuple(points), crossings=tuple(crossings))

    def verify(self, source: Graph) -> None:
        if self != Curve.of(source):
            raise PlanError("curve differs from integer replay")
