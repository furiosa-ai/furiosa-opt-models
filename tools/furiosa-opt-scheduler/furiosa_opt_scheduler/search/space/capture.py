from __future__ import annotations

from dataclasses import dataclass

from ...cost.events import EventGraph
from ...cost.visa_events import build_event_graph
from ...ir import mapping as mp
from ...ir.plan import Decided, Kind, Method, Plan, PlanError, Undecided
from ...ir.visa.program import VisaProgram, parse_visa_program
from ...ir.work import Engine, MemorySpace
from ...result import Err
from .legality import Limits

__all__ = ["Replay"]


@dataclass(frozen=True, slots=True)
class Replay:
    source: Plan[Undecided]
    program: VisaProgram
    domains: tuple[tuple[int, ...], ...]

    @classmethod
    def bind(cls, source: Plan[Undecided], limits: Limits) -> Replay:
        capture = source.capture
        assert capture is not None
        parsed = parse_visa_program(
            capture.visa, params={int(k): v for k, v in capture.params.items()}
        )
        if isinstance(parsed, Err):
            raise PlanError(parsed.error)
        program = parsed.value
        if program.chips != source.chips or set(program.choices) != capture.bindings.keys():
            raise PlanError("capture chip count or binding mismatch")
        tensors = {t.id: t for t in source.tensors}
        ops = {o.id: o for o in source.ops}
        names = [name for targets in capture.bindings.values() for name in targets]
        if (
            len(names) != len(set(names))
            or not set(names) <= tensors.keys() | ops.keys()
            or not capture.shifts.keys() <= ops.keys()
        ):
            raise PlanError("unknown or duplicate binding")
        domains: list[tuple[int, ...]] = []
        for choice in program.choices:
            targets = capture.bindings[choice]
            if not targets:
                raise PlanError(f"{choice}: missing binding")
            domain = {0, 1}
            for name in targets:
                if name in tensors:
                    memory = tensors[name].memory
                    if memory is not None:
                        domain.intersection_update(
                            i
                            for i, v in enumerate((MemorySpace.HBM, MemorySpace.DM))
                            if v == memory
                        )
                else:
                    op = ops[name]
                    if op.method is not None:
                        domain.intersection_update(
                            i for i, v in enumerate(cls.methods(op.kind)) if v == op.method
                        )
            domains.append(tuple(sorted(domain)))
        for t in source.tensors:
            if t.space is None or (t.memory is None and t.id not in names):
                raise PlanError(f"{t.id}: capture requires fixed space and bound storage")
            limits.places(t)
        for op in source.ops:
            if op.method is None and op.id not in names or op.ports or op.routes:
                raise PlanError(f"{op.id}: capture requires bound methods and native routes")
            if op.sequence is None and op.id not in capture.shifts:
                raise PlanError(f"{op.id}: unbound sequence")
        for name, offsets in capture.shifts.items():
            seq = ops[name].sequence
            domains.append(
                tuple(
                    v
                    for v in dict.fromkeys(offsets)
                    if seq is None
                    or seq == mp.Shift(axis=mp.At(index=source.ops.index(ops[name])), offset=v)
                )
            )
        if not all(domains):
            raise PlanError("inconsistent capture slots")
        return cls(source, program, tuple(domains))

    @staticmethod
    def methods(kind: Kind) -> tuple[Method, Method]:
        return (Method.TDMA, Method.PDMA) if kind == Kind.TRANSFER else (Method.MAIN, Method.SUB)

    def realize(
        self, choice: tuple[int, ...], limits: Limits
    ) -> tuple[Plan[Decided], EventGraph, tuple[int, ...]] | None:
        capture = self.source.capture
        assert capture is not None
        values = iter(domain[j] for domain, j in zip(self.domains, choice, strict=True))
        picks = {k: bool(next(values)) for k in self.program.choices}
        flags = {n: int(picks[k]) for k, targets in capture.bindings.items() for n in targets}
        shifts = {k: next(values) for k in capture.shifts}
        tensors = tuple(
            t.model_copy(update={"memory": (MemorySpace.HBM, MemorySpace.DM)[flags[t.id]]})
            if t.id in flags
            else t
            for t in self.source.tensors
        )
        ops = tuple(
            op.model_copy(
                update={
                    "method": self.methods(op.kind)[flags[op.id]] if op.id in flags else op.method,
                    "sequence": mp.Shift(axis=mp.At(index=i), offset=shifts[op.id])
                    if op.id in shifts
                    else op.sequence,
                }
            )
            for i, op in enumerate(self.source.ops)
        )
        for tensor in tensors:
            try:
                limits.places(tensor)
            except PlanError:
                return None
        graph = build_event_graph(self.program, picks)
        if isinstance(graph, Err):
            raise PlanError(graph.error)
        stages = {op.stage or op.id for op in ops}
        if stages != {e.scopes[0] if e.scopes else "" for e in graph.value.events}:
            raise PlanError("capture scopes do not match plan stages")
        offsets = {
            (op.stage or op.id, Engine(op.method.value)): shifts[op.id]
            for op in ops
            if op.id in shifts and op.method is not None
        }
        priority = tuple(
            i + offsets.get((e.scopes[0], e.item.engine), 0)
            for i, e in enumerate(graph.value.events)
        )
        decided = Plan[Decided].model_validate(
            self.source.model_copy(update={"ops": ops, "tensors": tensors}).model_dump()
        )
        return decided, graph.value, priority
