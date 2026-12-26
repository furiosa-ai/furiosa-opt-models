from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import gcd, prod

from ...cost.atoms import divisors
from ...ir.graph import Graph, Order, Scan
from ...ir.plan import Factors, Kind, Loop, Op, Plan, Tensor, Undecided
from ...ir.work import MemorySpace as Mem
from .legality import Limits

__all__ = ["Region"]


@dataclass(frozen=True, slots=True)
class Region:
    plan: Plan[Undecided]
    common: frozenset[str]
    scan: dict[str, Scan]
    limits: Limits
    identifiers: frozenset[str]

    @classmethod
    def cut(cls, graph: Graph, order: Order, limits: Limits, point: Factors) -> Region | None:
        source = graph.bind(point)
        names = {o.id for o in order}
        outside = {n for o in source.ops if o.id not in names for n in (*o.inputs, *o.outputs)}
        used = {n for o in order for n in (*o.inputs, *o.outputs)}
        values = {t.id: t for t in source.tensors if t.id in used}
        for n in used & outside:
            if values[n].memory not in (None, Mem.HBM):
                return None
            values[n] = values[n].model_copy(update={"memory": Mem.HBM})
        common = frozenset(graph.axes).intersection(
            *(values[n].axes for o in order for n in o.outputs)
        )
        scans: dict[str, Scan] = {}
        for axis, scan in graph.scans.items():
            state = scan.state.keys() | set(scan.state.values())
            members = {
                o.id
                for o in source.ops
                if state.intersection((*o.inputs, *o.outputs)) or axis in o.reduce_axes
            }
            if names & members:
                if not members <= names or len(scans):
                    return None
                scans[axis] = scan
        if not common and not scans and len(order) > 1:
            return None
        plan = Plan[Undecided](chips=source.chips, tensors=tuple(values.values()), ops=order)
        return cls(
            plan,
            common,
            scans,
            limits,
            frozenset(t.id for t in source.tensors) | frozenset(o.id for o in source.ops),
        )

    @staticmethod
    def domain(n: int, quantum: int) -> list[int]:
        return [d for d in reversed(divisors(n)) if d % gcd(n, quantum) == 0]

    def tiles(self, envelope: Factors) -> Iterator[Loop[Undecided]]:
        chip = self.limits.machine.chip
        dims = {a: n for t in self.plan.tensors for a, n in t.axes.items()}
        axes = sorted(self.common | self.scan.keys()) or [next(iter(dims))]
        choices: dict[str, list[int]] = {}
        for a in axes:
            n = envelope[a] if a in self.common else dims[a]
            quantum = chip.cluster.pe.tu.dpe.mac_rows
            if a in self.scan:
                quantum = chip.cluster.pe.slices
            choices[a] = [n]
            if a in self.common or a in self.scan:
                choices[a] = self.domain(n, quantum)
        for sizes in product(*choices.values()):
            tile = dict(zip(axes, sizes, strict=True))
            varying = [a for a in axes if dims[a] > tile[a]]
            if any(
                t.dtype.byte_size(prod(tile.get(a, n) for a, n in t.axes.items()))
                > chip.dm * self.plan.chips
                for t in self.plan.tensors
                if t.memory != Mem.HBM
            ):
                continue
            for inner in list(self.scan) or varying or axes[:1]:
                yield Loop[Undecided](
                    id=self.plan.ops[0].id,
                    axis=inner,
                    tile={a: v for a, v in tile.items()},
                    sizes={a: tuple(v) for a, v in choices.items()},
                    boundary=None,
                )

    def stages(self, loop: Loop[Undecided]) -> Iterator[Plan[Undecided]]:
        uses = Counter(o.inputs[0] for o in self.plan.ops if o.kind == Kind.CONTRACT)
        shared = {n for n, count in uses.items() if count > 1}
        if shared and not self.scan:
            yield self.stage(loop, shared)
        yield self.stage(loop, set())

    def stage(self, loop: Loop[Undecided], shared: set[str]) -> Plan[Undecided]:
        values = {t.id: t for t in self.plan.tensors}
        state = {s: v for scan in self.scan.values() for s, v in scan.state.items()}
        before: list[Op[Undecided]] = []
        body: list[Op[Undecided]] = []
        after: list[Op[Undecided]] = []
        reserved = set(self.identifiers)

        def fresh(name: str) -> str:
            name = f"t{len(loop.id)}_{loop.id}_{name}"
            while name in reserved:
                name += "_"
            reserved.add(name)
            return name

        def move(src: str, dst: str, phase: str) -> Op[Undecided]:
            return Op[Undecided].model_validate(
                dict(
                    id=fresh(f"move{len(reserved)}"),
                    kind=Kind.TRANSFER,
                    inputs=(src,),
                    outputs=(dst,),
                    dtype=values[src].dtype,
                    reduce_axes=(),
                    method=None,
                    sequence=None,
                    loop=loop.id,
                    phase=phase,
                )
            )

        def local(name: str, memory: Mem) -> str:
            key = fresh(f"{name}_{memory.value}")
            values[key] = Tensor[Undecided](
                id=key, axes=values[name].axes, dtype=values[name].dtype, memory=memory, space=None
            )
            return key

        aliases: dict[str, str] = {}
        written = {n for o in self.plan.ops for n in o.outputs}
        loads: dict[str, Op[Undecided]] = {}
        stores: dict[str, Op[Undecided]] = {}
        for name in dict.fromkeys(n for o in self.plan.ops for n in (*o.inputs, *o.outputs)):
            t = values[name]
            if t.memory != Mem.HBM:
                continue
            if all(
                o.kind == Kind.TRANSFER for o in self.plan.ops if name in (*o.inputs, *o.outputs)
            ):
                continue
            aliases[name] = local(name, Mem.DM)
            if name in written:
                if self.scan and loop.axis not in t.axes:
                    after.append(move(aliases[name], name, "after"))
                else:
                    stores[name] = move(aliases[name], name, "body")
            elif loop.axis not in t.axes:
                before.append(move(name, aliases[name], "before"))
            else:
                loads[name] = move(name, aliases[name], "body")
        fills: dict[str, str] = {}
        for op in self.plan.ops:
            body.extend(loads.pop(n) for n in op.inputs if n in loads)
            args = [aliases.get(n, n) for n in op.inputs]
            if op.kind == Kind.CONTRACT:
                for i, src in enumerate(args):
                    stream = self.scan and i == 1 and loop.axis in values[src].axes
                    if not stream and op.inputs[i] not in shared:
                        continue
                    if values[src].memory != Mem.TRF:
                        if src not in fills:
                            fills[src] = local(src, Mem.TRF)
                            body.append(move(src, fills[src], "body"))
                        args[i] = fills[src]
            carry = {
                aliases.get(s, s): aliases.get(v, v) for s, v in state.items() if s in op.inputs
            }
            body.append(
                op.model_copy(
                    update={
                        "loop": loop.id,
                        "inputs": tuple(args),
                        "carry": carry,
                        "outputs": tuple(aliases.get(n, n) for n in op.outputs),
                    }
                )
            )
            body.extend(stores[n] for n in op.outputs if n in stores)
        return Plan[Undecided](
            chips=self.plan.chips,
            tensors=tuple(values.values()),
            ops=tuple(before + body + after),
            loops=(loop,),
        )
