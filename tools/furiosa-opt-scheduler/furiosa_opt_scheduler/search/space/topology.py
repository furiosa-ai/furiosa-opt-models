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
from .fold import collectives, distribute, forms, pad_shard
from .legality import Limits
from .stripe import extents, valid_cut

__all__ = ["Region"]


@dataclass(frozen=True, slots=True)
class Region:
    plan: Plan[Undecided]
    common: frozenset[str]
    carries: dict[str, dict[str, str]]
    limits: Limits
    identifiers: frozenset[str]
    scan: Scan | None
    runtime: frozenset[str] = frozenset()

    @staticmethod
    def members(order: Order, axis: str, updates: dict[str, str]) -> set[str]:
        state = updates.keys() | set(updates.values())
        return {
            o.id
            for o in order
            if state.intersection((*o.inputs, *o.outputs)) or axis in o.reduce_axes
        }

    @classmethod
    def cut(cls, graph: Graph, order: Order, limits: Limits, point: Factors) -> Region | None:
        source = graph.bind(point)
        names = {o.id for o in order}
        if graph.scan and len(order) != len(source.ops):
            return None
        outside = {n for o in source.ops if o.id not in names for n in (*o.inputs, *o.outputs)}
        used = {n for o in order for n in (*o.inputs, *o.outputs)}
        values = {t.id: t for t in source.tensors if t.id in used}
        views = {v for o in source.ops for v in o.windows.values()}
        for n in used & outside:
            if n in views or values[n].memory not in (None, Mem.HBM):
                return None
            values[n] = values[n].model_copy(update={"memory": Mem.HBM})
        outputs = (values[n].axes for o in order for n in o.outputs)
        common = frozenset(graph.axes).intersection(*outputs)
        carries: dict[str, dict[str, str]] = {}
        for axis, updates in graph.carries.items():
            members = cls.members(source.ops, axis, updates)
            if not (names & members):
                continue
            invariant = any(
                o.id not in members
                and not any(axis in values[n].axes for n in (*o.inputs, *o.outputs))
                for o in order
            )
            if not members <= names or carries or invariant:
                return None
            carries[axis] = updates
        if not graph.scan and len(order) > 1 and not valid_cut(order, values, common, carries):
            return None
        plan = Plan[Undecided](chips=source.chips, tensors=tuple(values.values()), ops=order)
        ids = frozenset(t.id for t in source.tensors) | frozenset(o.id for o in source.ops)
        return cls(plan, common, carries, limits, ids, graph.scan, frozenset(graph.runtime))

    @staticmethod
    def domain(n: int, quantum: int) -> list[int]:
        return [d for d in reversed(divisors(n)) if d % gcd(n, quantum) == 0]

    def tiles(self, envelope: Factors, shard: str | None = None) -> Iterator[Loop[Undecided]]:
        if self.scan:
            if not self.carries:
                for loop in self.domain_tiles(envelope, shard, None):
                    if all(n == envelope[a] for a, n in loop.tile.items() if a != loop.axis):
                        yield loop.model_copy(update={"repeat": self.scan.count})
            return
        yield from self.domain_tiles(envelope, shard, None)
        if self.carries or not self.common:
            return
        tensors = {t.id: t for t in self.plan.tensors}
        reduced = {a for o in self.plan.ops if o.monoid for a in o.reduce_axes}
        for a in sorted(reduced):
            later = any(
                a in o.reduce_axes
                and any(a in tensors[n].axes for p in self.plan.ops[i + 1 :] for n in p.outputs)
                for i, o in enumerate(self.plan.ops)
            )
            hbm_out = any(
                a in tensors[n].axes and tensors[n].memory == Mem.HBM
                for o in self.plan.ops
                for n in o.outputs
            )
            if later or hbm_out:
                continue
            clusters = self.limits.machine.chip.clusters
            if not shard and envelope[a] % clusters == 0:
                yield from (
                    lp.model_copy(update={"cluster": a})
                    for lp in self.domain_tiles(envelope, shard, None)
                )
            extra = sum(
                t.volume * clusters
                for t in tensors.values()
                if a in t.axes and not self.common & t.axes.keys()
            )
            if extra > self.limits.compiler.dm_limit(self.limits.machine):
                yield from self.domain_tiles(envelope, shard, a)

    def domain_tiles(
        self, envelope: Factors, shard: str | None, reduction: str | None
    ) -> Iterator[Loop[Undecided]]:
        chip = self.limits.machine.chip
        dims = {a: n for t in self.plan.tensors for a, n in t.axes.items()}
        axes = sorted(self.common | self.carries.keys()) or [next(iter(dims))]
        if reduction:
            axes.append(reduction)
        choices: dict[str, list[int]] = {}
        for a in axes:
            n = envelope[a] if a in self.common else dims[a]
            quantum = (
                chip.cluster.pe.slices
                if a in self.carries or a == reduction
                else chip.cluster.pe.tu.dpe.mac_rows
            )
            tiled = a in self.common or a in self.carries or a == reduction
            vals = self.domain(n, quantum) if tiled else [n]
            if self.carries and (a in self.common or a in self.carries):
                vals = extents(n, quantum, self.limits, a == shard)
            choices[a] = vals[1:] if a == reduction else vals
        size_spec = {a: tuple(v) for a, v in choices.items()}
        for sizes in product(*choices.values()):
            tile = dict(zip(axes, sizes, strict=True))
            varying = [a for a in axes if dims[a] > tile[a]]
            cap = chip.dm * self.plan.chips
            if any(
                t.dtype.byte_size(prod(tile.get(a, n) for a, n in t.axes.items())) > cap
                for t in self.plan.tensors
                if t.memory != Mem.HBM
            ):
                continue
            for inner in [reduction] if reduction else list(self.carries) or varying or axes[:1]:
                yield Loop[Undecided](
                    shard=shard, id=self.plan.ops[0].id, axis=inner,
                    tile=dict(tile), sizes=size_spec, boundary=None,
                )  # fmt: skip

    def stages(self, loop: Loop[Undecided]) -> Iterator[Plan[Undecided]]:
        uses = Counter(o.inputs[0] for o in self.plan.ops if o.kind == Kind.CONTRACT)
        shared = {n for n, count in uses.items() if count > 1}
        if shared and not self.carries:
            yield from collectives(distribute(self.stage(loop, shared)))
        for plan in forms(distribute(pad_shard(self.stage(loop, set()), loop, self.runtime))):
            yield from collectives(plan)

    def stage(self, loop: Loop[Undecided], shared: set[str]) -> Plan[Undecided]:
        values = {t.id: t for t in self.plan.tensors}
        state = self.carries.get(loop.axis, {})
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
                    id=fresh(f"move{len(reserved)}"), kind=Kind.TRANSFER,
                    inputs=(src,), outputs=(dst,), dtype=values[src].dtype,
                    reduce_axes=(), method=None, sequence=None, loop=loop.id, phase=phase,
                )
            )  # fmt: skip

        def local(name: str, memory: Mem) -> str:
            key = fresh(f"{name}_{memory.value}")
            values[key] = Tensor[Undecided](
                id=key, axes=values[name].axes, dtype=values[name].dtype, memory=memory, space=None
            )
            return key

        aliases: dict[str, str] = {}
        written = {n for o in self.plan.ops for n in o.outputs}
        loads, stores = dict[str, Op[Undecided]](), dict[str, Op[Undecided]]()
        for name in dict.fromkeys(n for o in self.plan.ops for n in (*o.inputs, *o.outputs)):
            t = values[name]
            if t.memory != Mem.HBM or all(
                o.kind == Kind.TRANSFER
                or o.windows
                or (o.kind == Kind.GATHER and name == o.inputs[0])
                for o in self.plan.ops
                if name in (*o.inputs, *o.outputs)
            ):
                continue
            aliases[name] = local(name, Mem.DM)
            if name in written:
                if state and loop.axis not in t.axes:
                    after.append(move(aliases[name], name, "after"))
                else:
                    stores[name] = move(aliases[name], name, "body")
            elif not self.scan and loop.axis not in t.axes:
                before.append(move(name, aliases[name], "before"))
            else:
                loads[name] = move(name, aliases[name], "body")
        fills: dict[str, str] = {}
        for op in self.plan.ops:
            body.extend(loads.pop(n) for n in op.inputs if n in loads)
            args = [aliases.get(n, n) for n in op.inputs]
            if op.kind == Kind.CONTRACT:
                for i, src in enumerate(args):
                    stream = state and i == 1 and loop.axis in values[src].axes
                    if (stream or op.inputs[i] in shared) and values[src].memory != Mem.TRF:
                        if src not in fills:
                            fills[src] = local(src, Mem.TRF)
                            body.append(move(src, fills[src], "body"))
                        args[i] = fills[src]
            carry = {
                aliases.get(s, s): aliases.get(v, v) for s, v in state.items() if s in op.inputs
            }
            windows = (
                {args[0]: aliases.get(op.outputs[0], op.outputs[0])}
                if op.kind == Kind.GATHER and values[args[0]].memory == Mem.HBM
                else op.windows.copy()
            )
            body.append(
                op.model_copy(
                    update=dict(
                        loop=loop.id, inputs=tuple(args), windows=windows, carry=carry,
                        outputs=tuple(aliases.get(n, n) for n in op.outputs),
                    )
                )
            )  # fmt: skip
            body.extend(stores[n] for n in op.outputs if n in stores)
        if self.scan and self.scan.count > 1:
            body = [
                row.model_copy(
                    update={
                        "carry": row.carry
                        | {n: v for n, v in self.scan.feedback.items() if n in row.inputs}
                    }
                )
                for row in body
            ]
        return Plan[Undecided](
            chips=self.plan.chips, tensors=tuple(values.values()),
            ops=tuple(before + body + after), loops=(loop,),
        )  # fmt: skip
