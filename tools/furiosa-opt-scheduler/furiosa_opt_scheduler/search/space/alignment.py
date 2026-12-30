"""Slice layouts that keep the operands of each contraction on matching coordinates."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from math import gcd, prod

from ...cost.atoms import split_atoms
from ...ir import mapping as mp
from ...ir.plan import Factors, Kind, Layout, Op, Partition, Plan, Tensor, Undecided
from ...ir.work import MemorySpace as Mem
from .contraction import steps
from .legality import DM_ALIGNMENT_BYTES, Limits

__all__ = ["Alignment", "Site", "Style"]

Digits = tuple[mp.Factor, ...]
COPY = mp.Factor("", 0, 2, mp.FactorKind.BROADCAST)


@dataclass(frozen=True, slots=True)
class Site:
    """One tensor tile, with the extents that each cluster leaves to its slices."""

    tensor: Tensor[Undecided]
    axes: Factors
    space: Layout
    local: Factors

    @classmethod
    def of(
        cls, t: Tensor[Undecided], sizes: Factors, part: Partition, limits: Limits
    ) -> Site | None:
        axes = {a: sizes[a] for a in t.axes}
        space = limits.partition(axes, part)
        return (
            cls(t, axes, space, {a: space.local_size(axes, {a}) for a in axes}) if space else None
        )

    def bits(self, digits: Digits) -> int:
        held = sum(d is not COPY for d in digits)
        raw = prod(self.local.values()) * self.tensor.dtype.bits >> held
        align = DM_ALIGNMENT_BYTES * 8
        return raw * (align // gcd(raw, align)) if raw else 0

    def store(self, digits: Digits, packet: int) -> Layout:
        def parts(axis: str) -> Iterator[mp.Factor]:
            """Coordinates that stay inside one slice, outermost first."""
            extent = self.local[axis]
            for d in sorted((d for d in digits if d.axis == axis), key=lambda d: -d.stride):
                yield mp.Factor(axis, d.stride * d.extent, extent // (d.stride * d.extent))
                extent = d.stride
            yield mp.Factor(axis, 1, extent)

        inner = {a: tuple(parts(a)) for a in self.axes}
        # Whole packets of one axis innermost let a switch move them unchanged.
        last = next((a for a in reversed(inner) if inner[a][-1].extent % packet == 0), "")
        order = sorted(inner, key=lambda a: a == last)
        return self.layout(digits, [f for a in order for f in inner[a]])

    def stream(self, stored: Layout, digits: Digits, need: Digits, packet: int) -> Layout:
        """Orders gathered coordinates as one ring broadcast delivers them."""
        factors = tuple(
            f
            for f in (mp.to_factors(stored.element, self.axes) or ())
            if f.kind is not mp.FactorKind.PAD
        )
        lanes = packet * 8 // self.tensor.dtype.bits
        found = split_atoms(tuple((f.axis, f.stride, f.extent) for f in factors), lanes)
        time, lane = found or ((), ())
        moved = [d for d, n in zip(digits, need, strict=True) if d != n]
        return self.layout(
            need, [*(mp.Factor(*a) for a in time), *moved, *(mp.Factor(*a) for a in lane)]
        )

    def layout(self, digits: Digits, element: list[mp.Factor]) -> Layout:
        align = DM_ALIGNMENT_BYTES * 8
        raw = prod(f.extent for f in element) * self.tensor.dtype.bits
        if raw and (pad := align // gcd(raw, align)) > 1:
            element = [mp.Factor("#", 0, pad, mp.FactorKind.PAD), *element]
        return self.space.model_copy(
            update={
                "slice": mp.factors_to_mapping(digits, self.axes),
                "element": mp.factors_to_mapping(element, self.axes),
            }
        )


@dataclass(frozen=True, slots=True)
class Style:
    """How the slices of one cluster divide a chain of contractions.

    - `fan` outer slices divide the rows, and each of them copies the weights.
    - `ring` bounds from below how far a reduction may narrow to fill the array columns.
    - `wide` stores a gathered vector once instead of gathering it for every reader.
    """

    fan: int
    ring: int
    wide: bool


@dataclass(frozen=True, slots=True)
class Alignment:
    """Assigns each binary digit of the slice index, outermost first, to a coordinate.

    An operand that is reduced beyond one ring is copied to every ring first. The other operand
    then follows the slices of the first operand and the result, so it needs no exchange.
    """

    plan: Plan[Undecided]
    sites: dict[str, Site]
    limits: Limits
    rows: frozenset[str]
    style: Style
    digits: dict[str, Digits] = field(default_factory=dict)
    movable: set[str] = field(default_factory=set)
    settled: set[str] = field(default_factory=set)
    fills: dict[str, str] = field(default_factory=dict)
    ports: dict[tuple[str, str], Digits] = field(default_factory=dict)

    def assign(self) -> Plan[Undecided] | None:
        plan = self.plan
        axes = {t.id: t.axes for t in plan.tensors}
        memory = {t.id: t.memory for t in plan.tensors}
        self.digits.update((n, self.divide(site)) for n, site in self.sites.items())
        for op in plan.ops:
            loaded = op.kind == Kind.TRANSFER and memory[op.inputs[0]] == Mem.HBM
            routed = op.kind == Kind.ROUTE and all(
                axes[n] != axes[op.outputs[0]] for n in op.inputs
            )
            if loaded or routed:
                self.movable.update(op.outputs)
            if memory[op.outputs[0]] == Mem.TRF:
                self.fills[op.outputs[0]] = op.inputs[0]
        self.gather(axes)
        self.join(axes)
        used = sum(self.sites[n].bits(d) for n, d in self.digits.items() if memory[n] == Mem.DM)
        if used > self.limits.compiler.slice_dm_limit(self.limits.machine) * 8:
            return None
        packet = self.limits.machine.chip.cluster.switch.packet_bytes
        spaces = {n: self.sites[n].store(d, packet) for n, d in self.digits.items()}
        ports: dict[str, dict[str, Layout]] = {}
        for (op, n), need in self.ports.items():
            space = self.sites[n].stream(spaces[n], self.digits[n], need, packet)
            ports.setdefault(op, {})[n] = space
        return plan.model_copy(
            update={
                "tensors": tuple(
                    t.model_copy(update={"space": spaces[t.id]}) if t.id in spaces else t
                    for t in plan.tensors
                ),
                "ops": tuple(
                    o.model_copy(update={"ports": o.ports | ports[o.id]}) if o.id in ports else o
                    for o in plan.ops
                ),
            }
        )

    def divide(self, site: Site) -> Digits:
        """Divides rows over the outer slices and the other axes over the rest."""
        cluster = self.limits.machine.chip.cluster
        width = cluster.pes * cluster.pe.slices
        left = site.local.copy()
        rows = [a for a in left if a in self.rows]
        others = [a for a in left if a not in self.rows]
        digits: list[mp.Factor] = []
        for limit, names in (self.style.fan, rows), (width, others), (width, rows):
            for a in names:
                while 1 << len(digits) < limit and left[a] % 2 == 0:
                    left[a] //= 2
                    digits.append(mp.Factor(a, left[a], 2))
            if limit == self.style.fan and not rows:
                digits += [COPY] * (limit.bit_length() - 1)
        return (*digits, *[COPY] * (width.bit_length() - 1 - len(digits)))

    def lead(self, op: Op[Undecided], axes: dict[str, Factors]) -> str:
        return next((n for n in op.inputs if self.rows & axes[n].keys()), op.inputs[0])

    def place(self, op: Op[Undecided], name: str, need: Digits) -> None:
        """Stores `name` as `need`, or exchanges it on the way to `op`."""
        if name not in self.digits:
            return
        held, src = self.digits[name], self.fills.get(name, name)
        if held != need:
            if name in self.fills or name in self.movable:
                self.digits[name] = need
                if src in self.digits:
                    self.digits[src] = need
                    self.settled.add(src)
            else:
                copied = all(h in (n, COPY) for h, n in zip(held, need, strict=True))
                self.ports[op.id, name] = held if copied else need
        self.movable.discard(src)

    def gather(self, axes: dict[str, Factors]) -> None:
        """Copies a reduced operand to every ring that would otherwise hold only a part of it."""
        plan = self.plan
        computed = {o.outputs[0] for o in plan.ops if o.kind == Kind.POINTWISE and not o.carry}
        others = {n for o in plan.ops if o.kind != Kind.CONTRACT for n in o.inputs}
        for op in plan.ops:
            name = self.lead(op, axes)
            if op.kind not in (Kind.CONTRACT, Kind.REDUCE) or name not in self.digits:
                continue
            need = self.confine(op, name)
            if self.style.wide and op.kind == Kind.REDUCE and name in self.movable | computed:
                self.digits[name] = need
                self.settled.add(name)
                continue
            if name in others:
                self.movable.discard(name)
            self.place(op, name, need)

    def confine(self, op: Op[Undecided], name: str) -> Digits:
        """Narrows the reduction ring while that wastes fewer array columns."""
        chip, site, digits = self.limits.machine.chip, self.sites[name], self.digits[name]
        widest = chip.cluster.pe.slices

        def within(ring: int) -> Digits:
            start = len(digits) - ring.bit_length() + 1
            return tuple(
                COPY if d.axis in op.reduce_axes and i < start else d for i, d in enumerate(digits)
            )

        def waste(ring: int) -> float:
            depth = prod(site.local[a] for a in op.reduce_axes)
            depth >>= sum(d.axis in op.reduce_axes for d in within(ring))
            return steps(chip, site.tensor.dtype, depth) / depth

        if op.kind == Kind.REDUCE:
            return within(widest)
        rings = [widest >> i for i in range(widest.bit_length())]
        return within(min((r for r in rings if r >= self.style.ring), key=waste))

    def join(self, axes: dict[str, Factors]) -> None:
        """Gives each other operand the coordinates of the slices that combine it."""
        for op in self.plan.ops:
            out, lead = op.outputs[0], self.lead(op, axes)
            held = self.ports.get((op.id, lead)) or self.digits.get(lead)
            if out not in self.digits or held is None:
                continue
            match op.kind:
                case Kind.CONTRACT:
                    pairs = zip(held, self.digits[out], strict=True)
                    need = tuple(b if a is COPY else a for a, b in pairs)
                    for name in op.inputs:
                        if name != lead:
                            self.place(op, name, project(need, axes[name]))
                    # A ring either divides its result completely or copies it to every slice.
                    ring = [i for i, d in enumerate(held) if d.axis in op.reduce_axes]
                    if any(self.digits[out][i] is COPY for i in ring):
                        self.digits[out] = tuple(
                            COPY if i in ring else d for i, d in enumerate(self.digits[out])
                        )
                case Kind.REDUCE:
                    self.digits[out] = project(held, axes[out])
                case Kind.TRANSFER if out not in self.fills:
                    if self.sites[out].space.chip == self.sites[lead].space.chip:
                        self.digits[out] = held
                case Kind.POINTWISE if op.carry:
                    states = self.digits.keys() & {out, *op.carry}
                    self.digits.update(dict.fromkeys(states, held))
                case Kind.POINTWISE | Kind.ROUTE:
                    peers = {self.digits.get(n) for n in op.inputs if axes[n] == axes[out]}
                    if len(peers) == 1 and out not in self.settled:
                        self.digits[out] = peers.pop() or self.digits[out]
                    for name in op.inputs:
                        if op.kind == Kind.POINTWISE or axes[name] == axes[out]:
                            self.place(op, name, project(self.digits[out], axes[name]))
                case Kind.TRANSFER | Kind.GATHER | Kind.SCATTER | Kind.TRANSPOSE | Kind.VIEW:
                    pass


def project(digits: Digits, axes: Collection[str]) -> Digits:
    return tuple(d if d.axis in axes else COPY for d in digits)
