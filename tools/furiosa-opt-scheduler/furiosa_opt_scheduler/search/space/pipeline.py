from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import reduce
from operator import or_

from ...cost.events import Event, EventGraph
from ...ir import OpId, work
from ...ir import mapping as mp
from ...ir.plan import Decided, Kind, Op, Plan, Tensor, Undecided
from ...ir.work import MemorySpace as Mem
from ...structures.cycle import Clock
from .legality import Limits, Placement
from .resources import Candidate

__all__ = ["Pipeline", "realize"]


@dataclass(frozen=True, slots=True)
class Pipeline:
    rows: tuple[Candidate, ...]
    trips: int
    limits: Limits
    batch: int = 1
    clock: Clock | None = None
    tiles: int = 1

    def uniform(self, groups: Iterable[Sequence[Candidate]]) -> bool:
        return all(
            row.inputs == base.inputs
            and row.outputs == base.outputs
            and self.buffers(row.op) == self.buffers(base.op)
            and self.scratch(row) == self.scratch(base)
            for base, group in zip(self.rows, groups, strict=True)
            for row in group[1:]
        )

    @staticmethod
    def scratch(row: Candidate) -> int:
        if row.op.kind != Kind.CONTRACT or any(p.memory == Mem.TRF for p in row.inputs):
            return 0
        return max((i.slice_bytes or 0 for i in row.items if isinstance(i, work.Sram)), default=0)

    def source(self, op: Op[Decided], name: str, trip: int) -> str:
        return op.carry.get(name, name) if trip >= self.tiles else name

    def memory(self) -> work.Memory | None:
        slots: dict[str, int] = {}
        aliases: dict[str, str] = {}
        places: dict[str, Placement] = {}
        dm = local = trf = vrf = scratch = 0
        for row in self.rows:
            op = row.op
            count = self.buffers(op)
            if op.kind == Kind.VIEW:
                src = op.inputs[0]
                aliases[op.outputs[0]] = aliases.get(src, src)
                count = 0
            for p in (*row.inputs, *row.outputs):
                if places.setdefault(p.tensor.id, p) != p:
                    return None
                if p in row.outputs:
                    slots[p.tensor.id] = count
                if p.memory == Mem.HBM and op.kind != Kind.TRANSFER and not op.windows:
                    dm += p.volume * count
                    slices = self.limits.machine.chip.slices
                    local += (p.volume + slices - 1) // slices * count
            scratch = max(scratch, self.scratch(row))
        # A command-free state may persist, but cannot rotate through an unclocked alias.
        idle = {r.op.outputs[0]: r.op.inputs[0] for r in self.rows if not r.items}
        written = {n for r in self.rows if r.items and r.op.phase == "body" for n in r.op.outputs}
        overwritten: set[str] = set()
        for row in self.rows:
            for initial, update in row.op.carry.items():
                if self.tiles > 1 and places[update].memory != Mem.HBM:
                    return None
                if not row.items and update not in row.op.outputs:
                    return None
                if (
                    update in idle
                    and update not in aliases
                    and (row.items or idle[update] != initial)
                ):
                    return None
                # A carried slice must outlive the next write to its parent.
                if update in aliases and aliases[update] not in written - overwritten:
                    return None
                a, b = places[initial], places[update]
                if a.space != b.space or a.memory != b.memory:
                    return None
            if aliases and self.trips > 1 and row.op.phase == "body":
                overwritten.update(name for name in row.op.outputs if slots[name] == 1)
        for name, p in places.items():
            copies = slots.get(name, 1)
            dm += copies * p.dm
            local += copies * p.per_slice if p.memory == Mem.DM else 0
            trf += copies * p.per_slice if p.memory == Mem.TRF else 0
            vrf += copies * p.per_slice if p.memory == Mem.VRF else 0
        trf += scratch
        machine = self.limits.machine
        for row in self.rows:
            if row.op.kind == Kind.CONTRACT and len(row.outputs) == 2:
                reg = row.inputs[1]
                mass = row.outputs[1]
                packet = machine.chip.cluster.pe.tu.ve.ways
                extra = mass.per_slice * (packet - 1) * slots[mass.tensor.id]
                dm += extra * mass.slices
                local += extra
                trf += (
                    reg.per_slice
                    * packet
                    * slots[reg.tensor.id]
                    // (row.outputs[0].per_slice // mass.per_slice)
                )
        sram = machine.chip.cluster.pe.sram
        if (
            not self.limits.fits(dm)
            or local > self.limits.compiler.slice_dm_limit(machine)
            or trf > sram.trf
            or vrf > sram.vrf_usable
        ):
            return None
        return work.Memory(dm, local, trf, vrf)

    def buffers(self, op: Op[Decided]) -> int:
        if self.clock and op.id in self.clock.positions:
            return self.clock.positions[op.id].slots
        trips = self.trips // self.batch if op.phase == "window" else self.trips
        offset = abs(op.sequence.offset) if isinstance(op.sequence, mp.Shift) else 0
        if op.phase not in ("body", "window"):
            return op.buffers
        return min(trips, max(op.buffers, 1 + offset))

    def graph(self, memory: work.Memory, groups: int = 1) -> tuple[EventGraph, tuple[int, ...]]:
        events: list[Event] = []
        edges: list[tuple[int, int]] = []
        priority: list[int] = []
        issues: dict[int, int] = {}
        locks = [reduce(or_, (cmd.locks for cmd in r.commands), 0) for r in self.rows]
        writers: dict[str, tuple[int, ...]] = {}
        readers: dict[tuple[str, int], set[int]] = defaultdict(set)
        last: dict[str, tuple[str, int]] = {}
        count = len(self.rows)
        origin = (
            min((p.start(self.clock.ii) for p in self.clock.positions.values()), default=0)
            if self.clock
            else 0
        )
        feedback = {n for row in self.rows for n in row.op.carry.values()}
        boundary: dict[int, dict[str, tuple[int, ...]]] = {}
        for step in range(groups * (self.trips + 2)):
            group, phase_index = divmod(step, self.trips + 2)
            trip = phase_index - 1
            time = group * self.trips + trip
            if trip < 0:
                # Carry resets, but the physical slots still owe reads to the preceding group.
                writers.clear()
                last.clear()
            phase = "before" if trip < 0 else "after" if trip == self.trips else "body"
            layer, tile = divmod(trip, self.tiles)
            previous = writers.copy() if self.tiles == 1 else boundary.get(tile, {})
            old_slots = last.copy()
            for i, row in enumerate(self.rows):
                op = row.op
                window = op.phase == "window" and phase == "body" and trip % self.batch == 0
                if op.phase != phase and not window:
                    continue
                if op.kind == Kind.VIEW:
                    src, dst = op.inputs[0], op.outputs[0]
                    writers[dst] = writers.get(src, ())
                    if src in last:
                        last[dst] = last[src]
                    continue
                seq = op.sequence
                release = 0.0
                if self.clock and op.id in self.clock.positions:
                    start = self.clock.positions[op.id].start(self.clock.ii)
                    rank = time * self.clock.ii + start - origin
                    release = rank / 1e6
                    issues[len(events)] = i
                elif isinstance(seq, mp.Shift):
                    assert isinstance(seq.axis, mp.At)
                    rank = (
                        time + seq.offset * (self.batch if window else 1)
                    ) * count + seq.axis.index
                else:
                    assert isinstance(seq, mp.At)
                    rank = time * count + seq.index
                if self.clock and op.phase != "body":
                    rank = (time + int(op.phase == "before")) * self.clock.ii + i
                    if op.phase == "before" and any(r.op.carry for r in self.rows):
                        rank -= self.clock.ii
                deps: set[int] = set()
                used: set[tuple[str, int]] = set()
                for name in op.inputs:
                    source = self.source(op, name, trip)
                    carry = source != name
                    deps.update((previous if carry else writers).get(source, ()))
                    slot = (old_slots if carry else last).get(source)
                    if carry and self.tiles > 1:
                        slot = (source, tile)
                    if slot is not None:
                        used.add(slot)
                slot_index = (time // self.batch if window else time) % self.buffers(op)
                if op.phase in ("before", "after"):
                    slot_index = group % self.buffers(op)
                if self.tiles > 1 and feedback.intersection(op.outputs):
                    slot_index = tile
                for name in op.outputs:
                    output = (name, slot_index)
                    deps.update(readers.pop(output, ()))
                for item in row.items:
                    idx = len(events)
                    edges.extend((j, idx) for j in deps)
                    coord = (("group", group), ("trip", trip))
                    if self.tiles > 1:
                        coord += (("layer", layer), ("tile", tile))
                    events.append(Event(OpId(i), coord, item, (op.stage or op.id,), release))
                    priority.append(rank)
                    deps = {idx}
                for slot in used:
                    readers[slot].update(deps)
                for name in op.outputs:
                    writers[name] = tuple(deps)
                    last[name] = (name, slot_index)
                    readers[last[name]].update(deps)
            if self.tiles > 1 and phase == "body":
                boundary[tile] = {name: writers[name] for name in feedback}
        # A delayed producer must keep its place even if a later trip is already ready.
        tails: dict[int, int] = {}
        for idx in sorted(issues, key=priority.__getitem__):
            mask = locks[issues[idx]]
            end = idx + len(self.rows[issues[idx]].items) - 1
            prior: set[int] = set()
            while mask:
                bit = mask & -mask
                if bit in tails:
                    prior.add(tails[bit])
                tails[bit] = end
                mask ^= bit
            edges.extend((src, idx) for src in prior)
        return EventGraph(tuple(events), tuple(edges), memory), tuple(priority)


def realize(
    source: Plan[Undecided], rows: tuple[Candidate, ...], limits: Limits
) -> tuple[Plan[Decided], EventGraph, tuple[int, ...]] | None:
    pipeline = Pipeline(rows, 1, limits)
    memory = pipeline.memory()
    if memory is None:
        return None
    places = {p.tensor.id: p for row in rows for p in (*row.inputs, *row.outputs)}
    tensors = tuple(
        Tensor[Decided](
            id=t.id,
            axes=t.axes,
            dtype=t.dtype,
            memory=places[t.id].memory,
            space=places[t.id].space,
        )
        for t in source.tensors
    )
    plan = Plan[Decided](chips=source.chips, tensors=tensors, ops=tuple(r.op for r in rows))
    return plan, *pipeline.graph(memory)
