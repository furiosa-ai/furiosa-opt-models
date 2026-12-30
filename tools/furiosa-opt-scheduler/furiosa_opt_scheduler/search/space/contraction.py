from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil, prod

from ...ir import work
from ...ir.mapping import Scalar
from ...ir.plan import Factors, Method, Op, Undecided
from ...machine.chip import Chip, Drain
from .legality import Limits, Placement
from .operands import Operands

__all__ = ["Contraction", "steps"]


def steps(chip: Chip, dtype: Scalar, depth: int) -> int:
    """Column slots that one output spends to reduce `depth` elements.

    Fetches fill whole packets, and only one vector of row results leaves per cycle.
    """
    lanes = chip.cluster.switch.packet_bytes * 8 // dtype.bits
    dpe = chip.cluster.pe.tu.dpe
    columns = dpe.fp8_cols if dtype.bits <= 8 else dpe.bf16_cols
    return max(columns, ceil(depth / lanes) * lanes)


@dataclass(frozen=True, slots=True)
class Contraction:
    chip: Chip
    op: Op[Undecided]
    inputs: tuple[Placement, ...]
    outputs: tuple[Placement, ...]
    slices: int

    def forms(
        self, count: int, sizes: Factors, turns: tuple[work.Item, ...]
    ) -> Iterator[tuple[Method, tuple[work.Item, ...]]]:
        """Keeps one operand in registers and fetches the other, through the switch if needed.

        Without a switch, the second operand fills the registers only if the first cannot.
        """
        op, unit = self.op, self.chip.cluster.pe.tu.dpe.unit
        if len(self.inputs) != 2 or any(
            p.memory == work.MemorySpace.VRF for p in (*self.inputs, *self.outputs)
        ):
            return
        filled = [p for p in self.inputs if p.memory == work.MemorySpace.TRF]
        allowed = {Method(unit.value), Method.STREAM_MAIN}
        if len(filled) > 1 or op.methods and not allowed.intersection(op.methods) and not filled:
            return
        (turn,) = turns if len(turns) == 1 else (None,)
        for reg in filled or self.inputs:
            (other,) = (p for p in self.inputs if p is not reg)
            fetch = (
                turn if isinstance(turn, work.Switch) and turn.origin == other.tensor.id else None
            )
            if fetch and fetch.unit != unit:
                continue
            if any(isinstance(t, work.Switch) for t in turns) and not fetch:
                continue
            free = self.outputs[0].tensor.axes.keys() - other.tensor.axes.keys()
            rows = reg.space.local_size(reg.tensor.axes, set(free))
            if (filled and op.strip) or any(
                a not in free or sizes[a] % n for a, n in op.strip.items()
            ):
                continue
            parts = prod(sizes[a] // n for a, n in op.strip.items())
            if rows % parts or not Limits.legal_contraction(reg, op.reduce_axes):
                continue
            if issued := self.issue(count, fetch, reg, rows, parts):
                method = Method.SWITCH_MAIN if fetch else Method(unit.value)
                yield method, issued if fetch else (*turns, *issued)
                if streamed := self.stream(reg, parts):
                    yield Method.STREAM_MAIN, (*turns, *streamed)
                if not turns:
                    return

    def stream(self, reg: Placement, parts: int) -> tuple[work.Item, ...]:
        """Streamed block-scaled sub-byte contraction on Main without upfront tile restore."""
        if len(self.outputs) != 1:
            return ()
        sub = [p for p in self.inputs if p.tensor.dtype.stream_stages() > 0.0]
        if len(sub) != 1 or sub[0].memory == work.MemorySpace.TRF:
            return ()
        packed = sub[0]
        (act,) = (p for p in self.inputs if p is not packed)
        act_free = self.outputs[0].tensor.axes.keys() - packed.tensor.axes.keys()
        act_rows = act.space.local_size(act.tensor.axes, set(act_free))
        if reg is act:
            part_rows, sub_parts = act_rows // parts, 1
        else:
            part_rows, sub_parts = act_rows, parts
        dpe = self.chip.cluster.pe.tu.dpe
        groups = max(1, ceil(part_rows / dpe.mac_rows))
        elems = packed.per_slice * 8 // packed.tensor.dtype.bits
        scale_b = max(8, packed.tensor.dtype.scale_bytes(elems))
        dtype = max((p.tensor.dtype for p in self.inputs), key=lambda d: d.bits)
        ve_dt = dtype if dtype.bits >= 8 else Scalar.BF16
        # Two linear stages avoid the single-stage BF16 2-cycle/packet floor in duration pricing.
        half_ops = ceil((elems // sub_parts) * groups * packed.tensor.dtype.stream_stages() / 2)
        item = work.Ve(
            self.op.id,
            half_ops * self.slices,
            0,
            work.ComputeUnit.MAIN,
            dtype=ve_dt,
            slice_ops=half_ops,
            linear_stages=2,
            fetch_bytes=(packed.per_slice + scale_b) // sub_parts,
            commit_bytes=self.outputs[0].per_slice // parts,
        )
        return (item,) * parts

    def issue(
        self, count: int, fetch: work.Switch | None, reg: Placement, rows: int, parts: int
    ) -> tuple[work.Item, ...]:
        pe = self.chip.cluster.pe
        out = self.outputs[0]
        dtype = max((p.tensor.dtype for p in self.inputs), key=lambda d: d.bits)
        packet = pe.tu.ve.ways
        written = out.per_slice
        if len(self.outputs) > 1:
            if len(self.outputs) != 2 or not self.op.fused or reg is not self.inputs[1]:
                return ()
            mass = self.outputs[1]
            if (
                mass.per_slice * rows != written
                or reg.per_slice * (rows + packet) > pe.sram.trf * rows
            ):
                return ()
            written += packet * mass.per_slice
            count += count // rows * packet
            rows += packet
        ring = Operands.of(self.inputs).owners(self.op.reduce_axes)
        if ring > pe.slices:
            return ()
        wide = dtype.bits <= 8
        reduced = {
            a: p.tensor.axes[a]
            for p in self.inputs
            for a in self.op.reduce_axes
            if a in p.tensor.axes
        }
        outer = prod(
            max(prod(p.owners((a,), m) for m in p.space.levels[:2]) for p in self.inputs)
            for a in reduced
        )
        depth = max(1, prod(reduced.values()) // (outer * ring))
        count = ceil(count * steps(self.chip, dtype, depth) / depth)
        turned = out.tensor.dtype.bits < 32 and ring > 1
        drained = (packet // (2 if wide else 1)) if turned else 2
        drain = Drain(ring, drained, max(1, rows // parts // packet), turned, wide)
        body = work.Dpe(
            self.op.id,
            count // parts,
            dtype,
            pe.tu.dpe.unit,
            active_slices=self.slices,
            inter_slice=ring > 1,
            fetch=fetch,
            output=out.tensor.dtype,
            commit_bytes=written // parts,
            drain=drain,
        ).mapped(self.chip, rows // parts)
        dequant: tuple[work.Item, ...] = ()
        for operand in self.inputs:
            if stages := operand.tensor.dtype.dequant_stages():
                elems = operand.per_slice * 8 // operand.tensor.dtype.bits
                scale_b = max(8, operand.tensor.dtype.scale_bytes(elems))
                ve_dt = dtype if dtype.bits >= 8 else Scalar.BF16
                dequant += (
                    work.Ve(
                        self.op.id,
                        elems * self.slices // parts,
                        0,
                        work.ComputeUnit.MAIN,
                        dtype=ve_dt,
                        slice_ops=elems // parts,
                        linear_stages=stages,
                        fetch_bytes=(operand.per_slice + scale_b) // parts,
                        commit_bytes=(elems * (ve_dt.bits // 8)) // parts,
                    ),
                )
        if reg.memory == work.MemorySpace.TRF:
            return (*dequant, body) * parts
        size, tail = divmod(reg.per_slice, parts)
        if tail or size % 8 or size > pe.sram.trf:
            return ()
        fill = work.Sram(
            self.op.id,
            size * self.slices,
            max(1, self.slices // pe.slices),
            False,
            slice_bytes=size,
            unit=work.ComputeUnit.SUB,
        )
        return (*dequant, fill, body) * parts
