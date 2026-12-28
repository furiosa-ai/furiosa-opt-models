from dataclasses import dataclass
from math import prod

from ...ir import mapping, work
from ...ir.plan import Op, Undecided
from ...machine.chip import Chip, Drain
from .legality import Placement

__all__ = ["Contraction"]


@dataclass(frozen=True, slots=True)
class Contraction:
    chip: Chip
    op: Op[Undecided]
    inputs: tuple[Placement, ...]
    outputs: tuple[Placement, ...]
    slices: int
    rows: int
    parts: int

    def issue(self, count: int, fetch: work.Switch | None, reg: Placement) -> tuple[work.Item, ...]:
        pe = self.chip.cluster.pe
        out = self.outputs[0]
        dtype = self.inputs[0].tensor.dtype
        packet = pe.tu.ve.ways
        rows = self.rows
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
        ring = max(
            prod(
                f.extent
                for f in mapping.to_factors(p.space.slice, p.tensor.axes) or ()
                if f.axis in self.op.reduce_axes
            )
            for p in self.inputs
        )
        if ring > pe.slices:
            return ()
        wide = dtype.bits <= 8
        turned = out.tensor.dtype.bits < 32 and ring > 1
        columns = (packet // (2 if wide else 1)) if turned else 2
        drain = Drain(ring, columns, max(1, rows // self.parts // packet), turned, wide)
        body = work.Dpe(
            self.op.id,
            count // self.parts,
            dtype,
            pe.tu.dpe.unit,
            active_slices=self.slices,
            inter_slice=ring > 1,
            fetch=fetch,
            output=out.tensor.dtype,
            commit_bytes=written // self.parts,
            drain=drain,
        ).mapped(self.chip, rows // self.parts)
        if reg.memory == work.MemorySpace.TRF:
            return (body,)
        size, tail = divmod(reg.per_slice, self.parts)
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
        return (fill, body) * self.parts
