"""Tensor-unit (`Tu`) VISA lowering for DPE, VE, TE, fused broadcast, and inter-slice scratch."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod

from ...machine import Chip
from ...machine.chip import Drain
from .. import work as wk
from ..mapping import Scalar, to_factors
from .broadcast import Placement, parse_broadcast
from .checks import bank_saturated
from .program_tree import Roots
from .schema import RawTensorOp, RawVisaShape, VisaAxisLevel, VisaBroadcast, VisaRegion

__all__ = ["Registers", "lower_tu", "shape_axes"]


@dataclass(slots=True)
class Registers:
    sizes: dict[int, int] = field(default_factory=dict)

    def record(self, var: int | None, alloc: wk.Allocation | None) -> None:
        if var is not None and alloc and alloc.memory is wk.MemorySpace.VRF:
            self.sizes[var] = alloc.slice_allocated

    def resolve(self, op: RawTensorOp, roots: Roots) -> tuple[int, ...] | None:
        reads = op.inputs.get("vrf_inputs") if isinstance(op.inputs, dict) else None
        if not isinstance(reads, tuple):
            return ()
        result: dict[int, None] = {}
        for var in reads:
            if not isinstance(var, int):
                return None
            source = roots.get(var, (var,))
            if len(source) != 1 or not self.sizes.get(source[0]):
                return None
            result[source[0]] = None
        return tuple(result)

    def bind(self, items: tuple[wk.Item, ...], uses: tuple[int, ...]) -> tuple[wk.Item, ...]:
        sizes = [self.sizes[n] for n in dict.fromkeys(uses) if self.sizes.get(n)]
        return tuple(
            item.allocate(sizes) if isinstance(item, wk.Ve) and sizes else item for item in items
        )


def shape_axes(*shapes: RawVisaShape | None) -> tuple[str, ...]:
    """Collects sorted distinct symbolic axes across non-null VISA tensor shapes."""
    return tuple(
        sorted(
            {ax for sh in shapes if sh is not None for m in sh.mappings.values() for ax in m.axes()}
        )
    )


def lower_tu(op: RawTensorOp, origin: str) -> tuple[wk.Item, ...]:
    """Lowers one `VisaOpKind.TU` statement into `Switch`, `Dpe`, `Ve`, and `Te` work items."""
    args = op.args

    def parse_dtype(raw: str) -> Scalar:
        return Scalar.parse_or(raw, Scalar.I8)

    def bytes_of(shape: RawVisaShape | None, elem_type: Scalar | str | None) -> tuple[int, int]:
        return shape.byte_size(elem_type) if shape is not None else (0, 0)

    def elems_of(shape: RawVisaShape | None) -> int:
        return shape.elements()[0] if shape is not None else 0

    fsrc = args.fetch or args.fetch_args
    context = args if args.is_main_context is not None or fsrc is None else fsrc
    unit = wk.ComputeUnit.SUB if context.is_main_context is False else wk.ComputeUnit.MAIN
    sw: tuple[wk.Switch, ...] = ()
    if fsrc is not None and fsrc.broadcast_kind not in (
        VisaBroadcast.DIRECT,
        VisaBroadcast.DIRECT_CAST,
    ):
        ftot, fsl = bytes_of(fsrc.sram_input_shape, fsrc.sram_input_element_type)
        p = parse_broadcast(fsrc.broadcast_kind)
        fu = (
            wk.ComputeUnit.SUB
            if fsrc.is_main_context is False
            else wk.ComputeUnit.MAIN
            if fsrc.is_main_context is True
            else unit
        )
        src_part = (
            tuple(
                m
                for ax, m in fsrc.sram_input_shape.mappings.items()
                if ax in (VisaAxisLevel.PARTITIONING, VisaAxisLevel.SLICE)
            )
            if fsrc.sram_input_shape is not None
            else ()
        )
        src_sl = (
            prod(m.active_size() for m in src_part)
            if src_part
            else (1 if fsrc.sram_input_shape is not None else None)
        )
        sw = (
            wk.Switch(
                origin, ftot, p.ring_size, p.label, p.slice0, fsl or None, fu,
                axes=shape_axes(fsrc.sram_input_shape), slice1=p.slice1, active_slices=src_sl,
            ),
        )  # fmt: skip
    ca, va, ta = args.contraction_args, args.ve_args, args.transpose_args
    if ca is not None:
        c_sh = ca.computation_shape or ca.input_shape
        c_dt = parse_dtype(ca.input_element_type)
        has_p = bool(c_sh and ("Partitioning" in c_sh.mappings or "Slice" in c_sh.mappings))
        act_sl = c_sh.slice_counts()[0] if has_p and c_sh is not None else 0
        fused = sw[0] if len(sw) == 1 and sw[0].unit is unit else None
        chip = Chip()
        fetch = fsrc.fs_output_shape if fsrc else None
        reads = fetch.mappings.get(VisaAxisLevel.IN_SLICE) if fetch else None
        drain = Drain()
        dwell = 1
        if ca.output_shape:
            mapping = ca.output_shape.mappings
            partition = mapping.get(VisaAxisLevel.PARTITIONING)
            order = mapping.get(VisaAxisLevel.IN_SLICE)
            spatial = to_factors(partition, partition.axis_sizes()) if partition else None
            temporal = to_factors(order, order.axis_sizes()) if order else None
            if temporal and args.output_shape:
                target = args.output_shape.mappings.get(VisaAxisLevel.IN_SLICE)
                storage = to_factors(target, target.axis_sizes()) if target else None
                if storage and temporal[-1].axis != storage[-1].axis:
                    dwell = temporal[-1].extent
            if spatial and temporal and va and va.is_inter_slice():
                ring = prod(f.extent for f in spatial[1:])
                if ring in (2, 4, 8, 16, 32, 64):
                    columns = temporal[-1].extent if len(temporal) > 1 else 1
                    groups = temporal[-2].extent if len(temporal) > 1 else 1
                    drain = Drain(ring, columns, groups, ta is not None, va.vau is not None)
        trf_dt = parse_dtype(ca.trf_element_type or ca.input_element_type)
        acc = c_sh.mappings.get(VisaAxisLevel.ACCESS) if c_sh else None
        read_w = trf_dt.byte_size(acc.active_size()) if acc else 0
        trf_in = ca.trf_shape.mappings.get(VisaAxisLevel.IN_SLICE) if ca.trf_shape else None
        trf_rows = trf_dt.byte_size(trf_in.active_size()) // read_w if trf_in and read_w > 0 else 0
        dpe = wk.Dpe(
            origin,
            elems_of(c_sh),
            c_dt,
            unit,
            drain=drain,
            dwell=dwell,
            active_slices=act_sl if 0 < act_sl < chip.slices else None,
            axes=shape_axes(ca.computation_shape, ca.input_shape, args.output_shape),
            inter_slice=bool(va and va.is_inter_slice()),
            fetch=fused,
            uses_ve=bool(va and (va.vau is not None or va.is_inter_slice())),
            output=parse_dtype(args.output_element_type) if args.output_element_type else None,
            fetch_bytes=reads.active_size() * chip.cluster.switch.packet_bytes
            if fused and reads
            else 0,
            commit_bytes=bytes_of(args.output_shape, args.output_element_type)[1]
            if args.output_shape and args.output_shape.region in (VisaRegion.SRAM, VisaRegion.DM)
            else 0,
            trf_rows_per_bank=trf_rows,
            trf_read_bytes=read_w or 64,
            pe_mask=Placement.of(c_sh).pe_mask if c_sh else 0,
        )
        if c_sh and (rows := c_sh.mappings.get(VisaAxisLevel.TRF_MAC_ROWS)) and rows.active_size():
            dpe = dpe.issued(chip, rows.active_size())
        return (dpe,) if fused is not None else (*sw, dpe)
    vrf_raw = op.inputs.get("vrf_inputs") if isinstance(op.inputs, dict) else None
    vrf_slots = len(vrf_raw) if isinstance(vrf_raw, tuple) else 0
    ve_active = va is not None and (
        va.vau is not None or va.is_inter_slice() or (not sw and ta is None)
    )
    if va is not None and ve_active:
        source = fsrc if fsrc and fsrc.sram_input_shape else args
        shape = source.sram_input_shape
        elem_type = source.sram_input_element_type or args.sram_input_element_type
        sig_sh = va.signature.input_shape if va.signature else None
        fb_ops = elems_of(sig_sh or args.output_shape)
        output = Scalar.parse_or(args.output_element_type, Scalar.BF16)
        ve_dt = Scalar.parse_or(va.vau.input_element_type, output) if va.vau else output
        v_tot, v_sl, sfu_n, red_n, lin_n = (
            va.vau.profile() if va.vau is not None else (0, 0, 0, 0, 1)
        )
        run = None
        packets = None
        alternate = False
        dwell = 1
        if fsrc and fsrc.fs_output_shape and shape:
            mapping = fsrc.fs_output_shape.mappings
            order = mapping.get(VisaAxisLevel.IN_SLICE)
            factors = (to_factors(order, order.axis_sizes()) or ()) if order else ()
            access = mapping.get(VisaAxisLevel.ACCESS)
            if fsrc.interleave_label and va.vau and va.vau.split_layer == "Buffering":
                elements = shape.elements()[1]
                packets = (elements + 7) // 8
                operands = prod(f.extent for f in factors if f.axis == fsrc.interleave_label)
                if v_sl == elements * operands:
                    v_tot, v_sl = v_tot // operands, elements
                run = next(
                    (
                        prod(x.extent for x in factors[i + 1 :])
                        for i, f in enumerate(factors)
                        if f.axis == fsrc.interleave_label
                    ),
                    0,
                )
            elif va.is_inter_slice() and va.execution_order == "VruFirst":
                width = access.active_size() if access and unit is wk.ComputeUnit.SUB else 8
                packets = (shape.elements()[1] + width - 1) // width
                if args.output_shape and factors:
                    owners = args.output_shape.mappings.get(VisaAxisLevel.PARTITIONING)
                    alternate = bool(owners and factors[-1].axis in owners.axes())
                    if alternate:
                        dwell = factors[-1].extent
        ve: tuple[wk.Item, ...] = (
            wk.Ve(
                origin,
                v_tot or fb_ops,
                vrf_slots,
                unit,
                va.is_inter_slice(),
                ve_dt,
                slice_ops=v_sl if v_sl > 0 else None,
                sfu_ops=sfu_n,
                reduce_stages=red_n,
                linear_stages=lin_n,
                run=run,
                packets=packets,
                route_first=va.execution_order != "VauFirst",
                interleaved_owner=alternate,
                dwell=dwell,
                axes=shape_axes(sig_sh, args.output_shape),
                fetch_bytes=(
                    shape.byte_size(elem_type)[1] * (2 if run is not None else 1)
                    if shape and shape.region in (VisaRegion.SRAM, VisaRegion.DM) and not sw
                    else 0
                ),
                commit_bytes=(
                    bytes_of(args.output_shape, output)[1]
                    if args.output_shape
                    and args.output_shape.region in (VisaRegion.SRAM, VisaRegion.DM)
                    else 0
                ),
                bank_saturated=bank_saturated(shape, fsrc.fs_output_shape if fsrc else None, ve_dt),
                pe_mask=Placement.of(shape).pe_mask if shape else 0,
            ),
        )
    else:
        v_tot, ve = 0, ()
    if ta is not None:
        sc = parse_dtype(ta.element_type or args.output_element_type)
        te_sh = ta.te_input_shape or ta.input_shape or args.output_shape
        te_tot, te_sl = bytes_of(te_sh, sc)
        sl_b = te_sl if ta.te_input_shape is not None and te_sl > 0 else None
        if ve and va is not None and va.vau is not None and v_tot >= te_tot:
            te: tuple[wk.Item, ...] = ()
        else:
            dm_src = (fsrc.sram_input_shape if fsrc else None) or args.sram_input_shape
            sat, pm = bank_saturated(dm_src, te_sh, sc), Placement.of(te_sh).pe_mask if te_sh else 0
            ax = shape_axes(te_sh, args.output_shape)
            te = (wk.Te(origin, te_tot, 1, sc, sl_b, ax, unit, sat, pm),)
    else:
        te = ()
    return (*sw, *ve, *te)
