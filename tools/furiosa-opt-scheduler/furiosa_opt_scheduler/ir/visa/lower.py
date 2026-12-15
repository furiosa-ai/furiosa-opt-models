"""Statement-level VISA JSON lowering onto `ir.work.Item` and `Allocation` records."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..mapping import Scalar
from ..work import (
    Allocation,
    ComputeUnit,
    Dpe,
    Engine,
    Hbm,
    HbmDirection,
    Item,
    Link,
    LinkKind,
    MemorySpace,
    Sram,
    Switch,
    Te,
    Ve,
)
from .broadcast import Placement, RemapLayout, parse_broadcast
from .schema import (
    IN_SLICE_AXES,
    RawTensorOp,
    RawVisaShape,
    VisaBroadcast,
    VisaOpKind,
    VisaRegion,
)

__all__ = ["DefinedAlloc", "LoweredOp", "lower_op", "sram_alloc"]


@dataclass(frozen=True, slots=True)
class DefinedAlloc:
    """Pairs an SSA variable id with its newly allocated on-chip buffer."""

    var: int
    alloc: Allocation


@dataclass(frozen=True, slots=True)
class LoweredOp:
    """Pure projection of one VISA `TensorOp` into work items and an optional allocation."""

    items: tuple[Item, ...]
    alloc: Allocation | None = None
    defined: DefinedAlloc | None = None
    scratch: Allocation | None = None


def lower_op(tag: VisaOpKind | str, op: RawTensorOp, origin: str, chips: int) -> LoweredOp:
    """Projects one VISA `TensorOp` onto `work.Item`s and an optional output `Allocation`."""
    args = op.args

    def parse_dtype(raw: str) -> Scalar:
        return Scalar.parse(raw) if raw else Scalar.I8

    def bytes_of(shape: RawVisaShape | None, elem_type: Scalar | str | None) -> tuple[int, int]:
        return shape.byte_size(elem_type) if shape is not None else (0, 0)

    def elems_of(shape: RawVisaShape | None) -> int:
        return shape.elements()[0] if shape is not None else 0

    def project_items() -> tuple[Item, ...]:
        match tag:
            case VisaOpKind.DMA:
                total_b, slice_b = bytes_of(args.input_shape, args.input_element_type)
                match (args.input_buffer_type, args.output_buffer_type):
                    case (VisaRegion.DRAM, VisaRegion.DRAM):
                        if chips > 1:
                            return (Link(origin, total_b, chips, LinkKind.PCIE),)
                        return (
                            Hbm(origin, total_b, max(slice_b, 1), HbmDirection.RW, Engine.TDMA),
                        )
                    case (VisaRegion.DRAM, _):
                        pl = Placement.of(args.output_shape)
                        out_b, _ = bytes_of(
                            args.output_shape, args.output_element_type or args.input_element_type
                        )
                        reps = max(1, out_b // total_b) if total_b > 0 and out_b > total_b else 1
                        return (
                            Hbm(
                                origin, total_b, max(slice_b, 1), HbmDirection.READ, Engine.TDMA,
                                pl.clusters, pl.pes, pl.slices, reps,
                            ),
                        )  # fmt: skip
                    case (_, VisaRegion.DRAM):
                        pl = Placement.of(args.input_shape)
                        return (
                            Hbm(
                                origin, total_b, max(slice_b, 1), HbmDirection.WRITE, Engine.TDMA,
                                pl.clusters, pl.pes, pl.slices,
                            ),
                        )  # fmt: skip
                    case _:
                        out_b, _ = bytes_of(
                            args.output_shape, args.output_element_type or args.input_element_type
                        )
                        rm = RemapLayout.between(args.input_shape, args.output_shape)
                        return (
                            Sram(
                                origin, max(total_b, out_b), rm.pes, rm.cross_cluster,
                                active_slices=rm.slices, cross_pe=rm.cross_pe,
                            ),
                        )  # fmt: skip
            case VisaOpKind.DMA_GATHER:
                total_b, slice_b = bytes_of(args.values_shape, args.element_type)
                if args.values_shape is None or total_b <= 0:
                    return ()
                pl = Placement.of(args.values_shape)
                reqs = elems_of(args.indices_shape) if args.indices_shape is not None else 0
                return (
                    Hbm(
                        origin, total_b, max(slice_b, 1), HbmDirection.GATHER, Engine.TDMA,
                        pl.clusters, pl.pes, pl.slices, requests=reqs if reqs > 0 else None,
                    ),
                )  # fmt: skip
            case VisaOpKind.DMA_SCATTER:
                total_b, slice_b = bytes_of(args.updates_shape, args.element_type)
                if args.updates_shape is None or total_b <= 0:
                    return ()
                pl = Placement.of(args.updates_shape)
                return (
                    Hbm(
                        origin, total_b, max(slice_b, 1), HbmDirection.WRITE, Engine.TDMA,
                        pl.clusters, pl.pes, pl.slices,
                    ),
                )  # fmt: skip
            case VisaOpKind.STO_TRF | VisaOpKind.STO_VRF:
                src = args.fetch if args.fetch is not None else args
                total_b, slice_b = bytes_of(src.sram_input_shape, src.sram_input_element_type)
                bcast = src.broadcast_kind
                direct = bcast in (VisaBroadcast.DIRECT, VisaBroadcast.DIRECT_CAST)
                if direct:
                    extra: tuple[Item, ...] = ()
                else:
                    p = parse_broadcast(bcast)
                    extra = (
                        Switch(
                            origin, total_b, p.ring_size, p.label, p.slice0,
                            slice_b if slice_b > 0 else None,
                        ),
                    )  # fmt: skip
                fill = Sram(origin, total_b, 8, False, slice_bytes=slice_b if direct else None)
                return (fill, *extra)
            case VisaOpKind.TU:
                unit = ComputeUnit.SUB if args.is_main_context is False else ComputeUnit.MAIN
                ca = args.contraction_args
                dpe = (
                    (Dpe(
                        origin, elems_of(ca.computation_shape or ca.input_shape),
                        parse_dtype(ca.input_element_type), unit,
                    ),)
                    if ca is not None else ()
                )  # fmt: skip
                vrf_raw = op.inputs.get("vrf_inputs") if isinstance(op.inputs, dict) else None
                vrf_slots = len(vrf_raw) if isinstance(vrf_raw, tuple) else 0
                va = args.ve_args
                sig_sh = va.signature.input_shape if va and va.signature else None
                ve = (
                    (Ve(
                        origin, elems_of(sig_sh or args.output_shape),
                        vrf_slots, unit, va.is_inter_slice(),
                    ),)
                    if va else ()
                )  # fmt: skip
                scalar = parse_dtype(args.output_element_type)
                ta = args.transpose_args
                te_sh = (ta.input_shape or args.output_shape) if ta is not None else None
                te = (Te(origin, bytes_of(te_sh, scalar)[0], 1, scalar),) if ta else ()
                return (*dpe, *ve, *te)
            case VisaOpKind.PCIE_DMA | VisaOpKind.ALL_REDUCE | VisaOpKind.COLLECTIVE:
                total_b, _ = bytes_of(args.input_shape, args.input_element_type)
                return (Link(origin, total_b, chips, LinkKind.PCIE),)
            case VisaOpKind.TENSOR_DMA_SRAM_REDISTRIBUTE:
                shape = args.output_shape or args.input_shape
                elem = args.output_element_type or args.input_element_type or args.element_type
                total_b, _ = bytes_of(shape, elem)
                placement = Placement.of(shape)
                return (
                    Sram(origin, total_b, placement.pes or 8, True, active_slices=placement.slices),
                )
            case _:
                return ()

    items = project_items()
    scratch: Allocation | None = None
    if (
        tag is VisaOpKind.TU
        and (ca := args.contraction_args) is not None
        and ca.output_shape is not None
        and args.output_shape is not None
        and (ca_sl := ca.output_shape.slice_counts())[0] > args.output_shape.slice_counts()[0]
    ):
        scratch = sram_alloc(origin, args.output_shape, "Float32", allocated_slices=ca_sl[1])
    writes_existing = op.write_view_target() is not None
    out_shape = args.output_shape or args.trf_shape or args.values_shape
    out_dtype = args.output_element_type or args.trf_element_type or args.element_type
    if (
        tag is not VisaOpKind.LOW_LEVEL_RESHAPE
        and not writes_existing
        and (alloc := sram_alloc(origin, out_shape, out_dtype)) is not None
    ):
        out_v = op.output_var()
        defined = DefinedAlloc(out_v, alloc) if out_v is not None else None
        return LoweredOp(items, alloc, defined, scratch)
    return LoweredOp(items, scratch=scratch)


def sram_alloc(
    origin: str, shape: RawVisaShape | None, elem_type: str | None, *, allocated_slices: int = 0
) -> Allocation | None:
    """Projects one on-chip VISA shape onto a 256-byte-aligned per-active-slice `Allocation`."""
    if shape is None:
        return None
    match shape.region:
        case VisaRegion.TRF | VisaRegion.VRF:
            _, slice_b = shape.byte_size(elem_type)
            mem = MemorySpace.TRF if shape.region is VisaRegion.TRF else MemorySpace.VRF
            return Allocation(origin, mem, slice_b, slice_b)
        case VisaRegion.SRAM | VisaRegion.DM:
            if not shape.mappings:
                return None
            scalar = Scalar.parse(elem_type) if elem_type else Scalar.I8
            in_slice = math.prod(
                max(m.active_size(), 1) for ax, m in shape.mappings.items() if ax in IN_SLICE_AXES
            )
            slices = allocated_slices or shape.slice_counts()[0]
            axes = tuple(sorted({ax for m in shape.mappings.values() for ax in m.axes()}))
            in_slice_b = scalar.byte_size(in_slice)
            live_b = in_slice_b * slices
            aligned = ((in_slice_b + 255) // 256) * 256 if in_slice_b else 0
            return Allocation(origin, MemorySpace.DM, max(live_b, aligned * slices), live_b, axes)
        case _:
            return None
