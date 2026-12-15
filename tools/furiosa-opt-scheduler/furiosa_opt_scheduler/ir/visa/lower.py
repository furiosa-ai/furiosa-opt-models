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
from .schema import (
    IN_SLICE_AXES,
    SLICE_AXES,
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
                        return (
                            (Link(origin, total_b, chips, LinkKind.PCIE),)
                            if chips > 1
                            else (
                                Hbm(origin, total_b, max(slice_b, 1), HbmDirection.RW, Engine.TDMA),
                            )
                        )
                    case (VisaRegion.DRAM, _):
                        return (
                            Hbm(origin, total_b, max(slice_b, 1), HbmDirection.READ, Engine.TDMA),
                        )
                    case (_, VisaRegion.DRAM):
                        return (
                            Hbm(origin, total_b, max(slice_b, 1), HbmDirection.WRITE, Engine.TDMA),
                        )
                    case _:
                        out_b, _ = bytes_of(
                            args.output_shape, args.output_element_type or args.input_element_type
                        )
                        return (Sram(origin, max(total_b, out_b), 8, False),)
            case VisaOpKind.DMA_GATHER:
                total_b, slice_b = bytes_of(args.values_shape, args.element_type)
                return (
                    (Hbm(origin, total_b, max(slice_b, 1), HbmDirection.GATHER, Engine.TDMA),)
                    if args.values_shape is not None and total_b > 0
                    else ()
                )
            case VisaOpKind.DMA_SCATTER:
                total_b, slice_b = bytes_of(args.updates_shape, args.element_type)
                return (
                    (Hbm(origin, total_b, max(slice_b, 1), HbmDirection.WRITE, Engine.TDMA),)
                    if args.updates_shape is not None and total_b > 0
                    else ()
                )
            case VisaOpKind.STO_TRF | VisaOpKind.STO_VRF:
                src = args.fetch if args.fetch is not None else args
                total_b, slice_b = bytes_of(src.sram_input_shape, src.sram_input_element_type)
                bcast = src.broadcast_kind
                direct = bcast in (VisaBroadcast.DIRECT, VisaBroadcast.DIRECT_CAST)
                extra = () if direct else (Switch(origin, total_b, 1, str(bcast)),)
                fill = Sram(origin, total_b, 8, False, slice_bytes=slice_b if direct else None)
                return (fill, *extra)
            case VisaOpKind.TU:
                unit = ComputeUnit.SUB if args.is_main_context is False else ComputeUnit.MAIN
                dpe = (
                    (
                        Dpe(
                            origin,
                            elems_of(
                                args.contraction_args.computation_shape
                                or args.contraction_args.input_shape
                            ),
                            parse_dtype(args.contraction_args.input_element_type),
                            unit,
                        ),
                    )
                    if args.contraction_args is not None
                    else ()
                )
                vrf_raw = op.inputs.get("vrf_inputs") if isinstance(op.inputs, dict) else None
                vrf_slots = len(vrf_raw) if isinstance(vrf_raw, tuple) else 0
                ve_shape = (
                    (args.ve_args.signature.input_shape if args.ve_args.signature else None)
                    or args.output_shape
                    if args.ve_args is not None
                    else None
                )
                ve = (Ve(origin, elems_of(ve_shape), vrf_slots, unit),) if args.ve_args else ()
                scalar = parse_dtype(args.output_element_type)
                te_shape = (
                    args.transpose_args.input_shape or args.output_shape
                    if args.transpose_args is not None
                    else None
                )
                te = (
                    (Te(origin, bytes_of(te_shape, scalar)[0], 1, scalar),)
                    if args.transpose_args
                    else ()
                )
                return (*dpe, *ve, *te)
            case VisaOpKind.PCIE_DMA | VisaOpKind.ALL_REDUCE | VisaOpKind.COLLECTIVE:
                total_b, _ = bytes_of(args.input_shape, args.input_element_type)
                return (Link(origin, total_b, chips, LinkKind.PCIE),)
            case _:
                return ()

    items = project_items()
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
        return LoweredOp(items, alloc, defined)
    return LoweredOp(items)


def sram_alloc(
    origin: str,
    shape: RawVisaShape | None,
    elem_type: str | None,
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
            active_slices = math.prod(
                m.active_size() for ax, m in shape.mappings.items() if ax in SLICE_AXES
            )
            axes = tuple(sorted({ax for m in shape.mappings.values() for ax in m.axes()}))
            in_slice_b = scalar.byte_size(in_slice)
            live_b = in_slice_b * active_slices
            aligned = ((in_slice_b + 255) // 256) * 256 if in_slice_b else 0
            alloc_b = max(live_b, aligned * active_slices)
            return Allocation(origin, MemorySpace.DM, alloc_b, live_b, axes)
        case _:
            return None
