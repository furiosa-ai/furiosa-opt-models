"""Statement-level VISA JSON lowering onto `ir.work.Item` and `Allocation` records."""

from __future__ import annotations

import dataclasses as dc

from .. import work as wk
from ..mapping import Mapping, Scalar
from . import schema as vs
from .arms import write_burst
from .broadcast import Placement, RemapLayout, parse_broadcast
from .schema import RawTensorOp, RawVisaShape, VisaBroadcast, VisaOpKind, VisaRegion
from .tu import lower_tu, shape_axes
from .ve import is_cross_chip_redist, is_cross_cluster_redist

__all__ = ["DefinedAlloc", "LoweredOp", "lower_op", "sram_alloc"]


@dc.dataclass(frozen=True, slots=True)
class DefinedAlloc:
    """Pairs an SSA variable id with its newly allocated on-chip buffer."""

    var: int
    alloc: wk.Allocation


@dc.dataclass(frozen=True, slots=True)
class LoweredOp:
    """Pure projection of one VISA `TensorOp` into work items and an optional allocation."""

    items: tuple[wk.Item, ...]
    alloc: wk.Allocation | None = None
    defined: DefinedAlloc | None = None
    axes: dict[str, int] = dc.field(default_factory=dict)
    scratch: wk.Allocation | None = None


def lower_op(tag: VisaOpKind | str, op: RawTensorOp, origin: str, chips: int) -> LoweredOp:
    """Projects one VISA `TensorOp` onto `work.Item`s and an optional output `Allocation`."""
    args = op.args

    def bytes_of(shape: RawVisaShape | None, elem_type: Scalar | str | None) -> tuple[int, int]:
        return shape.byte_size(elem_type) if shape is not None else (0, 0)

    def elems_of(shape: RawVisaShape | None) -> int:
        return shape.elements()[0] if shape is not None else 0

    def chip_of(shape: RawVisaShape | None) -> Mapping | None:
        return shape.mappings.get(vs.VisaAxisLevel.CHIP) if shape is not None else None

    def project_items() -> tuple[wk.Item, ...]:
        match tag:
            case VisaOpKind.DMA:
                total_b, slice_b = bytes_of(args.input_shape, args.input_element_type)
                ax = shape_axes(args.input_shape, args.output_shape)
                match (args.input_buffer_type, args.output_buffer_type):
                    case (VisaRegion.DRAM, VisaRegion.DRAM):
                        ic, oc = chip_of(args.input_shape), chip_of(args.output_shape)
                        if chips > 1 and ic is not None and oc is not None and ic != oc:
                            o_et = args.output_element_type or args.input_element_type
                            out_b, _ = bytes_of(args.output_shape, o_et)
                            egress = out_b - total_b if out_b > total_b else total_b
                            return (wk.Link(origin, egress, chips, wk.LinkKind.PCIE, axes=ax),)
                        rw = wk.Hbm(
                            origin, total_b, max(slice_b, 1), wk.HbmDirection.RW,
                            wk.Engine.TDMA, axes=ax,
                        )  # fmt: skip
                        return (rw,)
                    case (VisaRegion.DRAM, _):
                        pl = Placement.of(args.output_shape)
                        out_b, _ = bytes_of(
                            args.output_shape, args.output_element_type or args.input_element_type
                        )
                        reps = max(1, out_b // total_b) if total_b > 0 and out_b > total_b else 1
                        return (
                            wk.Hbm(
                                origin, total_b, max(slice_b, 1), wk.HbmDirection.READ,
                                wk.Engine.TDMA, pl.clusters, pl.pes, pl.slices, reps, axes=ax,
                            ),
                        )  # fmt: skip
                    case (_, VisaRegion.DRAM):
                        pl = Placement.of(args.input_shape)
                        out_b, _ = bytes_of(
                            args.output_shape, args.output_element_type or args.input_element_type
                        )
                        reps = max(1, total_b // out_b) if out_b > 0 and total_b > out_b else 1
                        burst = write_burst(
                            args.input_shape, args.output_shape, args.input_element_type, slice_b
                        )
                        return (wk.Hbm(
                            origin, total_b, burst, wk.HbmDirection.WRITE, wk.Engine.TDMA,
                            pl.clusters, pl.pes, pl.slices, reps, axes=ax,
                        ),)  # fmt: skip
                    case _:
                        out_b, _ = bytes_of(
                            args.output_shape, args.output_element_type or args.input_element_type
                        )
                        rm = RemapLayout.between(args.input_shape, args.output_shape)
                        return (
                            wk.Sram(
                                origin, max(total_b, out_b), rm.pes, rm.cross_cluster,
                                active_slices=rm.slices, cross_pe=rm.cross_pe, axes=ax,
                            ),
                        )  # fmt: skip
            case VisaOpKind.DMA_GATHER:
                total_b, slice_b = bytes_of(args.values_shape, args.element_type)
                if args.values_shape is None or total_b <= 0:
                    return ()
                pl = Placement.of(args.values_shape)
                reqs = elems_of(args.indices_shape) if args.indices_shape is not None else 0
                ax = shape_axes(args.values_shape, args.indices_shape)
                return (
                    wk.Hbm(
                        origin, total_b, max(slice_b, 1), wk.HbmDirection.GATHER, wk.Engine.TDMA,
                        pl.clusters, pl.pes, pl.slices, requests=reqs if reqs > 0 else None,
                        axes=ax,
                    ),
                )  # fmt: skip
            case VisaOpKind.DMA_SCATTER:
                total_b, slice_b = bytes_of(args.updates_shape, args.element_type)
                if args.updates_shape is None or total_b <= 0:
                    return ()
                pl = Placement.of(args.updates_shape)
                ax = shape_axes(args.updates_shape, args.indices_shape)
                return (
                    wk.Hbm(
                        origin, total_b, max(slice_b, 1), wk.HbmDirection.WRITE, wk.Engine.TDMA,
                        pl.clusters, pl.pes, pl.slices, axes=ax,
                    ),
                )  # fmt: skip
            case VisaOpKind.STO_TRF | VisaOpKind.STO_VRF:
                src = args.fetch or args.fetch_args or args
                tot, sl = bytes_of(src.sram_input_shape, src.sram_input_element_type)
                ax = shape_axes(src.sram_input_shape)
                direct = src.broadcast_kind in (VisaBroadcast.DIRECT, VisaBroadcast.DIRECT_CAST)
                fu = (
                    wk.ComputeUnit.SUB if src.is_main_context is False
                    else wk.ComputeUnit.MAIN if src.is_main_context is True else None
                )  # fmt: skip
                p = None if direct else parse_broadcast(src.broadcast_kind)
                extra: tuple[wk.Item, ...] = (
                    (
                        wk.Switch(
                            origin, tot, p.ring_size, p.label, p.slice0, sl or None, fu, axes=ax
                        ),
                    )
                    if p is not None else ()
                )  # fmt: skip
                return (
                    wk.Sram(
                        origin, tot, 8, False, slice_bytes=sl if direct else None, unit=fu, axes=ax
                    ),
                    *extra,
                )
            case VisaOpKind.TU:
                return lower_tu(op, origin)
            case VisaOpKind.PCIE_DMA | VisaOpKind.ALL_REDUCE | VisaOpKind.COLLECTIVE:
                total_b, _ = bytes_of(args.input_shape, args.input_element_type)
                out_b, _ = bytes_of(
                    args.output_shape, args.output_element_type or args.input_element_type
                )
                egress = out_b - total_b if chips > 1 and out_b > total_b else total_b
                ax = shape_axes(args.input_shape, args.output_shape)
                return (wk.Link(origin, egress, chips, wk.LinkKind.PCIE, axes=ax),)
            case VisaOpKind.TENSOR_DMA_SRAM_REDISTRIBUTE:
                shape = args.output_shape or args.input_shape
                elem = args.output_element_type or args.input_element_type or args.element_type
                total_b, _ = bytes_of(shape, elem)
                ax = shape_axes(args.input_shape, args.output_shape)
                ic, oc = chip_of(args.input_shape), chip_of(args.output_shape)
                if is_cross_chip_redist(args.sources, chips) or (
                    chips > 1 and ic is not None and oc is not None and ic != oc
                ):
                    return (wk.Link(origin, total_b, chips, wk.LinkKind.CHIP_SYNC, axes=ax),)
                pl = Placement.of(shape)
                cross_cl = (
                    is_cross_cluster_redist(args.sources, chips)
                    if args.sources
                    else RemapLayout.between(args.input_shape, args.output_shape).cross_cluster
                    if (args.input_shape is not None and args.output_shape is not None)
                    else bool(pl.clusters and pl.clusters > 1)
                )
                return (
                    wk.Sram(
                        origin, total_b, pl.pes or 8, cross_cl, active_slices=pl.slices, axes=ax
                    ),
                )
            case _:
                return ()

    items = project_items()
    scratch: wk.Allocation | None = None
    if (
        tag is VisaOpKind.TU
        and (ca := args.contraction_args) is not None
        and ca.output_shape is not None
        and args.output_shape is not None
        and (ca_sl := ca.output_shape.slice_counts())[0] > args.output_shape.slice_counts()[0]
    ):
        scratch = sram_alloc(origin, args.output_shape, "Float32", allocated_slices=ca_sl[1])
    ax_sizes: dict[str, int] = {}
    for sh in (args.input_shape, args.output_shape, args.sram_input_shape, args.vrf_shape):
        if sh is not None:
            for m in sh.mappings.values():
                for sym, sz in m.axis_sizes().items():
                    ax_sizes[sym] = max(ax_sizes.get(sym, 0), sz)
    writes_existing = op.write_view_target() is not None
    out_shape = args.output_shape or args.trf_shape or args.vrf_shape or args.values_shape
    out_dtype = (
        args.output_element_type
        or args.trf_element_type
        or args.vrf_element_type
        or args.element_type
    )
    if (
        tag is not VisaOpKind.LOW_LEVEL_RESHAPE
        and not writes_existing
        and (alloc := sram_alloc(origin, out_shape, out_dtype)) is not None
    ):
        out_v = op.output_var()
        defined = DefinedAlloc(out_v, alloc) if out_v is not None else None
        return LoweredOp(items, alloc, defined, ax_sizes, scratch)
    return LoweredOp(items, axes=ax_sizes, scratch=scratch)


def sram_alloc(
    origin: str, shape: RawVisaShape | None, elem_type: str | None, *, allocated_slices: int = 0
) -> wk.Allocation | None:
    """Projects one on-chip VISA shape onto a 256-byte-aligned per-active-slice `Allocation`."""
    if shape is None:
        return None
    match shape.region:
        case VisaRegion.TRF | VisaRegion.VRF:
            _, slice_b = shape.padded_byte_size(elem_type)
            axes = tuple(sorted({ax for m in shape.mappings.values() for ax in m.axes()}))
            mem = wk.MemorySpace.TRF if shape.region is VisaRegion.TRF else wk.MemorySpace.VRF
            return wk.Allocation(origin, mem, slice_b, slice_b, axes, slice_b)
        case VisaRegion.SRAM | VisaRegion.DM:
            if not shape.mappings:
                return None
            _, in_slice_b = shape.padded_byte_size(elem_type)
            slices = allocated_slices or shape.slice_counts()[0]
            axes = tuple(sorted({ax for m in shape.mappings.values() for ax in m.axes()}))
            live_b = in_slice_b * slices
            aligned = ((in_slice_b + 255) // 256) * 256 if in_slice_b else 0
            return wk.Allocation(
                origin, wk.MemorySpace.DM, max(live_b, aligned * slices), live_b, axes, aligned,
            )  # fmt: skip
        case _:
            return None
