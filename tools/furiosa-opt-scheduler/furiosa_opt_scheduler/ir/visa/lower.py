"""Statement-level VISA JSON lowering onto `ir.work.Item` and `Allocation` records."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .. import work
from ..mapping import Scalar
from ..work import Allocation, Engine, HbmDirection, Item, LinkKind, MemorySpace
from .broadcast import Placement, RemapLayout, parse_broadcast
from .schema import IN_SLICE_AXES, RawTensorOp, RawVisaShape, VisaBroadcast, VisaOpKind, VisaRegion
from .ve import is_cross_chip_redist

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
                        in_ch = args.input_shape.mappings.get("Chip") if args.input_shape else None
                        out_ch = (
                            args.output_shape.mappings.get("Chip") if args.output_shape else None
                        )
                        cross = (
                            chips > 1
                            and in_ch is not None
                            and out_ch is not None
                            and in_ch != out_ch
                        )
                        if cross:
                            return (work.Link(origin, total_b, chips, LinkKind.PCIE),)
                        return (
                            work.Hbm(
                                origin, 2 * total_b, max(slice_b, 1), HbmDirection.RW, Engine.TDMA
                            ),
                        )
                    case (VisaRegion.DRAM, _):
                        pl = Placement.of(args.output_shape)
                        out_b, _ = bytes_of(
                            args.output_shape, args.output_element_type or args.input_element_type
                        )
                        reps = max(1, out_b // total_b) if total_b > 0 and out_b > total_b else 1
                        return (
                            work.Hbm(
                                origin, total_b, max(slice_b, 1), HbmDirection.READ, Engine.TDMA,
                                pl.clusters, pl.pes, pl.slices, reps,
                            ),
                        )  # fmt: skip
                    case (_, VisaRegion.DRAM):
                        pl = Placement.of(args.input_shape)
                        return (
                            work.Hbm(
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
                            work.Sram(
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
                    work.Hbm(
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
                    work.Hbm(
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
                        work.Switch(
                            origin, total_b, p.ring_size, p.label, p.slice0,
                            slice_b if slice_b > 0 else None,
                        ),
                    )  # fmt: skip
                fill = work.Sram(origin, total_b, 8, False, slice_bytes=slice_b if direct else None)
                return (fill, *extra)
            case VisaOpKind.TU:
                unit = (
                    work.ComputeUnit.SUB if args.is_main_context is False else work.ComputeUnit.MAIN
                )
                items_tu: list[Item] = []
                if (ca := args.contraction_args) is not None:
                    ca_sh = ca.computation_shape or ca.input_shape
                    has_p = bool(
                        ca_sh and ("Partitioning" in ca_sh.mappings or "Slice" in ca_sh.mappings)
                    )
                    act_sl = ca_sh.slice_counts()[0] if has_p and ca_sh is not None else 0
                    trf_r = ca.trf_shape.mappings.get("TrfMacRows") if ca.trf_shape else None
                    items_tu.append(
                        work.Dpe(
                            origin, elems_of(ca_sh), parse_dtype(ca.input_element_type), unit,
                            rows=trf_r.active_size() if trf_r is not None else None,
                            active_slices=act_sl if 0 < act_sl < 512 else None,
                        )
                    )  # fmt: skip
                vrf_raw = op.inputs.get("vrf_inputs") if isinstance(op.inputs, dict) else None
                vrf_slots = len(vrf_raw) if isinstance(vrf_raw, tuple) else 0
                if (va := args.ve_args) is not None:
                    sig_sh = va.signature.input_shape if va.signature else None
                    fb_ops = elems_of(sig_sh or args.output_shape)
                    v_tot, v_sl, sfu_n, red_n, lin_n = (
                        va.vau.profile() if va.vau is not None else (0, 0, 0, 0, 1)
                    )
                    items_tu.append(
                        work.Ve(
                            origin, v_tot or fb_ops, vrf_slots, unit, va.is_inter_slice(),
                            slice_ops=v_sl if v_sl > 0 else None,
                            sfu_ops=sfu_n, reduce_stages=red_n, linear_stages=lin_n,
                        )
                    )  # fmt: skip
                if (ta := args.transpose_args) is not None:
                    scalar = parse_dtype(ta.element_type or args.output_element_type)
                    te_sh = ta.te_input_shape or ta.input_shape or args.output_shape
                    te_tot, te_sl = bytes_of(te_sh, scalar)
                    sl_b = te_sl if ta.te_input_shape is not None and te_sl > 0 else None
                    items_tu.append(work.Te(origin, te_tot, 1, scalar, slice_bytes=sl_b))
                return tuple(items_tu)
            case VisaOpKind.PCIE_DMA | VisaOpKind.ALL_REDUCE | VisaOpKind.COLLECTIVE:
                total_b, _ = bytes_of(args.input_shape, args.input_element_type)
                return (work.Link(origin, total_b, chips, LinkKind.PCIE),)
            case VisaOpKind.TENSOR_DMA_SRAM_REDISTRIBUTE:
                shape = args.output_shape or args.input_shape
                elem = args.output_element_type or args.input_element_type or args.element_type
                total_b, _ = bytes_of(shape, elem)
                if is_cross_chip_redist(args.sources, chips):
                    return (work.Link(origin, total_b, chips, LinkKind.CHIP_SYNC),)
                pl = Placement.of(shape)
                return (work.Sram(origin, total_b, pl.pes or 8, True, active_slices=pl.slices),)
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
