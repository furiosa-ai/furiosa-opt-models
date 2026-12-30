"""Statement-level VISA JSON lowering onto `ir.work.Item` and `Allocation` records."""

from __future__ import annotations

import dataclasses as dc
import math

from ...result import Err, Ok, Result
from .. import work as wk
from ..mapping import Scalar
from .broadcast import Placement, parse_broadcast
from .dma import lower_dma, lower_redist, resolve_dma_engine, sram_alloc
from .schema import RawTensorOp, RawVisaShape, VisaAxisLevel, VisaBroadcast, VisaOpKind
from .tu import lower_tu, shape_axes

__all__ = [
    "DefinedAlloc",
    "LoweredOp",
    "lower_op",
    "lower_op_strict",
    "output_allocation",
    "resolve_dma_engine",
    "sram_alloc",
]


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


def lower_op_strict(
    tag: VisaOpKind | str, op: RawTensorOp, origin: str, chips: int
) -> Result[tuple[wk.Item, ...], str]:
    """Projects one VISA `TensorOp` onto `work.Item`s, failing closed on unknown op kinds."""
    args = op.args
    eng = op.dma_engine_type or args.dma_engine_type

    def bytes_of(shape: RawVisaShape | None, elem_type: Scalar | str | None) -> tuple[int, int]:
        return shape.byte_size(elem_type) if shape is not None else (0, 0)

    match tag:
        case VisaOpKind.DMA:
            return Ok(lower_dma(op, origin, chips))
        case VisaOpKind.DMA_GATHER:
            total_b, slice_b = bytes_of(args.values_shape, args.element_type)
            if args.values_shape is None or total_b <= 0:
                return Ok(())
            pl = Placement.of(args.values_shape)
            reqs = args.indices_shape.elements()[0] if args.indices_shape is not None else 0
            ls = op.prefix.lengths_shape if op.prefix is not None else None
            lists = (
                math.prod(
                    max(m.active_size(), 1)
                    for a, m in ls.mappings.items()
                    if a != VisaAxisLevel.CHIP
                )
                if ls is not None and ls.mappings
                else 0
            )
            ax = shape_axes(args.values_shape, args.indices_shape)
            ch = resolve_dma_engine(eng, wk.Engine.TDMA)
            return Ok((wk.Hbm(
                origin, total_b, max(slice_b, 1), wk.HbmDirection.GATHER, ch,
                pl.clusters, pl.pes, pl.slices, requests=reqs if reqs > 0 else None,
                lists=lists, axes=ax, pe_mask=pl.pe_mask,
            ),))  # fmt: skip
        case VisaOpKind.DMA_SCATTER:
            total_b, slice_b = bytes_of(args.updates_shape, args.element_type)
            if args.updates_shape is None or total_b <= 0:
                return Ok(())
            pl = Placement.of(args.updates_shape)
            reqs = args.indices_shape.elements()[0] if args.indices_shape is not None else 0
            ax = shape_axes(args.updates_shape, args.indices_shape)
            ch = resolve_dma_engine(eng, wk.Engine.TDMA)
            return Ok((wk.Hbm(
                origin, total_b, max(slice_b, 1), wk.HbmDirection.WRITE, ch,
                pl.clusters, pl.pes, pl.slices, requests=reqs or None, axes=ax,
                pe_mask=pl.pe_mask,
            ),))  # fmt: skip
        case VisaOpKind.STO_TRF | VisaOpKind.STO_VRF:
            src = args.fetch or args.fetch_args or args
            tot, sl = bytes_of(src.sram_input_shape, src.sram_input_element_type)
            ax = shape_axes(src.sram_input_shape)
            direct = src.broadcast_kind in (VisaBroadcast.DIRECT, VisaBroadcast.DIRECT_CAST)
            dst = wk.MemorySpace.VRF if tag is VisaOpKind.STO_VRF else wk.MemorySpace.TRF
            fu = (
                wk.ComputeUnit.SUB if src.is_main_context is False
                else wk.ComputeUnit.MAIN if src.is_main_context is True else None
            )  # fmt: skip
            if not direct:
                p = parse_broadcast(src.broadcast_kind)
                s_sh = src.sram_input_shape
                part = (
                    tuple(
                        m
                        for a, m in s_sh.mappings.items()
                        if a in (VisaAxisLevel.PARTITIONING, VisaAxisLevel.SLICE)
                    )
                    if s_sh is not None
                    else ()
                )
                src_sl = math.prod(m.active_size() for m in part) if part else (1 if s_sh else None)
                return Ok((wk.Switch(
                    origin, tot, p.ring_size, p.label, p.slice0, sl or None, fu,
                    axes=ax, slice1=p.slice1, target=dst, active_slices=src_sl,
                ),))  # fmt: skip
            return Ok(
                (
                    wk.Sram(
                        origin, tot, 8, False, slice_bytes=sl, unit=fu, axes=ax,
                        pe_mask=Placement.of(src.sram_input_shape).pe_mask, target=dst,
                    ),
                )
            )  # fmt: skip
        case VisaOpKind.TU:
            return Ok(lower_tu(op, origin))
        case VisaOpKind.PCIE_DMA | VisaOpKind.ALL_REDUCE | VisaOpKind.COLLECTIVE:
            total_b, _ = bytes_of(args.input_shape, args.input_element_type)
            o_et = args.output_element_type or args.input_element_type
            out_b, _ = bytes_of(args.output_shape, o_et)
            egress = out_b - total_b if chips > 1 and out_b > total_b else total_b
            ax = shape_axes(args.input_shape, args.output_shape)
            ch = resolve_dma_engine(eng, wk.Engine.PDMA)
            return Ok((wk.Link(origin, egress, chips, wk.LinkKind.PCIE, ch, ax),))
        case VisaOpKind.TENSOR_DMA_DRAM_CHIP_SHUFFLE:
            shape = args.output_shape or args.input_shape
            elem = args.output_element_type or args.input_element_type or args.element_type
            total_b, _ = bytes_of(shape, elem)
            ax = shape_axes(args.input_shape, args.output_shape)
            ch = resolve_dma_engine(eng, wk.Engine.TDMA)
            n_chips = max(chips, len(op.source_chips), 1)
            if total_b <= 0:
                return Err(f"chip shuffle at {origin} lacks a payload shape")
            swap = n_chips == 2 and op.source_chips == (1, 0)
            kind = wk.LinkKind.ALL_TO_ALL if swap else wk.LinkKind.PCIE
            return Ok((wk.Link(origin, total_b, n_chips, kind, ch, ax),))
        case VisaOpKind.TENSOR_DMA_SRAM_REDISTRIBUTE:
            return Ok(lower_redist(op, origin, chips))
        case VisaOpKind.MEMSET:
            shape = args.shape or args.output_shape
            elem = args.element_type or args.output_element_type
            total_b, slice_b = bytes_of(shape, elem)
            pl = Placement.of(shape)
            ax = shape_axes(shape)
            return Ok((wk.Sram(
                origin, total_b, pl.pes or 8, False,
                active_slices=pl.slices, slice_bytes=slice_b or None, axes=ax,
            ),))  # fmt: skip
        case (
            VisaOpKind.LOW_LEVEL_RESHAPE
            | VisaOpKind.LOW_LEVEL_SLICE
            | VisaOpKind.BUFFER_SELECT
            | VisaOpKind.BUFFER_WRITE
        ):
            return Ok(())
        case _:
            return Err(f"unknown VISA op kind: {tag!r}")


def lower_op(tag: VisaOpKind | str, op: RawTensorOp, origin: str, chips: int) -> LoweredOp:
    """Projects one VISA `TensorOp` onto `work.Item`s and an optional output `Allocation`."""
    args = op.args
    res = lower_op_strict(tag, op, origin, chips)
    items = res.value if isinstance(res, Ok) else ()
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
    for sh in (
        args.input_shape, args.output_shape, args.sram_input_shape, args.vrf_shape, args.shape
    ):  # fmt: skip
        if sh is not None:
            for m in sh.mappings.values():
                for sym, sz in m.axis_sizes().items():
                    ax_sizes[sym] = max(ax_sizes.get(sym, 0), sz)
    if (
        tag is not VisaOpKind.LOW_LEVEL_RESHAPE
        and op.write_view_target() is None
        and (alloc := output_allocation(op, origin)) is not None
    ):
        out_v = op.output_id()
        defined = DefinedAlloc(out_v, alloc) if out_v is not None else None
        return LoweredOp(items, alloc, defined, ax_sizes, scratch)
    return LoweredOp(items, axes=ax_sizes, scratch=scratch)


def output_allocation(op: RawTensorOp, origin: str) -> wk.Allocation | None:
    args = op.args
    out_shape = (
        args.output_shape or args.trf_shape or args.vrf_shape or args.values_shape or args.shape
    )
    out_dtype = (
        args.output_element_type
        or args.trf_element_type
        or args.vrf_element_type
        or args.element_type
    )
    return sram_alloc(origin, out_shape, out_dtype)
