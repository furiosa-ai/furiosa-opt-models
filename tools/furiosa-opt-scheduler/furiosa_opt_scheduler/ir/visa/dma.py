"""DMA, collective, redistribution, and SRAM allocation lowering for `--dump-visa` ops."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from ...result import Err, Ok, Result
from .. import work as wk
from ..mapping import Broadcast, Mapping, Pair, Resize, Scalar, Symbol
from . import schema as vs
from .arms import write_burst
from .broadcast import Placement, RemapLayout
from .schema import RawTensorOp, RawVisaShape, VisaRegion
from .tu import shape_axes
from .ve import crosses_chip, crosses_cluster

if TYPE_CHECKING:
    from .program import Parser, ProgCmd

__all__ = [
    "DmaChannel",
    "bind_gather",
    "live_gather",
    "lower_dma",
    "lower_redist",
    "resolve_dma_engine",
    "sram_alloc",
]

DmaChannel = Literal[wk.Engine.TDMA, wk.Engine.PDMA]


def bind_gather(parser: Parser, cmd: ProgCmd, op: RawTensorOp) -> Result[ProgCmd, str]:
    counts: set[int] = set()
    if op.valid_length is not None:
        parser.inputs.add(op.valid_length)
        if op.valid_length in parser.scalars:
            counts.add(parser.scalars[op.valid_length])
    if op.prefix is not None and (key := op.prefix.lengths) is not None:
        roots = parser.roots.get(key, (key,))
        keys = {key, *roots} if len(roots) == 1 else {key}
        parser.tensors.update(keys)
        counts.update(parser.params[k] for k in keys if k in parser.params)
    if len(counts) > 1:
        return Err(f"conflicting gather counts at statement {cmd.stmt_id}")
    if not counts:
        return Ok(cmd)
    return live_gather(cmd.items[0], counts.pop()).map(lambda item: replace(cmd, items=(item,)))


def live_gather(item: wk.Item, requests: int) -> Result[wk.Hbm, str]:
    if not isinstance(item, wk.Hbm) or not item.requests:
        return Err("gather binding requires a nonempty index shape")
    if not 0 <= requests <= item.requests:
        return Err(f"gather requests {requests} outside [0, {item.requests}]")
    size, remainder = divmod(item.bytes_count * requests, item.requests)
    if remainder:
        return Err("gather binding does not select whole bytes")
    lists = min(item.lists, requests) if item.lists > 0 else 0
    return Ok(replace(item, bytes_count=size, requests=requests, lists=lists))


def resolve_dma_engine(raw: str | None, default: DmaChannel = wk.Engine.TDMA) -> DmaChannel:
    """Maps VISA `dma_engine_type` wire values (`Pdma`/`Pcie`, `Tdma`/`Tensor`) to `Engine`."""
    if not raw:
        return default
    norm = raw.strip().lower()
    if norm in ("pdma", "pcie"):
        return wk.Engine.PDMA
    if norm in ("tdma", "tensor"):
        return wk.Engine.TDMA
    return default


def bytes_of(shape: RawVisaShape | None, elem_type: Scalar | str | None) -> tuple[int, int]:
    """Returns `(total_bytes, in_slice_bytes)` for `shape`, or `(0, 0)` when absent."""
    return shape.byte_size(elem_type) if shape is not None else (0, 0)


def chip_of(shape: RawVisaShape | None) -> Mapping | None:
    """Returns the `Chip`-level mapping of `shape`, if present."""
    return shape.mappings.get(vs.VisaAxisLevel.CHIP) if shape is not None else None


def lower_dma(op: RawTensorOp, origin: str, chips: int) -> tuple[wk.Item, ...]:
    """Lowers a `VisaOpKind.DMA` op honoring `dma_engine_type` (`Tdma`/`Pdma`)."""
    args = op.args
    eng = op.dma_engine_type or args.dma_engine_type
    total_b, slice_b = bytes_of(args.input_shape, args.input_element_type)
    ax = shape_axes(args.input_shape, args.output_shape)
    o_et = args.output_element_type or args.input_element_type
    out_b, out_sl = bytes_of(args.output_shape, o_et)
    hbm_ch = resolve_dma_engine(eng, wk.Engine.TDMA)
    ic, oc = chip_of(args.input_shape), chip_of(args.output_shape)
    gather = (
        chips > 1
        and ic is not None
        and bool(ic.axes())
        and isinstance(oc, Broadcast | Resize)
        and not oc.axes()
        and oc.active_size() > 1
        and out_b == total_b * oc.active_size()
    )
    match (args.input_buffer_type, args.output_buffer_type):
        case (VisaRegion.DRAM, VisaRegion.DRAM):
            if chips > 1 and ic is not None and oc is not None and ic != oc:
                link_ch = resolve_dma_engine(eng, wk.Engine.PDMA)
                if (
                    isinstance(ic, Symbol)
                    and isinstance(oc, Symbol)
                    and ic.symbol != oc.symbol
                    and ic.size == oc.size == chips
                    and total_b == out_b > 0
                    and total_b % chips == 0
                    and args.input_shape
                    and args.output_shape
                ):
                    src = args.input_shape.mappings.get(vs.VisaAxisLevel.IN_SLICE)
                    dst = args.output_shape.mappings.get(vs.VisaAxisLevel.IN_SLICE)
                    if (
                        isinstance(src, Pair)
                        and src.left == oc
                        and dst == Pair(left=ic, right=src.right)
                    ):
                        remote = total_b // chips * (chips - 1)
                        return (
                            wk.Link(origin, remote, chips, wk.LinkKind.ALL_TO_ALL, link_ch, ax),
                        )
                egress = out_b - total_b if out_b > total_b else total_b
                kind = (
                    wk.LinkKind.ALL_GATHER
                    if gather and link_ch is wk.Engine.PDMA
                    else wk.LinkKind.PCIE
                )
                return (wk.Link(origin, egress, chips, kind, link_ch, ax),)
            return (wk.Hbm(origin, total_b, max(slice_b, 1), wk.HbmDirection.RW, hbm_ch, axes=ax),)
        case (VisaRegion.DRAM, _):
            pl = Placement.of(args.output_shape)
            reps = max(1, out_b // total_b) if total_b > 0 and out_b > total_b else 1
            in_s, out_s = args.input_shape, args.output_shape
            in_m = in_s.mappings.get(vs.VisaAxisLevel.IN_SLICE) if in_s else None
            out_m = out_s.mappings.get(vs.VisaAxisLevel.IN_SLICE) if out_s else None
            burst = (
                write_burst(out_s, in_s, o_et, out_sl or slice_b)
                if (in_m and out_m and (in_m.axes() & out_m.axes()))
                else max(slice_b, 1)
            )
            return (wk.Hbm(
                origin, total_b, burst, wk.HbmDirection.READ, hbm_ch,
                pl.clusters, pl.pes, pl.slices, reps, axes=ax, pe_mask=pl.pe_mask,
            ),)  # fmt: skip
        case (_, VisaRegion.DRAM):
            pl = Placement.of(args.input_shape)
            stored = min(total_b, out_b) if out_b else total_b
            burst = write_burst(
                args.input_shape, args.output_shape, args.input_element_type, slice_b
            )
            local = wk.Hbm(
                origin, stored, min(burst, max(1, stored)), wk.HbmDirection.WRITE, hbm_ch,
                pl.clusters, pl.pes, pl.slices, axes=ax, pe_mask=pl.pe_mask,
            )  # fmt: skip
            if gather:
                return local, wk.Link(
                    origin, out_b - total_b, chips, wk.LinkKind.ALL_GATHER, hbm_ch, ax
                )
            return (local,)
        case _:
            rm = RemapLayout.between(args.input_shape, args.output_shape)
            src = Placement.of(args.input_shape).pe_mask
            dst = Placement.of(args.output_shape).pe_mask
            fanout = max(1, out_b // total_b) if total_b > 0 and out_b > total_b else 1
            return (wk.Sram(
                origin, max(total_b, out_b), rm.pes, rm.cross_cluster,
                active_slices=rm.slices, cross_pe=rm.cross_pe, fanout=fanout, axes=ax,
                pe_mask=src | dst if src and dst else 0,
            ),)  # fmt: skip


def lower_redist(op: RawTensorOp, origin: str, chips: int) -> tuple[wk.Item, ...]:
    """Lowers `TensorDmaSramRedistribute` to cross-chip `Link` or on-chip `Sram`."""
    args = op.args
    eng = op.dma_engine_type or args.dma_engine_type
    shape = args.output_shape or args.input_shape
    elem = args.output_element_type or args.input_element_type or args.element_type
    total_b, _ = bytes_of(shape, elem)
    ax = shape_axes(args.input_shape, args.output_shape)
    ic, oc = chip_of(args.input_shape), chip_of(args.output_shape)
    if crosses_chip(args.sources, chips) or (
        chips > 1 and ic is not None and oc is not None and ic != oc
    ):
        ch = resolve_dma_engine(eng, wk.Engine.PDMA)
        return (wk.Link(origin, total_b, chips, wk.LinkKind.CHIP_SYNC, ch, ax),)
    pl = Placement.of(shape)
    cross_cl = (
        crosses_cluster(args.sources, chips)
        if args.sources
        else RemapLayout.between(args.input_shape, args.output_shape).cross_cluster
        if (args.input_shape is not None and args.output_shape is not None)
        else bool(pl.clusters and pl.clusters > 1)
    )
    return (wk.Sram(origin, total_b, pl.pes or 8, cross_cl, active_slices=pl.slices, axes=ax),)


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
