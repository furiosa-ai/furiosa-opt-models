"""Structural silicon-only hazard checks over parsed VISA ops and layout mappings."""

from __future__ import annotations

import math
from collections.abc import Collection
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from typing import Literal, assert_never

from ..mapping import (
    At,
    Broadcast,
    Mapping,
    Modulo,
    Padding,
    Pair,
    Resize,
    Scalar,
    Shift,
    Stride,
    Symbol,
    to_factors,
)
from .broadcast import RawTableLookup
from .schema import RawTensorOp, RawVisaShape, VisaAxisLevel, VisaOpKind, VisaRegion

__all__ = [
    "OpCheck",
    "OpCheckKind",
    "bank_saturated",
    "has_padded_pair",
    "inspect_op",
    "mapping_leaves",
    "packet_crosses_axis",
]

OpCheckKind = Literal[
    "BROADCAST_RING",
    "INTRA_REDUCE_ACC",
    "LUT_TO_TRF",
    "HALF_PE_PACKET",
    "PADDED_SLICE_PAIR",
]
DM_REGIONS = frozenset({VisaRegion.SRAM, VisaRegion.DM})
SLICE_LEVELS = (VisaAxisLevel.PARTITIONING, VisaAxisLevel.SLICE)


@dataclass(frozen=True, slots=True)
class OpCheck:
    kind: OpCheckKind
    buffer: str
    detail: str


def bank_saturated(
    src: RawVisaShape | None,
    order: RawVisaShape | None,
    dtype: Scalar,
    bank_cycle: int = 128,
) -> bool:
    """Returns True iff innermost DM read order hits one SRAM bank >=16 consecutive times."""
    if src is None or order is None or src.region not in DM_REGIONS:
        return False
    sm = src.mappings.get(VisaAxisLevel.IN_SLICE)
    om = order.mappings.get(VisaAxisLevel.IN_SLICE)
    sf = to_factors(sm, sm.axis_sizes()) if sm else None
    of = to_factors(om, om.axis_sizes()) if om else None
    if not sf or not of or of[-1].extent < 16:
        return False
    inner = of[-1]
    for exact in (True, False):
        stride_el = 1
        for f in reversed(sf):
            if f.axis == inner.axis and (not exact or f.stride == inner.stride):
                stride_b = dtype.byte_size(stride_el)
                return stride_b > 0 and stride_b % bank_cycle == 0
            stride_el *= f.extent
    return False


def has_padded_pair(node: Mapping) -> bool:
    """Returns True iff `node` wraps a compound `Pair` directly inside `Padding`."""
    match node:
        case Padding(inner=Pair()):
            return True
        case Padding(inner=inner) | Stride(inner=inner) | Modulo(inner=inner) | Resize(inner=inner):
            return has_padded_pair(inner)
        case Pair(left=left, right=right):
            return has_padded_pair(left) or has_padded_pair(right)
        case Shift(axis=axis):
            return has_padded_pair(axis)
        case Symbol() | Broadcast() | At():
            return False
    assert_never(node)


def mapping_leaves(node: Mapping) -> tuple[Mapping, ...]:
    """Flattens a `Pair` tree left-to-right into its component mapping leaves."""
    if isinstance(node, Pair):
        return (*mapping_leaves(node.left), *mapping_leaves(node.right))
    return (node,)


def packet_crosses_axis(
    node: Mapping,
    packet_cols: int,
    sizes: PyMapping[str, int] | None = None,
    only_axes: Collection[str] | None = None,
) -> int | None:
    """Returns the unaligned inner extent when a `packet_cols` packet crosses an axis boundary."""
    if packet_cols <= 1:
        return None
    allowed = frozenset(only_axes) if only_axes is not None else None
    terms = [
        (leaf.axes(), sz)
        for leaf in mapping_leaves(node)
        if (allowed is None or bool(leaf.axes() & allowed))
        and (sz := leaf.allocated(sizes) if sizes is not None else leaf.active_size()) > 1
    ]
    acc, inner_ax = 1, set[str]()
    for idx in range(len(terms) - 1, 0, -1):
        ax, sz = terms[idx]
        acc *= sz
        inner_ax.update(ax)
        outer_ax = terms[idx - 1][0]
        if outer_ax and not (outer_ax <= inner_ax) and acc % packet_cols and packet_cols % acc:
            return acc
    return None


def inspect_op(tag: VisaOpKind | str, op: RawTensorOp, origin: str) -> tuple[OpCheck, ...]:
    """Extracts structural silicon-only hazards from one lowered VISA `TensorOp`."""
    args = op.args
    out: list[OpCheck] = []
    fsrc = args.fetch or args.fetch_args
    if (
        fsrc is not None
        and fsrc.special_fetch_option is not None
        and (lut := fsrc.special_fetch_option.table_lookup) is not None
    ):
        to_trf = tag is VisaOpKind.STO_TRF or (
            args.output_shape is not None and args.output_shape.region == VisaRegion.TRF
        )
        lut_dt = lut.output_dtype() if isinstance(lut, RawTableLookup) else ""
        out_dt = (
            args.trf_element_type or args.output_element_type or fsrc.output_element_type or lut_dt
        )
        if to_trf and Scalar.parse_or(out_dt, Scalar.I8) is Scalar.BF16:
            out.append(
                OpCheck(
                    "LUT_TO_TRF",
                    origin,
                    "bf16 fetch table lookup writes directly to TRF without DM commit",
                )
            )
    if (
        tag is VisaOpKind.TU
        and (va := args.ve_args) is not None
        and (vau := va.vau) is not None
        and (lr := vau.local_reduce) is not None
        and vau.input_shape is not None
    ):
        red = lr.reduce_labels()
        in_sl = vau.input_shape.in_slice_axes()
        first = next((i for i, (lbl, _) in enumerate(in_sl) if lbl in red), None)
        red_sz = math.prod(sz for lbl, sz in in_sl if lbl in red) if first is not None else 0
        if first is not None and red_sz > 1:
            inner = math.prod(sz for lbl, sz in in_sl[first + 1 :] if lbl not in red)
            dt = Scalar.parse_or(vau.input_element_type or args.output_element_type, Scalar.BF16)
            ways = 4 if dt.bits >= 32 else 8
            accs = max(1, (inner + ways - 1) // ways)
            if accs >= 4:
                detail = f"intra-slice reduce uses {accs} live accumulators across {sorted(red)}"
                out.append(OpCheck("INTRA_REDUCE_ACC", origin, detail))
    if (
        tag is VisaOpKind.TU
        and (ca := args.contraction_args) is not None
        and ca.trf_shape is not None
        and (t_in := ca.trf_shape.mappings.get(VisaAxisLevel.IN_SLICE)) is not None
    ):
        dt = Scalar.parse_or(ca.trf_element_type or ca.input_element_type, Scalar.BF16)
        c_sh = ca.computation_shape
        c_acc = c_sh.mappings.get(VisaAxisLevel.ACCESS) if c_sh else None
        pkt = 64 if dt.bits <= 8 else 32
        if c_acc is not None:
            trf_ax = t_in.axes()
            acc_l = [lf for lf in mapping_leaves(c_acc) if lf.axes() & trf_ax]
            if acc_l:
                pkt = math.prod(lf.active_size() for lf in acc_l)
        if (bad := packet_crosses_axis(t_in, pkt)) is not None:
            out.append(
                OpCheck(
                    "HALF_PE_PACKET",
                    origin,
                    f"contraction TRF inner extent {bad} crosses {pkt}-element packet boundary",
                )
            )
    if (
        tag is VisaOpKind.DMA
        and args.input_buffer_type in DM_REGIONS
        and args.output_buffer_type in DM_REGIONS
    ) or tag is VisaOpKind.TENSOR_DMA_SRAM_REDISTRIBUTE:
        for side, shape in (("input", args.input_shape), ("output", args.output_shape)):
            if shape is None:
                continue
            if any(
                has_padded_pair(m)
                for lvl in SLICE_LEVELS
                if (m := shape.mappings.get(lvl)) is not None
            ):
                out.append(
                    OpCheck(
                        "PADDED_SLICE_PAIR",
                        origin,
                        f"DM-to-DM {side} slice mapping pads a compound pair of axes",
                    )
                )
                break
    return tuple(out)
