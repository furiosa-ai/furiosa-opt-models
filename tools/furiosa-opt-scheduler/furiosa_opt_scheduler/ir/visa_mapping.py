"""Lossless parser and algebra for vISA Mapping, MappingShape, ElementType, and Tile."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

from . import program as pr
from .visa_scalar import (
    eval_scalar_expr as eval_scalar_expr,
    require_int,
    require_list,
    require_mapping,
    single_variant,
)

VALID_PADDING_KINDS = frozenset(("Bottom", "Zero", "Top"))
AX_NAMES = "Chip Cluster Split Partitioning Pe TrfMacRows InSlice Access"
VALID_AXIS_CLASSES = frozenset(AX_NAMES.split())
SPATIAL_AXIS_CLASSES = frozenset(("Chip", "Cluster", "Split", "Partitioning", "Pe"))
RP = "Unknown=UNKNOWN Host=HBM Dram=HBM Spm=DM Sram=DM Trf=TRF Vrf=VRF Acc=TRF VAcc=VRF"
REGION_TO_SPACE = {k: pr.Space[v] for k, v in (s.split("=") for s in RP.split())}
EP = (
    "Float32=fp32 Bfloat16=bf16 Float16=fp16 Float8e4m3=e4m3 Float8e5m2=e5m2 Float4e2m1=fp4 "
    "Float4e2m1Decoded=fp4 Float64=fp64 Bool=bool Index=index Int4=int4 Int5=int4 Int4Decoded=int4 "
    "Int8=int8 Int9=int8 Uint8=u8 Int16=i16 Int32=int32 Uint32=u32 Int64=i64 Uint64=u64"
)
ELEMENT_TYPE_MAP: dict[str, str] = {k: v for k, v in (s.split("=") for s in EP.split())}


class SymbolMapping(NamedTuple):
    symbol: str
    size: int


class StrideMapping(NamedTuple):
    inner: VisaMapping
    stride: int


class ModuloMapping(NamedTuple):
    inner: VisaMapping
    modulo: int


class ResizeMapping(NamedTuple):
    inner: VisaMapping
    resize: int


class PaddingMapping(NamedTuple):
    inner: VisaMapping
    padding: int
    kind: str


class PairMapping(NamedTuple):
    left: VisaMapping
    right: VisaMapping


class BroadcastMapping(NamedTuple):
    size: int


UnaryMap = StrideMapping | ModuloMapping | ResizeMapping | PaddingMapping
VisaMapping = SymbolMapping | PairMapping | BroadcastMapping | UnaryMap


class ParsedMappingShape(NamedTuple):
    region: str
    space: pr.Space
    mappings: pr.FrozenMapping[str, VisaMapping]
    axes: pr.FrozenMapping[str, int]
    class_sizes: pr.FrozenMapping[str, int]
    chip_count: int
    sharded: bool


UNARY_MAPS: dict[str, Any] = {
    "Stride": (StrideMapping, "stride", 1),
    "Modulo": (ModuloMapping, "modulo", 1),
    "Resize": (ResizeMapping, "resize", 0),
}


def parse_mapping(raw: Any) -> VisaMapping:
    tag, payload = single_variant(raw, "Mapping")
    g, ri, pm = require_mapping(payload, f"Mapping::{tag}").get, require_int, parse_mapping
    if (u := UNARY_MAPS.get(tag)) is not None:
        return u[0](pm(g("inner")), ri(g(u[1]), u[1], min_val=u[2]))
    if tag == "Symbol":
        if not isinstance(sym := g("symbol"), str) or not sym:
            raise pr.SsaError(f"invalid Symbol name: {sym!r}")
        return SymbolMapping(sym, ri(g("size"), "Symbol.size", min_val=1))
    if tag == "Padding":
        if not isinstance(kind := g("kind"), str) or kind not in VALID_PADDING_KINDS:
            raise pr.SsaError(f"unknown PaddingKind: {kind!r}")
        return PaddingMapping(pm(g("inner")), ri(g("padding"), "padding"), kind)
    if tag == "Pair":
        return PairMapping(pm(g("left")), pm(g("right")))
    if tag == "Broadcast":
        return BroadcastMapping(ri(g("size"), "Broadcast.size", min_val=1))
    raise pr.SsaError(f"unknown Mapping variant: {tag!r}")


def mapping_size(node: VisaMapping) -> int:
    if isinstance(node, (SymbolMapping, BroadcastMapping)):
        return node.size
    if isinstance(node, StrideMapping):
        return mapping_size(node.inner) // node.stride
    if isinstance(node, PairMapping):
        return mapping_size(node.left) * mapping_size(node.right)
    return int(getattr(node, "modulo", getattr(node, "resize", getattr(node, "padding", 0))))


def collect_raw_limits(node: VisaMapping, raw: dict[str, int]) -> None:
    if isinstance(node, SymbolMapping):
        if raw.setdefault(node.symbol, node.size) != node.size:
            raise pr.SsaError(f"inconsistent symbol size for {node.symbol!r}")
    elif isinstance(node, StrideMapping):
        if mapping_size(node) > 1:
            collect_raw_limits(node.inner, raw)
    elif isinstance(node, PairMapping):
        collect_raw_limits(node.left, raw)
        collect_raw_limits(node.right, raw)
    elif not isinstance(node, BroadcastMapping):
        collect_raw_limits(node.inner, raw)


def apply_resize_clamps(node: VisaMapping, clamped: dict[str, int], *, clamp_stride: bool) -> None:
    if isinstance(node, ResizeMapping):
        inn = node.inner
        if isinstance(inn, SymbolMapping):
            if inn.symbol in clamped:
                clamped[inn.symbol] = min(clamped[inn.symbol], node.resize)
            return
        if clamp_stride and isinstance(inn, (StrideMapping, ModuloMapping)):
            if isinstance(sym := inn.inner, SymbolMapping):
                lim = node.resize * inn.stride if isinstance(inn, StrideMapping) else node.resize
                if sym.symbol in clamped:
                    clamped[sym.symbol] = min(clamped[sym.symbol], lim)
                return
        apply_resize_clamps(inn, clamped, clamp_stride=clamp_stride)
    elif isinstance(node, PairMapping):
        apply_resize_clamps(node.left, clamped, clamp_stride=clamp_stride)
        apply_resize_clamps(node.right, clamped, clamp_stride=clamp_stride)
    elif not isinstance(node, (SymbolMapping, BroadcastMapping)):
        apply_resize_clamps(node.inner, clamped, clamp_stride=clamp_stride)


def abstract_limits(
    node: VisaMapping, out: dict[str, int] | None = None, *, clamp_stride: bool = False
) -> dict[str, int]:
    raw: dict[str, int] = {}
    collect_raw_limits(node, raw)
    clamped = dict(raw)
    apply_resize_clamps(node, clamped, clamp_stride=clamp_stride)
    if out is None:
        return clamped
    for k, v in clamped.items():
        out[k] = min(out[k], v) if k in out else v
    return out


def effective_sym_extents(node: VisaMapping) -> dict[str, int]:
    if isinstance(node, SymbolMapping):
        return {node.symbol: node.size} if node.size > 1 else {}
    if isinstance(node, BroadcastMapping):
        return {}
    if isinstance(node, PairMapping):
        out = effective_sym_extents(node.left)
        for k, v in effective_sym_extents(node.right).items():
            out[k] = out.get(k, 1) * v
        return out
    inner = effective_sym_extents(node.inner)
    if isinstance(node, StrideMapping):
        if mapping_size(node) <= 1:
            return {}
        return {k: q for k, v in inner.items() if (q := v // node.stride) > 1}
    cap = int(getattr(node, "modulo", getattr(node, "padding", getattr(node, "resize", 0))))
    return {k: q for k, v in inner.items() if (q := min(v, cap)) > 1} if cap > 1 else {}


def mapped_sym_extents(
    mappings: Mapping[str, VisaMapping], *, exclude_chip: bool = False
) -> dict[str, int]:
    raw: dict[str, int] = {}
    for m in mappings.values():
        collect_raw_limits(m, raw)
    c_ext = effective_sym_extents(cm) if exclude_chip and (cm := mappings.get("Chip")) else {}
    out: dict[str, int] = {}
    for cls, m in mappings.items():
        if exclude_chip and cls == "Chip":
            continue
        for sym, ext in effective_sym_extents(m).items():
            cap = max(1, raw[sym] // c_ext.get(sym, 1)) if sym in raw else ext
            out[sym] = min(cap, out.get(sym, 1) * ext)
    return out


def non_chip_axes(sh: ParsedMappingShape) -> dict[str, int]:
    return mapped_sym_extents(sh.mappings, exclude_chip=True)


def in_slice_axes(sh: ParsedMappingShape) -> dict[str, int]:
    return mapped_sym_extents(
        {c: m for c, m in sh.mappings.items() if c not in SPATIAL_AXIS_CLASSES}
    )


def parse_element_type(raw: Any) -> str:
    key = raw[3:] if isinstance(raw, str) and raw.startswith(("RawInt", "RawUint")) else raw
    if not isinstance(key, str) or key not in ELEMENT_TYPE_MAP:
        raise pr.SsaError(f"unknown vISA ElementType: {raw!r}")
    return ELEMENT_TYPE_MAP[key]


def build_mapping_shape(region: str, mappings: Mapping[str, VisaMapping]) -> ParsedMappingShape:
    if region not in REGION_TO_SPACE:
        raise pr.SsaError(f"unknown MappingShape region: {region!r}")
    raw, sizes = {}, {}
    for cls, m in mappings.items():
        if cls not in VALID_AXIS_CLASSES:
            raise pr.SsaError(f"unknown AxisClass: {cls!r}")
        collect_raw_limits(m, raw)
        sizes[cls] = mapping_size(m)
    eff = mapped_sym_extents(mappings)
    axes = {k: eff.get(k, 1) for k in raw}
    cm = mappings.get("Chip")
    ch, sh = (mapping_size(cm), bool(abstract_limits(cm))) if cm is not None else (1, False)
    fm, sp = pr.FrozenMapping, REGION_TO_SPACE[region]
    return ParsedMappingShape(region, sp, fm(mappings), fm(axes), fm(sizes), ch, sh)


def parse_mapping_shape(raw: Any) -> ParsedMappingShape:
    obj = require_mapping(raw, "MappingShape")
    if not isinstance(reg := obj.get("region"), str):
        raise pr.SsaError(f"missing or invalid MappingShape.region: {reg!r}")
    rm = require_mapping(obj.get("mappings"), "MappingShape.mappings")
    return build_mapping_shape(reg, {str(c): parse_mapping(mv) for c, mv in rm.items()})


def apply_tiles(
    base: ParsedMappingShape, raw_tiles: Any, consts: Mapping[int, Any] | None = None
) -> ParsedMappingShape:
    tiles, upd = require_list(raw_tiles, "Alias.tiles"), base.mappings.to_dict()
    for rt in tiles:
        t = require_mapping(rt, "Tile")
        _ = (parse_mapping(t.get("index")), eval_scalar_expr(t.get("start"), consts))
        require_int(t.get("len"), "l", min_val=1)
        tgt = require_mapping(t.get("target"), "Tile.target")
        if not isinstance(cls := tgt.get("class"), str) or cls not in VALID_AXIS_CLASSES:
            raise pr.SsaError(f"invalid TileTarget.class: {cls!r}")
        upd[cls] = parse_mapping(tgt.get("mapping"))
    return build_mapping_shape(base.region, upd) if tiles else base


def parse_extent_attr(raw: Any, consts: Mapping[int, Any] | None = None) -> int | str:
    if isinstance(raw, Mapping) and "count" in raw and "axis" in raw:
        parse_mapping(raw.get("axis"))
        raw = raw.get("count")
    ev = eval_scalar_expr(raw, consts)
    return ev if ev is not None else "dynamic"


def make_tensor_spec(
    vid: int, name: str, sh: ParsedMappingShape, dt: str, comm: int | None = None
) -> pr.TensorSpec:
    per_chip, cls_v = non_chip_axes(sh), [v for c, v in sh.class_sizes.items() if c != "Chip"]
    ax_e = math.prod(per_chip.values()) if per_chip else sh.class_sizes.get("InSlice", 0)
    elems = min(ax_e, math.prod(cls_v)) if (per_chip and cls_v) else ax_e
    nb = max(1, math.ceil(elems * pr.dtype_bytes(dt))) if elems > 0 else 0
    f8, f4 = dt in ("e4m3", "e5m2", "fp8", "f8"), dt in ("fp4", "e2m1", "f4")
    sd = sh.sharded if sh.chip_count > 1 else None
    return pr.TensorSpec(vid, name, sh.space, dt, sh.axes, nb, 0, None, 0, 0, f8, f4, comm, sd)


def contraction_shape_from_args(raw: Any) -> pr.ContractionShape:
    ca, ps = require_mapping(raw, "ContractionArgs"), parse_mapping_shape
    ish, tsh = ps(ca.get("input_shape")), ps(ca.get("trf_shape"))
    osh, csh = ps(ca.get("output_shape")), ps(ca.get("computation_shape"))
    ia, ta, oa, cpa = (in_slice_axes(s) for s in (ish, tsh, osh, csh))
    _ = parse_element_type(ca.get("input_element_type"))
    wb = pr.dtype_bytes(parse_element_type(ca.get("trf_element_type")))
    g = m = k = n = 1
    for a in sorted(set(ia) | set(ta) | set(oa)):
        ei, et, eo = ia.get(a, 1), ta.get(a, 1), oa.get(a, 1)
        if ei > 1 and et > 1 and eo > 1:
            ec = max(cpa.get(a, 1), ei, et, eo)
            if ei * et * eo >= ec * ec:
                n, m, k = n * max(1, ec // ei), m * max(1, ec // et), k * max(1, ec // eo)
                g *= max(1, (ei * et * eo) // (ec * ec))
            else:
                g *= min(ei, et, eo)
        elif ei > 1 and eo > 1:
            m *= max(ei, eo)
        elif eo == 1:
            k *= max(ei, et)
        else:
            n *= max(et, eo)
    f8, f4, sh = wb == 1.0, wb == 0.5, osh.sharded or osh.chip_count == 1
    return pr.ContractionShape(m, k, n, g, f8, f4, wb == 4.0 and not (f8 or f4), sh)
