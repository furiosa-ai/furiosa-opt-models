"""Lossless parser and algebra for vISA Mapping, MappingShape, ElementType, Const, and Tile."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

from . import program as pr

VALID_PADDING_KINDS = frozenset(("Bottom", "Zero", "Top"))
AX_NAMES = "Chip Cluster Split Partitioning Pe TrfMacRows InSlice Access"
VALID_AXIS_CLASSES = frozenset(AX_NAMES.split())
INT_CONST_TAGS = frozenset("Usize Isize I32 U32 I64 U64 I8 I16 I4".split())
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


def require_int(raw: Any, ctx: str, *, min_val: int = 0) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < min_val:
        raise pr.SsaError(f"expected integer >= {min_val} for {ctx}, got {raw!r}")
    return raw


def require_mapping(raw: Any, ctx: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise pr.SsaError(f"expected object for {ctx}, got {type(raw).__name__}")
    return raw


def require_list(raw: Any, ctx: str, *, non_empty: bool = False) -> list[Any]:
    if not isinstance(raw, list) or (non_empty and not raw):
        raise pr.SsaError(f"expected {'non-empty ' if non_empty else ''}list for {ctx}")
    return raw


def single_variant(raw: Any, ctx: str) -> list[Any]:
    if isinstance(raw, str):
        return [raw, None]
    obj = require_mapping(raw, ctx)
    if len(obj) != 1:
        raise pr.SsaError(f"expected single-variant enum for {ctx}, got {sorted(obj)}")
    return [str(k := next(iter(obj))), obj[k]]


def parse_const(raw: Any) -> int | bool | float | None:
    tag, val = single_variant(raw, "Const")
    if tag == "Unit" and val is None:
        return None
    if tag == "Bool" and isinstance(val, bool):
        return val
    if tag in ("Int", "Float"):
        it, iv = single_variant(val, tag)
        if tag == "Int" and it in INT_CONST_TAGS and type(iv) is int:
            return iv
        if tag == "Float" and it == "F32":
            if iv is None:
                return float("nan")
            if type(iv) in (int, float):
                return float(iv)
        if tag == "Float" and it == "Bf16" and type(iv) is int and 0 <= iv <= 65_535:
            return iv
        if tag == "Float" and it == "F8e4m3" and type(iv) is int and 0 <= iv <= 255:
            return iv
    raise pr.SsaError(f"invalid Const: {raw!r}")


def parse_scalar_key(raw: Any) -> int:
    s = str(raw)
    if not s.isdigit():
        raise pr.SsaError(f"invalid ScalarVar constant key: {raw!r}")
    return int(s)


def parse_spm_write_kind(raw: Any) -> None:
    kt, kp = single_variant(raw, "SpmWriteKind")
    if kt == "Zero" and kp is None:
        return
    if kt == "Store":
        st = require_mapping(kp, "SpmWriteKind::Store")
        require_int(st.get("index"), "SpmWriteKind::Store.index")
        require_int(st.get("value"), "SpmWriteKind::Store.value")
        return
    raise pr.SsaError(f"invalid SpmWriteKind: {raw!r}")


def parse_output_binding(raw: Any, ctx_name: str) -> list[int | None]:
    tag, payload = single_variant(raw, f"{ctx_name}.output")
    g = require_mapping(payload, f"OutputBinding::{tag}").get
    res = require_int(g("result"), f"{tag}.result")
    if tag in ("Fresh", "WriteView"):
        return [res, None if tag == "Fresh" else require_int(g("target"), "WriteView.target")]
    raise pr.SsaError(f"unknown OutputBinding variant: {tag!r}")


def parse_tu_inputs(raw: Any) -> list[int]:
    ti, ri = require_mapping(raw, "TensorUnitInputs"), require_int
    ins = [ri(ti.get("sram_input"), "sram_input")]
    ins += [ri(ti[k], k) for k in ("interleaved_input",) if ti.get(k) is not None]
    ins += [ri(v, "vrf") for v in require_list(ti.get("vrf_inputs"), "vrf_inputs")]
    return ins + [ri(ti[k], k) for k in ("trf_input",) if ti.get(k) is not None]


def parse_loop_hint(raw: Any) -> int | None:
    if raw is None:
        return None
    ht, hp = single_variant(raw, "LoopHint")
    if ht == "Bound":
        return require_int(require_mapping(hp, "Bound").get("max"), "Bound.max", min_val=1)
    if ht == "Unroll" and hp is None:
        return None
    raise pr.SsaError(f"unknown LoopHint: {raw!r}")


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


def abstract_limits(node: VisaMapping, out: dict[str, int] | None = None) -> dict[str, int]:
    acc = {} if out is None else out
    if isinstance(node, SymbolMapping):
        if acc.setdefault(node.symbol, node.size) != node.size:
            raise pr.SsaError(f"inconsistent symbol size for {node.symbol!r}")
    elif isinstance(node, PairMapping):
        _ = (abstract_limits(node.left, acc), abstract_limits(node.right, acc))
    elif not isinstance(node, BroadcastMapping):
        abstract_limits(node.inner, acc)
    return acc


def parse_element_type(raw: Any) -> str:
    key = raw[3:] if isinstance(raw, str) and raw.startswith(("RawInt", "RawUint")) else raw
    if not isinstance(key, str) or key not in ELEMENT_TYPE_MAP:
        raise pr.SsaError(f"unknown vISA ElementType: {raw!r}")
    return ELEMENT_TYPE_MAP[key]


def build_mapping_shape(region: str, mappings: Mapping[str, VisaMapping]) -> ParsedMappingShape:
    if region not in REGION_TO_SPACE:
        raise pr.SsaError(f"unknown MappingShape region: {region!r}")
    axes, sizes = {}, {}
    for cls, m in mappings.items():
        if cls not in VALID_AXIS_CLASSES:
            raise pr.SsaError(f"unknown AxisClass: {cls!r}")
        abstract_limits(m, axes)
        sizes[cls] = mapping_size(m)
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


def apply_tiles(base: ParsedMappingShape, raw_tiles: Any) -> ParsedMappingShape:
    tiles, upd = require_list(raw_tiles, "Alias.tiles"), base.mappings.to_dict()
    for rt in tiles:
        t = require_mapping(rt, "Tile")
        _ = (parse_mapping(t.get("index")), require_int(t.get("start"), "s"))
        require_int(t.get("len"), "l", min_val=1)
        tgt = require_mapping(t.get("target"), "Tile.target")
        if not isinstance(cls := tgt.get("class"), str) or cls not in VALID_AXIS_CLASSES:
            raise pr.SsaError(f"invalid TileTarget.class: {cls!r}")
        upd[cls] = parse_mapping(tgt.get("mapping"))
    return build_mapping_shape(base.region, upd) if tiles else base


def make_tensor_spec(
    vid: int, name: str, sh: ParsedMappingShape, dt: str, comm: int | None = None
) -> pr.TensorSpec:
    elems = math.prod(sh.axes.values()) if sh.axes else sh.class_sizes.get("InSlice", 0)
    nb = max(1, math.ceil(elems * pr.dtype_bytes(dt))) if elems > 0 else 0
    f8, f4 = dt in ("e4m3", "e5m2", "fp8", "f8"), dt in ("fp4", "e2m1", "f4")
    sd = sh.sharded if sh.chip_count > 1 else None
    return pr.TensorSpec(vid, name, sh.space, dt, sh.axes, nb, 0, None, 0, 0, f8, f4, comm, sd)


def contraction_shape_from_args(raw: Any) -> pr.ContractionShape:
    ca, ps, p = require_mapping(raw, "ContractionArgs"), parse_mapping_shape, math.prod
    ia, ta = ps(ca.get("input_shape")).axes, ps(ca.get("trf_shape")).axes
    osh, _ = ps(ca.get("output_shape")), ps(ca.get("computation_shape"))
    oa, _ = osh.axes, parse_element_type(ca.get("input_element_type"))
    wb = pr.dtype_bytes(parse_element_type(ca.get("trf_element_type")))
    g = p(ia[a] for a in ia if a in ta and a in oa)
    m = p(ia[a] for a in ia if a in oa and a not in ta)
    k = p(ia[a] for a in ia if a in ta and a not in oa)
    n = p(ta[a] for a in ta if a in oa and a not in ia)
    f8, f4, sh = wb == 1.0, wb == 0.5, osh.sharded or osh.chip_count == 1
    return pr.ContractionShape(m, k, n, g, f8, f4, wb == 4.0 and not (f8 or f4), sh)
