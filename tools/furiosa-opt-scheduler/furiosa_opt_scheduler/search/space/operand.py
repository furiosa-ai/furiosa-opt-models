"""Structural identity, shared operand primitives, provenance, and VRF-scale discovery."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Literal

from ...cost.events import Shape
from ...cost.transfer_synth import switch_params
from ...ir import mapping as mp
from ...ir import work
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...ir.schedule.rewrite.axis_sem import axis_extent
from ...ir.schedule.rewrite.common import collect_ops
from ...ir.visa.ir import VisaIr
from ...machine import Machine

__all__ = [
    "LayoutChoice",
    "PortProvenance",
    "ScalePair",
    "SpaceCtx",
    "StructKey",
    "choice_identity",
    "derive_provenance",
    "dm_parts",
    "find_scale_pairs",
    "is_hbm_vt",
    "is_rf_vt",
    "is_trf_vt",
    "layout_key",
    "make_sw",
    "mapping_key",
    "mk_choice",
    "normalize_layout_mode",
    "op_loop_bounds",
    "op_vals",
    "resolve_indexed_vt",
    "scale_owner_ok",
    "scale_work",
    "scaled_dm",
    "scaled_trf",
    "single_xfer",
    "slice_pe",
    "ssa_versions",
    "upd_dm",
    "validate_choice_outputs",
    "value_key",
    "with_dm",
    "work_key",
]
StructKey = tuple[object, ...]
BlockPath = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class SpaceCtx:
    schedule: sc.ScheduleIr
    visa: VisaIr
    shape: Shape
    machine: Machine


@dataclass(frozen=True, slots=True)
class PortProvenance:
    root: sc.ValId
    version: int
    index_map: tuple[str, ...]
    port: int
    format: str
    scale_group: tuple[str | None, int | None]
    accum_law: str


@dataclass(frozen=True, slots=True)
class ScalePair:
    scale_op: sc.OpId
    contract_op: sc.OpId
    act_val: sc.ValId
    weight_val: sc.ValId
    scale_val: sc.ValId


@dataclass(frozen=True, slots=True)
class LayoutChoice:
    in_layouts: PyMapping[sc.ValId, sc.ValueType]
    out_layout: sc.ValueType
    work: tuple[work.Item, ...] | None = None
    elided: bool = False
    source: sc.ValId | None = None
    out_layouts: PyMapping[sc.ValId, sc.ValueType] = MappingProxyType({})
    provenance: tuple[PortProvenance, ...] = ()
    is_base: bool = False

    def out_for(self, vid: sc.ValId) -> sc.ValueType:
        return self.out_layouts.get(vid, self.out_layout)


def op_vals(op: sc.Op) -> tuple[sc.ValId, ...]:
    return tuple(a.val for a in op.args if isinstance(a, sc.Val))


def single_xfer(op: sc.Op) -> sc.ValId | None:
    return (
        op.args[0].val
        if op.is_transfer
        and not op.aliases
        and len(op.args) == 1
        and isinstance(op.args[0], sc.Val)
        and len(op.outs) == 1
        else None
    )


def scaled_dm(vt: sc.ValueType) -> tuple[sc.Dm, sc.Dm] | None:
    return (
        (vt.data, vt.scale)
        if isinstance(vt, sc.Scaled) and isinstance(vt.data, sc.Dm) and isinstance(vt.scale, sc.Dm)
        else None
    )


def scaled_trf(vt: sc.ValueType) -> tuple[sc.Trf, sc.Vrf] | None:
    return (
        (vt.data, vt.scale)
        if isinstance(vt, sc.Scaled)
        and isinstance(vt.data, sc.Trf)
        and isinstance(vt.scale, sc.Vrf)
        else None
    )


def dm_parts(vt: sc.ValueType) -> tuple[sc.Dm, sc.Dm | None] | None:
    return (vt, None) if isinstance(vt, sc.Dm) else scaled_dm(vt)


def is_trf_vt(vt: sc.ValueType) -> bool:
    return isinstance(vt, sc.Trf) or scaled_trf(vt) is not None


def is_hbm_vt(vt: sc.ValueType) -> bool:
    return isinstance(vt, sc.Hbm) or (
        isinstance(vt, sc.Scaled) and (isinstance(vt.data, sc.Hbm) or isinstance(vt.scale, sc.Hbm))
    )


def is_rf_vt(vt: sc.ValueType) -> bool:
    return isinstance(vt, sc.Trf | sc.Vrf) or (
        isinstance(vt, sc.Scaled)
        and (isinstance(vt.data, sc.Trf | sc.Vrf) or isinstance(vt.scale, sc.Trf | sc.Vrf))
    )


def op_loop_bounds(
    ir: sc.ScheduleIr, op_id: sc.OpId, bounds: PyMapping[str, int] | None = None
) -> dict[str, tuple[int, int, int]]:
    """Maps each enclosing `Fold.var` of `op_id` to `(lo_idx, hi_excl, axis_trips)`."""
    found: dict[str, tuple[int, int, int]] | None = None

    def walk(stmts: tuple[sc.Stmt, ...], env: dict[str, tuple[int, int, int]]) -> None:
        nonlocal found
        if found is not None:
            return
        for st in stmts:
            match st:
                case sc.Op(id=oid) if oid == op_id:
                    found = dict(env)
                    return
                case sc.Fold(var=var, axis=ax, tile=tile, start=st_i, end=en_i, body=body):
                    raw_ext = (
                        bounds[ax]
                        if bounds is not None and ax in bounds
                        else (axis_extent(ir, ax) or (tile or 1))
                    )
                    trips = (raw_ext + tile - 1) // tile if tile and raw_ext > 0 else raw_ext
                    lo = st_i.off if isinstance(st_i, sc.Start) else 0
                    hi = (
                        trips + en_i.off
                        if isinstance(en_i, sc.End)
                        else (en_i.upper + en_i.off if isinstance(en_i, sc.Count) else trips)
                    )
                    walk(body, {**env, var: (lo, hi, trips)})
                case sc.Branch(then_body=tb, else_body=eb):
                    walk(tb, env)
                    walk(eb, env)
                case _:
                    pass

    walk(ir.body, {})
    return found if found is not None else {}


def resolve_indexed_dm(
    s_dm: sc.Dm,
    d_vt: sc.Dm | sc.Trf | sc.Vrf,
    idx_args: tuple[sc.Idx, ...],
    loop_bounds: PyMapping[str, tuple[int, int, int]] | None = None,
    axis_bounds: PyMapping[str, int] | None = None,
) -> tuple[sc.Dm, tuple[int, ...]] | None:
    if not idx_args:
        return (s_dm, ())
    eff_ax = {**(axis_bounds or {}), **d_vt.axis_sizes(), **s_dm.axis_sizes()}

    def idx_range(idx: sc.LoopIndex) -> tuple[int, int] | None:
        match idx:
            case sc.Loop(var=var, off=off):
                if loop_bounds is not None:
                    if var not in loop_bounds:
                        return None
                    lo, hi_excl, _ = loop_bounds[var]
                    lo_i, hi_i = lo + off, (hi_excl - 1 if hi_excl > lo else lo) + off
                    return (lo_i, hi_i) if lo_i >= 0 else None
                return (off, off) if off >= 0 else None
            case sc.Start(off=off):
                return (off, off) if off >= 0 else None
            case sc.End(axis=ax, off=off):
                ext = eff_ax.get(ax, 0)
                pos = (ext + off) if ext > 0 else off
                return (pos, pos) if pos >= 0 else None
            case sc.Count(upper=upper, off=off):
                lo_i, hi_i = off, upper + off
                return (lo_i, hi_i) if lo_i >= 0 else None

    ranges: list[tuple[int, int]] = []
    for arg in idx_args:
        rng = idx_range(arg.index)
        if rng is None:
            return None
        if (
            isinstance(arg.index, sc.Loop)
            and loop_bounds is not None
            and arg.index.var in loop_bounds
            and rng[1] >= loop_bounds[arg.index.var][2]
        ):
            return None
        ranges.append(rng)
    extra = s_dm.axes() - d_vt.axes()
    if not extra:
        return (s_dm, ())
    el, sl = s_dm.element, s_dm.slice
    peeled: list[int] = []
    for rng in ranges:
        if isinstance(el, mp.Pair) and el.left.axes() <= extra:
            fac, el = el.left, el.right
        elif isinstance(sl, mp.Pair) and sl.left.axes() <= extra:
            fac, sl = sl.left, sl.right
        else:
            return None
        fac_ext = fac.allocated(eff_ax)
        if rng[0] < 0 or rng[1] >= fac_ext:
            return None
        peeled.append(fac_ext)
    out_dm = s_dm if (el is s_dm.element and sl is s_dm.slice) else upd_dm(s_dm, sl, el)
    return (out_dm, tuple(peeled))


def resolve_indexed_vt(
    src: sc.ValueType,
    dst: sc.ValueType,
    idx_args: tuple[sc.Idx, ...] | int,
    loop_bounds: PyMapping[str, tuple[int, int, int]] | None = None,
    axis_bounds: PyMapping[str, int] | None = None,
) -> sc.ValueType | None:
    if isinstance(idx_args, int):
        if idx_args <= 0:
            return src
        idx_args = tuple(sc.Idx(index=sc.Start(axis="", off=0)) for _ in range(idx_args))
    if not idx_args:
        return src
    if isinstance(src, sc.Dm) and isinstance(dst, sc.Dm | sc.Trf | sc.Vrf):
        hit = resolve_indexed_dm(src, dst, idx_args, loop_bounds, axis_bounds)
        return hit[0] if hit is not None else None
    if isinstance(src, sc.Scaled) and isinstance(dst, sc.Scaled):
        nd_hit = (
            resolve_indexed_dm(src.data, dst.data, idx_args, loop_bounds, axis_bounds)
            if isinstance(src.data, sc.Dm) and isinstance(dst.data, sc.Dm | sc.Trf | sc.Vrf)
            else (src.data, ())
        )
        ns_hit = (
            resolve_indexed_dm(src.scale, dst.scale, idx_args, loop_bounds, axis_bounds)
            if isinstance(src.scale, sc.Dm) and isinstance(dst.scale, sc.Dm | sc.Trf | sc.Vrf)
            else (src.scale, ())
        )
        if nd_hit is None or ns_hit is None or nd_hit[1] != ns_hit[1]:
            return None
        nd, ns = nd_hit[0], ns_hit[0]
        return (
            src
            if (nd is src.data and ns is src.scale)
            else src.model_copy(update={"data": nd, "scale": ns})
        )
    if (
        isinstance(src, sc.Scaled)
        and isinstance(dst, sc.Dm | sc.Trf | sc.Vrf)
        and isinstance(src.scale, sc.Dm)
    ):
        ns_hit = resolve_indexed_dm(src.scale, dst, idx_args, loop_bounds, axis_bounds)
        if ns_hit is None:
            return None
        return src if ns_hit[0] is src.scale else src.model_copy(update={"scale": ns_hit[0]})
    return src


def normalize_layout_mode(
    op: sc.Op, inp: sc.ValueType, gain: sc.ValueType
) -> Literal["intra", "inter_full", "inter_sub"] | None:
    """Classifies `Normalize<Width>` layout (`intra` / `inter_full` / `inter_sub`), or `None`."""
    if op.op != sc.OpName.NORMALIZE:
        return None
    w_param = next((p for p in op.params if isinstance(p, sc.AxisParam)), None)
    if w_param is None or not isinstance(inp, sc.Dm) or not isinstance(gain, sc.Dm):
        return None
    w_sym = w_param.axis.symbol
    if (
        inp.scalar != mp.Scalar.BF16
        or gain.scalar != mp.Scalar.BF16
        or inp.chip != gain.chip
        or inp.slice != gain.slice
        or inp.cluster.allocated() != gain.cluster.allocated()
    ):
        return None
    if (
        inp.cluster == gain.cluster
        and w_sym not in inp.slice.axes()
        and w_sym not in inp.cluster.axes()
        and isinstance(gain.element, mp.Symbol)
        and gain.element.symbol == w_sym
        and isinstance(inp.element, mp.Pair)
        and isinstance(inp.element.right, mp.Symbol)
        and inp.element.right.symbol == w_sym
        and w_sym not in inp.element.left.axes()
    ):
        return "intra"
    if not (
        isinstance(gain.element, mp.Modulo)
        and isinstance(gain.element.inner, mp.Symbol)
        and gain.element.inner.symbol == w_sym
        and isinstance(inp.element, mp.Pair)
        and inp.element.right == gain.element
        and w_sym not in inp.element.left.axes()
    ):
        return None
    part = gain.element.modulo
    w_size = gain.element.inner.size

    def full_reduce_cross(node: mp.Mapping) -> bool | None:
        cur = node.inner if isinstance(node, mp.Padding) and node.padding == 256 else node
        if not isinstance(cur, mp.Stride) or cur.stride != part:
            return None
        inner = cur.inner
        if isinstance(inner, mp.Symbol) and inner.symbol == w_sym:
            return False
        if (
            isinstance(inner, mp.Modulo)
            and isinstance(inner.inner, mp.Symbol)
            and inner.inner.symbol == w_sym
        ):
            return inner.modulo < w_size
        return None

    def slice_reduce_cross(node: mp.Mapping) -> bool | None:
        if (hit := full_reduce_cross(node)) is not None:
            return hit
        if isinstance(node, mp.Pair) and w_sym not in node.left.axes():
            return slice_reduce_cross(node.right)
        return None

    if (cross := full_reduce_cross(inp.slice)) is not None:
        return None if (cross and inp.cluster.allocated() != 2) else "inter_full"
    if (cross := slice_reduce_cross(inp.slice)) is not None:
        return None if (cross and inp.cluster.allocated() != 2) else "inter_sub"
    return None


def upd_dm(dm: sc.Dm, sl: mp.Mapping, el: mp.Mapping | None = None) -> sc.Dm:
    return dm.model_copy(update={"slice": sl, **({"element": el} if el is not None else {})})


def with_dm(
    vt: sc.ValueType, sl: mp.Mapping, el: mp.Mapping | None = None, sc_el: mp.Mapping | None = None
) -> sc.ValueType | None:
    if isinstance(vt, sc.Dm):
        return upd_dm(vt, sl, el)
    return (
        vt.model_copy(update={"data": upd_dm(sd[0], sl, el), "scale": upd_dm(sd[1], sl, sc_el)})
        if (sd := scaled_dm(vt)) is not None and isinstance(vt, sc.Scaled)
        else None
    )


def slice_pe(
    dm: sc.Dm | sc.Trf | sc.Vrf, eff: PyMapping[str, int], pe_sl: int, *, logical: bool = False
) -> tuple[int, int]:
    asl = max(1, dm.cluster.allocated(eff)) * max(
        1, dm.slice.logical(eff) if logical else dm.slice.allocated(eff)
    )
    return asl, max(1, (asl + pe_sl - 1) // pe_sl)


def make_sw(
    tag: str, hit: tuple[mt.SwitchConfig, int], tb: int, sl_b: int, unit: work.ComputeUnit | None
) -> work.Switch:
    r, s0 = switch_params(hit[0], hit[1])
    s1 = hit[0].slice1 if isinstance(hit[0], mt.SliceSwitch) else None
    t0 = hit[0].time0 if isinstance(hit[0], mt.InterTranspose | mt.Broadcast01) else 1
    return work.Switch(
        tag,
        tb,
        max(1, s1 * s0) if (s1 and s0) else r,
        hit[0].kind,
        s0,
        sl_b,
        unit,
        slice1=s1,
        time0=t0,
    )


def scale_work(it: work.Item, k: int, n_sl: int, ape: int) -> work.Item:
    if isinstance(it, work.Ve):
        return (
            replace(it, slice_ops=max(1, math.ceil(it.slice_ops / k)))
            if it.slice_ops
            else replace(it, ops=max(1, math.ceil(it.ops / k)))
        )
    if isinstance(it, work.Te):
        return (
            replace(it, slice_bytes=max(1, math.ceil(it.slice_bytes / k)))
            if it.slice_bytes
            else replace(it, bytes_count=max(1, math.ceil(it.bytes_count / k)))
        )
    if isinstance(it, work.Sram):
        sb = max(1, math.ceil(it.slice_bytes / k)) if it.slice_bytes is not None else None
        return replace(it, slice_bytes=sb, active_slices=n_sl, active_pes=ape)
    return (
        replace(it, slice_bytes=max(1, math.ceil(it.slice_bytes / k)))
        if isinstance(it, work.Switch) and it.slice_bytes is not None
        else it
    )


def mk_choice(
    ins: PyMapping[sc.ValId, sc.ValueType],
    outs: PyMapping[sc.ValId, sc.ValueType],
    dst: sc.ValueType,
    items: tuple[work.Item, ...] | None = None,
    *,
    elided: bool = False,
) -> LayoutChoice:
    return LayoutChoice(MappingProxyType(ins), dst, items, elided, None, MappingProxyType(outs))


def mapping_key(n: mp.Mapping) -> StructKey:
    if isinstance(n, mp.Pair):
        return ("P", mapping_key(n.left), mapping_key(n.right))
    if isinstance(n, mp.UnaryMapping):
        ex = (
            (n.padding, n.padding_kind.value)
            if isinstance(n, mp.Padding)
            else (n.stride,)
            if isinstance(n, mp.Stride)
            else (n.modulo,)
            if isinstance(n, mp.Modulo)
            else (n.resize,)
        )
        return (type(n).__name__, *ex, mapping_key(n.inner))
    return (
        ("Sh", n.offset, mapping_key(n.axis))
        if isinstance(n, mp.Shift)
        else (type(n).__name__, *(getattr(n, k) for k in type(n).model_fields))
    )


def value_key(vt: sc.ValueType) -> StructKey:
    if isinstance(vt, sc.Scaled):
        return (
            "Scaled",
            vt.format.value,
            vt.group_axis,
            vt.group_size,
            value_key(vt.data),
            value_key(vt.scale),
        )
    return (
        ("Opaque", vt.rust_type)
        if isinstance(vt, sc.Opaque)
        else (vt.kind, vt.scalar.value, *(mapping_key(m) for _, m in vt.fields()))
    )


def work_key(items: tuple[work.Item, ...] | None) -> tuple[StructKey, ...] | None:
    if items is None:
        return None

    def ik(it: work.Item) -> StructKey:
        return (
            type(it).__name__,
            *(
                ik(v) if isinstance(v := getattr(it, f.name), work.Switch) else v
                for f in fields(it)
            ),
        )

    return tuple(ik(it) for it in items)


def choice_identity(c: LayoutChoice, prov: tuple[PortProvenance, ...] = ()) -> StructKey:
    ins = tuple(sorted((int(v), value_key(t)) for v, t in c.in_layouts.items()))
    outs = (
        tuple(sorted((int(v), value_key(t)) for v, t in c.out_layouts.items()))
        if c.out_layouts
        else ((0, value_key(c.out_layout)),)
    )
    return (
        ins,
        outs,
        c.elided,
        int(c.source) if c.source is not None else -1,
        work_key(c.work),
        prov or c.provenance,
    )


layout_key = choice_identity


def validate_choice_outputs(op: sc.Op, choice: LayoutChoice, ir: sc.ScheduleIr) -> bool:
    if len(op.outs) > 1 and any(v not in choice.out_layouts for v in op.outs):
        return False
    if choice.out_layouts and any(v not in choice.out_layouts for v in op.outs):
        return False
    return all(
        isinstance(b := ir.values[v], sc.Scaled) == isinstance(c := choice.out_for(v), sc.Scaled)
        and (
            not isinstance(b, sc.Scaled)
            or (
                isinstance(c, sc.Scaled)
                and b.format == c.format
                and b.group_axis == c.group_axis
                and b.group_size == c.group_size
            )
        )
        for v in op.outs
    )


def ssa_versions(ir: sc.ScheduleIr) -> dict[sc.ValId, int]:
    """Assigns deterministic SSA definition versions in program order across all defs."""
    vers: dict[sc.ValId, int] = {}
    ver = 0
    for vid in ir.inputs:
        ver += 1
        vers[vid] = ver

    def walk(stmts: tuple[sc.Stmt, ...]) -> None:
        nonlocal ver
        for st in stmts:
            if isinstance(st, sc.Empty):
                ver += 1
                vers[st.out] = ver
            elif isinstance(st, sc.Op):
                for vid in st.outs:
                    ver += 1
                    vers[vid] = ver
            elif isinstance(st, sc.Fold):
                for c in st.carries:
                    ver += 1
                    vers[c.param] = ver
                walk(st.body)
                for c in st.carries:
                    ver += 1
                    vers[c.out] = ver
            else:
                walk(st.then_body)
                walk(st.else_body)
                for m in st.merges:
                    ver += 1
                    vers[m.out] = ver

    walk(ir.body)
    return vers


def derive_provenance(
    op: sc.Op,
    choice: LayoutChoice,
    ir: sc.ScheduleIr,
    versions: PyMapping[sc.ValId, int],
) -> tuple[PortProvenance, ...]:
    """Derives ordered, versioned `PortProvenance` preserving argument port multiplicity."""

    def fmt_idx(idx: sc.LoopIndex) -> str:
        match idx:
            case sc.Start(axis=ax, off=off):
                return f"S:{ax}:{off}"
            case sc.End(axis=ax, off=off):
                return f"E:{ax}:{off}"
            case sc.Loop(var=var, off=off):
                return f"L:{var}:{off}"
            case sc.Count(value=cv, projection=proj, upper=up, off=off):
                p_s = (
                    f"E:{proj.index}"
                    if isinstance(proj, sc.ElementProjection)
                    else f"CD:{proj.index}:{proj.unit}"
                )
                return f"C:{int(cv)}:{p_s}:{up}:{off}"

    idx_map = tuple(fmt_idx(a.index) for a in op.args if isinstance(a, sc.Idx))
    accum = f"{op.op}:{op.method.kind}"
    entries: list[PortProvenance] = []

    def vt_meta(vt: sc.ValueType | None) -> tuple[str, tuple[str | None, int | None]]:
        if isinstance(vt, sc.Scaled):
            return vt.format.value, (vt.group_axis, vt.group_size)
        if isinstance(vt, sc.Opaque) or vt is None:
            return "Opaque", (None, None)
        return vt.scalar.value, (None, None)

    val_port = 0
    for port, arg in enumerate(op.args):
        if not isinstance(arg, sc.Val):
            continue
        vid = choice.source if (choice.source is not None and val_port == 0) else arg.val
        vt = choice.in_layouts.get(vid, ir.values.get(vid))
        fmt, sg = vt_meta(vt)
        entries.append(
            PortProvenance(
                root=vid,
                version=versions.get(vid, 0),
                index_map=idx_map,
                port=port,
                format=fmt,
                scale_group=sg,
                accum_law=accum,
            )
        )
        val_port += 1
    if not entries:
        for oi, out_v in enumerate(op.outs):
            fmt, sg = vt_meta(choice.out_for(out_v))
            entries.append(
                PortProvenance(
                    root=out_v,
                    version=versions.get(out_v, 0),
                    index_map=idx_map,
                    port=-1 - oi,
                    format=fmt,
                    scale_group=sg,
                    accum_law=accum,
                )
            )
    if not entries:
        entries.append(PortProvenance(sc.ValId(0), 0, idx_map, -1, "Unit", (None, None), accum))
    return tuple(entries)


def scale_owner_ok(
    u_op: sc.Op,
    u_lc: LayoutChoice,
    w_op: sc.Op,
    w_lc: LayoutChoice,
    prod_op: PyMapping[sc.ValId, sc.Op],
) -> bool:
    """Returns True iff scale producer `(u_op, u_lc)` owns the DM operand of `(w_op, w_lc)`."""
    if not w_op.is_contract or len(w_vals := op_vals(w_op)) != 3:
        return True
    if not u_op.outs or u_op.outs[0] != w_vals[2]:
        return True
    a_v, b_v = w_vals[0], w_vals[1]
    ta, tb = w_lc.in_layouts.get(a_v), w_lc.in_layouts.get(b_v)
    if ta is None or tb is None:
        return True
    if scaled_dm(ta) is not None and scaled_trf(tb) is not None:
        dm_owner, dm_vt = a_v, ta
    elif scaled_dm(tb) is not None and scaled_trf(ta) is not None:
        dm_owner, dm_vt = b_v, tb
    else:
        return True
    assert isinstance(dm_vt, sc.Scaled)
    u_vals = op_vals(u_op)
    if len(u_vals) != 1:
        return False
    u_src = u_lc.source if u_lc.source is not None else u_vals[0]
    u_src_vt = u_lc.in_layouts.get(u_src)
    if not isinstance(u_src_vt, sc.Scaled) or (
        u_src_vt.format != dm_vt.format
        or u_src_vt.group_axis != dm_vt.group_axis
        or u_src_vt.group_size != dm_vt.group_size
    ):
        return False
    u_idx = tuple(a for a in u_op.args if isinstance(a, sc.Idx)) if u_lc.source is None else ()
    if u_src == dm_owner and not u_idx:
        return True
    wp = prod_op.get(dm_owner)
    return bool(
        u_lc.source is None
        and wp is not None
        and wp.is_transfer
        and not wp.aliases
        and op_vals(wp) == (u_src,)
        and tuple(a for a in wp.args if isinstance(a, sc.Idx)) == u_idx
    )


def find_scale_pairs(ir: sc.ScheduleIr) -> tuple[ScalePair, ...]:
    ops = collect_ops(ir.body)
    prod, uses = {v: o for o in ops for v in o.outs}, dict[sc.ValId, int]()
    vloc: dict[sc.ValId, tuple[BlockPath, int]] = {v: ((), -1) for v in ir.inputs}
    oloc: dict[sc.OpId, tuple[BlockPath, int]] = {}
    unproved: set[sc.ValId] = set()

    def scan(stmts: tuple[sc.Stmt, ...], p: BlockPath) -> None:
        for i, st in enumerate(stmts):
            if isinstance(st, sc.Empty):
                vloc[st.out] = (p, i)
            elif isinstance(st, sc.Op):
                oloc[st.id] = (p, i)
                for v in op_vals(st):
                    uses[v] = uses.get(v, 0) + 1
                vloc.update((v, (p, i)) for v in st.outs)
                if st.aliases:
                    unproved.update(st.outs)
            elif isinstance(st, sc.Fold):
                for c in st.carries:
                    uses[c.init] = uses.get(c.init, 0) + 1
                    uses[c.result] = uses.get(c.result, 0) + 1
                    vloc[c.param], vloc[c.out] = ((*p, (i, 0)), -1), (p, i)
                    unproved.add(c.param)
                    unproved.add(c.out)
                scan(st.body, (*p, (i, 0)))
            else:
                for m in st.merges:
                    uses[m.then_val] = uses.get(m.then_val, 0) + 1
                    uses[m.else_val] = uses.get(m.else_val, 0) + 1
                    vloc[m.out] = (p, i)
                    unproved.add(m.out)
                scan(st.then_body, (*p, (i, 0)))
                scan(st.else_body, (*p, (i, 1)))

    scan(ir.body, ())
    pairs: list[ScalePair] = []
    for cop in ops:
        if (
            not cop.is_contract
            or not cop.outs
            or len(vals := op_vals(cop)) != 3
            or cop.aliases
            or (so := prod.get(sv := vals[2])) is None
            or not so.is_transfer
            or so.aliases
            or so.outs != (sv,)
            or uses.get(sv, 0) != 1
            or sv in ir.outputs
            or len(sc_v := op_vals(so)) != 1
            or not (so.args and isinstance(so.args[0], sc.Val) and so.args[0].val == sc_v[0])
        ):
            continue
        av, wv = vals[0], vals[1]
        if sc_v[0] in unproved or av in unproved or wv in unproved:
            continue
        at, wt = ir.values[av], ir.values[wv]
        if not (
            scaled_trf(at)
            and scaled_dm(wt)
            and isinstance(at, sc.Scaled)
            and isinstance(wt, sc.Scaled)
            and at.format == wt.format
            and at.group_axis == wt.group_axis
            and at.group_size == wt.group_size
            and isinstance(ir.values[sv], sc.Vrf)
            and isinstance(ir.values[cop.outs[0]], sc.Dm)
        ):
            continue
        wp, sc_i = prod.get(wv), tuple(a for a in so.args if isinstance(a, sc.Idx))
        slc = bool(
            wp
            and wp.is_transfer
            and not wp.aliases
            and op_vals(wp) == (sc_v[0],)
            and tuple(a for a in wp.args if isinstance(a, sc.Idx)) == sc_i
        )
        if ((sc_v[0] == wv and not sc_i) or slc) and av in vloc and so.id in oloc:
            (pp, pi), (cp, ci) = vloc[av], oloc[so.id]
            if (pp == cp and pi < ci) or (
                len(pp) < len(cp) and cp[: len(pp)] == pp and pi < cp[len(pp)][0]
            ):
                pairs.append(ScalePair(so.id, cop.id, av, wv, sv))
    return tuple(pairs)
