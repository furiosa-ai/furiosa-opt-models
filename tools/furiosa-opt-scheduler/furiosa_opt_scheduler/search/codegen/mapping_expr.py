"""Structured VISA axis-expression mapping formatter and logical-tensor identity checks."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Final, NamedTuple

from ...ir import program as ir

VALID_AXIS_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NON_ALNUM_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9]+")
GENERIC_AXES: Final[frozenset[str]] = frozenset({"Rows", "M", "K", "N", "B", "D0", "D1"})
SPACE_PREFIX: Final[dict[ir.Space, str]] = {
    ir.Space.HBM: "Hbm",
    ir.Space.DM: "Dm",
    ir.Space.UNKNOWN: "Dm",
    ir.Space.TRF: "Trf",
    ir.Space.VRF: "Vrf",
}


class AxisExtent(NamedTuple):
    axis: str
    size: int


class ResolvedAxes(NamedTuple):
    dims: Sequence[AxisExtent]
    cuts: Sequence[ir.AxisCut]


class FormattedMapping(NamedTuple):
    name: str
    sequence: str
    chip: str
    cluster: str
    slice: str
    in_slice: str


class LogicalTensorSig(NamedTuple):
    dims: ir.FrozenMapping[str, int]
    volume: int


def collect_level_cuts(templates: Sequence[ir.ShapeTemplate], level: str) -> list[ir.AxisCut]:
    by_axis: dict[str, ir.AxisCut] = {}
    for tpl in templates:
        for cut in tpl.cuts:
            prev = by_axis.get(cut.axis)
            if cut.level == level and (prev is None or cut.factor > prev.factor):
                by_axis[cut.axis] = cut
    return list(by_axis.values())


def axis_cut_factor(cuts: Sequence[ir.AxisCut], axis: str, level: str) -> int:
    best = 1
    for cut in cuts:
        if cut.axis == axis and cut.level == level and cut.factor > best:
            best = cut.factor
    return best


def logical_tensor_sig(tpl: ir.ShapeTemplate, ts: ir.TensorSpec | None = None) -> LogicalTensorSig:
    raw = tpl.dims or (tuple(ts.axes.items()) if ts is not None else ())
    dmap = {ax: max(1, sz) for ax, sz in raw if sz > 1}
    if dmap:
        vol = math.prod(dmap.values())
    else:
        nb = tpl.nbytes or (ts.nbytes if ts is not None else 0)
        vol = max(1, int(nb / ir.dtype_bytes(tpl.dtype))) if nb > 0 else 0
    return LogicalTensorSig(ir.FrozenMapping(dmap), vol)


def count_vid_uses(program: ir.Program) -> dict[int, int]:
    counts: dict[int, int] = {}
    for op in program.active_ops():
        for vid in op.inputs:
            counts[vid] = counts.get(vid, 0) + 1
    for vid in program.outputs:
        counts[vid] = counts.get(vid, 0) + 1
    return counts


def same_logical_tensor(src: LogicalTensorSig, dst: LogicalTensorSig) -> bool:
    if src.volume > 0 and dst.volume > 0 and src.volume != dst.volume:
        return False
    if src.dims and dst.dims:
        if dict(src.dims) == dict(dst.dims):
            return True
        if sorted(src.dims.values()) != sorted(dst.dims.values()):
            return False
        s_keys, d_keys = set(src.dims), set(dst.dims)
        return s_keys <= GENERIC_AXES or d_keys <= GENERIC_AXES
    return True


def has_axis_expr(expr: str) -> bool:
    return any(ch.isalpha() for ch in expr)


def level_size(expr: str, name: str, tag: str) -> int | None:
    s = expr.strip()
    if s.isdigit():
        return int(s)
    if "#" in s and (tail := s.rsplit("#", 1)[1].strip()).isdigit():
        return int(tail)
    hit = re.search(rf"{tag}(\d+)", name)
    return int(hit.group(1)) if hit else None


def same_grid(sc: str, ss: str, sn: str, dc: str, ds: str, dn: str) -> bool:
    if sc == dc and ss == ds:
        return True
    vals = (
        level_size(sc, sn, "Cl"),
        level_size(dc, dn, "Cl"),
        level_size(ss, sn, "Sl"),
        level_size(ds, dn, "Sl"),
    )
    return None not in vals and vals[0] == vals[1] and vals[2] == vals[3]


def resolve_domain_axes(tpl: ir.ShapeTemplate, ts: ir.TensorSpec | None) -> ResolvedAxes:
    tpl_dims = [AxisExtent(ax, max(1, sz)) for ax, sz in tpl.dims if VALID_AXIS_RE.match(ax)]
    ts_dims = (
        [AxisExtent(ax, max(1, sz)) for ax, sz in ts.axes.items() if VALID_AXIS_RE.match(ax)]
        if ts is not None
        else []
    )
    if not tpl_dims:
        return ResolvedAxes(ts_dims, tpl.cuts)
    if not ts_dims or not any(d.axis not in GENERIC_AXES for d in ts_dims):
        return ResolvedAxes(tpl_dims, tpl.cuts)
    cand_ts = ts_dims
    if len(cand_ts) != len(tpl_dims):
        cand_ts = [d for d in ts_dims if d.size > 1]
    exact_sizes = len(cand_ts) == len(tpl_dims) and sorted(d.size for d in cand_ts) == sorted(
        d.size for d in tpl_dims
    )
    div_sizes = (
        not exact_sizes
        and len(cand_ts) == len(tpl_dims)
        and all(td.axis in GENERIC_AXES for td in tpl_dims)
        and all(
            sd.size >= td.size and sd.size % td.size == 0
            for td, sd in zip(tpl_dims, cand_ts, strict=True)
        )
    )
    if not (exact_sizes or div_sizes):
        return ResolvedAxes(tpl_dims, tpl.cuts)
    used_idx: set[int] = set()
    rename: dict[str, str] = {}
    for td in tpl_dims:
        for i, sd in enumerate(cand_ts):
            if i not in used_idx and sd.axis == td.axis and sd.size == td.size:
                used_idx.add(i)
                break
    for i, td in enumerate(tpl_dims):
        if (
            td.axis in GENERIC_AXES
            and td.axis not in rename
            and i not in used_idx
            and (cand_ts[i].size == td.size or (div_sizes and cand_ts[i].size % td.size == 0))
            and cand_ts[i].axis not in GENERIC_AXES
        ):
            rename[td.axis] = cand_ts[i].axis
            used_idx.add(i)
    for td in tpl_dims:
        if td.axis in GENERIC_AXES and td.axis not in rename:
            for i, sd in enumerate(cand_ts):
                if i not in used_idx and sd.size == td.size and sd.axis not in GENERIC_AXES:
                    rename[td.axis] = sd.axis
                    used_idx.add(i)
                    break
    if not rename:
        return ResolvedAxes(tpl_dims, tpl.cuts)
    dims = [AxisExtent(rename.get(d.axis, d.axis), d.size) for d in tpl_dims]
    cuts = [ir.AxisCut(rename.get(c.axis, c.axis), c.factor, c.level) for c in tpl.cuts]
    return ResolvedAxes(dims, cuts)


def format_mapping_fields(
    tpl: ir.ShapeTemplate,
    tile_rows: int,
    ts: ir.TensorSpec | None = None,
    *,
    chips: int = 1,
) -> FormattedMapping:
    seq = max(1, math.prod((c.factor for c in collect_level_cuts((tpl,), "time")), start=1))
    chip_cuts = collect_level_cuts((tpl,), "chip")
    chip = max(1, math.prod((c.factor for c in chip_cuts), start=1)) if chip_cuts else max(1, chips)
    if tpl.space == ir.Space.HBM:
        cluster, sl, act, pfx = 1, 1, 1, "Hbm"
    else:
        act = max(1, min(512, tpl.active_slices))
        cl_p = math.prod((c.factor for c in collect_level_cuts((tpl,), "cluster")), start=1)
        pe_p = max(
            1, min(4, math.prod((c.factor for c in collect_level_cuts((tpl,), "pe")), start=1))
        )
        sl_p = pe_p * math.prod((c.factor for c in collect_level_cuts((tpl,), "slice")), start=1)
        cluster = 2 if (cl_p >= 2 or act > 256 or sl_p > 256) else 1
        sl = min(
            256,
            max(1, math.ceil(sl_p / cluster))
            if sl_p > 256
            else (sl_p if sl_p > 1 else max(1, act // cluster)),
        )
        pfx = SPACE_PREFIX[tpl.space]
    resolved = resolve_domain_axes(tpl, ts)
    dims, cuts = resolved.dims, resolved.cuts
    if not dims:
        nb = tpl.nbytes or (ts.nbytes if ts is not None else 0)
        total = max(1, int(nb / ir.dtype_bytes(tpl.dtype))) if nb > 0 else max(1, tile_rows)
        in_sl = max(1, math.ceil(total / (seq * chip * cluster * sl)))
        return FormattedMapping(
            f"{pfx}S{seq}C{chip}K{cluster}P{sl}I{in_sl}",
            str(seq),
            str(chip),
            str(cluster),
            f"{sl} # 256" if (tpl.space == ir.Space.DM and sl < 256) else str(sl),
            str(in_sl),
        )
    chip_s = str(chip)
    if tpl.space == ir.Space.HBM:
        seq_s, cl_s, sl_s = str(seq), "1", "1"
        in_s = ", ".join(d.axis for d in dims)
    else:
        seq_parts: list[str] = []
        cl_parts: list[str] = []
        sl_parts: list[str] = []
        in_parts: list[str] = []
        sl_prod = 1
        for d in dims:
            ax, sz = d.axis, d.size
            rem = sz
            f_seq = axis_cut_factor(cuts, ax, "time")
            f_cl = axis_cut_factor(cuts, ax, "cluster")
            f_sl = axis_cut_factor(cuts, ax, "pe") * axis_cut_factor(cuts, ax, "slice")
            if f_seq > 1 and rem >= f_seq and rem % f_seq == 0:
                stride = rem // f_seq
                seq_parts.append(f"{ax} / {stride}")
                rem = stride
            if f_cl > 1 and rem >= f_cl and rem % f_cl == 0:
                stride = rem // f_cl
                cl_parts.append(f"{ax} / {stride}" if rem == sz else f"{ax} % {rem} / {stride}")
                rem = stride
            if f_sl > 1 and rem >= f_sl and rem % f_sl == 0:
                stride = rem // f_sl
                sl_parts.append(f"{ax} / {stride}" if rem == sz else f"{ax} % {rem} / {stride}")
                sl_prod *= f_sl
                rem = stride
            if rem == sz:
                in_parts.append(ax)
            elif rem > 1:
                in_parts.append(f"{ax} % {rem}")
        seq_s = ", ".join(seq_parts) if seq_parts else str(seq)
        cl_s = ", ".join(cl_parts) if cl_parts else str(cluster)
        if sl_parts:
            target_sl = 256 if tpl.space == ir.Space.DM else max(sl, min(256, act // cluster))
            joined = sl_parts[0] if len(sl_parts) == 1 else f"[{', '.join(sl_parts)}]"
            sl_s = f"{joined} # {target_sl}" if target_sl > sl_prod else ", ".join(sl_parts)
        else:
            sl_s = f"{sl} # 256" if (tpl.space == ir.Space.DM and sl < 256) else str(sl)
        in_s = ", ".join(in_parts) if in_parts else f"{dims[-1].axis} % 1"
    stem = (
        "".join(
            "".join(p[:1].upper() + p[1:] for p in NON_ALNUM_RE.split(d.axis) if p)
            for d in dims[:2]
        )
        or "Tensor"
    )
    sig = f"{pfx}|{seq_s}|{chip_s}|{cl_s}|{sl_s}|{in_s}".encode()
    digest = hashlib.sha256(sig).hexdigest()[:6]
    return FormattedMapping(
        f"{pfx}{stem}Cl{cluster}Sl{sl}H{digest}", seq_s, chip_s, cl_s, sl_s, in_s
    )
