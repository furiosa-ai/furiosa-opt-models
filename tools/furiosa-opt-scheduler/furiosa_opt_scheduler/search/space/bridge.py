"""External bridge deduplication and default bridge pricing backed by translayout."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import NamedTuple

from ...ir.program import Op, ShapeKey, ShapeTemplate, Space, TensorSpec
from ...machine.spec import Machine
from .translayout import (
    TranslayoutOption,
    classify_fetch_topology as classify_fetch_topology,
    cuts_by_level,
    resolve as price_bridge,
    tensor_sram_pages as tensor_sram_pages,
)

BridgeCost = TranslayoutOption


class ExternalBridge(NamedTuple):
    port: int
    vid: int
    option: TranslayoutOption


class ExternalStep(NamedTuple):
    option: TranslayoutOption
    dep_step: int


def resolve_external_bridge(
    ext_tpl: ShapeTemplate,
    dst: ShapeTemplate,
    dm_copy: tuple[int, ShapeTemplate] | None,
    m: Machine,
    *,
    mode: str | None = None,
    name: str = "ext",
) -> ExternalStep | None:
    dm_opt = (
        price_bridge(dm_copy[1], dst, m, mode=mode, name=name)
        if (dm_copy is not None and dst.space == Space.DM)
        else None
    )
    ext_opt = price_bridge(ext_tpl, dst, m, mode=mode, name=name)
    if mode is not None:
        if dm_opt is not None and dm_copy is not None:
            return ExternalStep(dm_opt, dm_copy[0])
        return ExternalStep(ext_opt, -1) if ext_opt is not None else None
    if dm_opt is not None and dm_copy is not None:
        if ext_opt is None or dm_opt.total_us < ext_opt.total_us:
            return ExternalStep(dm_opt, dm_copy[0])
    return ExternalStep(ext_opt, -1) if ext_opt is not None else None


def external_template(ts: TensorSpec | None) -> ShapeTemplate:
    if ts is None:
        return ShapeTemplate(Space.HBM, "bf16", (), (), 512, 256)
    dims = tuple(ts.axes.items())
    return ShapeTemplate(ts.space, ts.dtype, dims, (), 512, 256, False, ts.nbytes or None)


def external_input_template(
    ts: TensorSpec | None, dst: ShapeTemplate | None = None
) -> ShapeTemplate:
    base = external_template(ts)
    if ts is not None and ts.space == Space.HBM and ts.weight_bytes > 0 and dst is not None:
        chip_cuts = cuts_by_level(dst.cuts, "chip")
        if chip_cuts:
            return ShapeTemplate(
                base.space,
                base.dtype,
                base.dims,
                chip_cuts,
                base.active_slices,
                base.run_bytes,
                base.persistent_dm,
                base.nbytes_override,
            )
    return base


def dedup_bridges(
    vids: tuple[int, ...],
    cuts: tuple[ShapeTemplate, ...],
    skip: set[int],
    keep_only: set[int] | None,
    tensors: Mapping[int, TensorSpec],
    m: Machine,
    is_in: bool,
    op_name: str,
) -> tuple[ExternalBridge, ...] | None:
    seen: set[tuple[int, ShapeKey]] = set()
    out: list[ExternalBridge] = []
    for p, vid in enumerate(vids):
        if p >= len(cuts) or vid in skip or (keep_only is not None and vid not in keep_only):
            continue
        tpl = cuts[p]
        if (k := (vid, tpl.canonical_key())) in seen:
            continue
        seen.add(k)
        ts = tensors.get(vid)
        ext = external_input_template(ts, tpl) if is_in else external_template(ts)
        src, dst = (ext, tpl) if is_in else (tpl, ext)
        pfx = "ext_in" if is_in else "ext_out"
        if (opt := price_bridge(src, dst, m, name=f"{pfx}:{op_name}:{vid}")) is None:
            return None
        if opt.steps:
            out.append(ExternalBridge(p, vid, opt))
    return tuple(out)


def dedup_external_input_bridges(
    op: Op,
    in_cuts: tuple[ShapeTemplate, ...],
    internal: set[int],
    tensors: Mapping[int, TensorSpec],
    m: Machine,
) -> tuple[ExternalBridge, ...] | None:
    return dedup_bridges(op.inputs, in_cuts, internal, None, tensors, m, True, op.name)


def dedup_external_output_bridges(
    op: Op,
    out_cuts: tuple[ShapeTemplate, ...],
    ext_outs: Iterable[int],
    tensors: Mapping[int, TensorSpec],
    m: Machine,
) -> tuple[ExternalBridge, ...] | None:
    return dedup_bridges(op.outputs, out_cuts, set(), set(ext_outs), tensors, m, False, op.name)
