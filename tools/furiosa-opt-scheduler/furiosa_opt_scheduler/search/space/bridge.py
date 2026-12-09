"""External bridge deduplication and default bridge pricing backed by translayout."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import NamedTuple

from ...ir.program import Op, ShapeKey, ShapeTemplate, Space, TensorSpec
from ...machine.spec import Machine
from .translayout import (
    TranslayoutOption,
    classify_fetch_topology as classify_fetch_topology,
    resolve as price_bridge,
    tensor_sram_pages as tensor_sram_pages,
)

BridgeCost = TranslayoutOption


class ExternalBridge(NamedTuple):
    port: int
    vid: int
    option: TranslayoutOption


def external_template(ts: TensorSpec | None) -> ShapeTemplate:
    if ts is None:
        return ShapeTemplate(Space.HBM, "bf16", (), (), 512, 256)
    dims = tuple(ts.axes.items())
    return ShapeTemplate(ts.space, ts.dtype, dims, (), 512, 256, False, ts.nbytes or None)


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
        ext = external_template(tensors.get(vid))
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
