"""Internal seq-ssa/1 snapshot loader and logical contraction shape inference.

Compiler ``--dump-visa`` JSON (``ir.visa``) is the primary frontend; ``seq-ssa/1``
serves as the internal serialized snapshot format for round-trip persistence.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from ..machine.spec import format_pydantic_error
from . import program as pr
from .schemas import SsaDocIn

TENSOR_TY_RE = re.compile(r"^(Hbm|Dm)?Tensor<\s*([A-Za-z0-9_]+)\s*,\s*\[([^\]]*)\]\s*>$")
PROJ_HINTS = tuple("proj matmul gemm expand wo_ qkv down up routed shared head dense".split())
ROLE_HINTS: tuple[tuple[pr.OpRole, tuple[str, ...]], ...] = (
    (pr.OpRole.PCIE, ("pcie", "allreduce", "all_reduce", "reduce_scatter")),
    (pr.OpRole.NORM, ("norm",)),
    (pr.OpRole.WY, ("gdn_rec", "wy_", "recurrence")),
    (pr.OpRole.ATTEND, ("attend", "attn_core", "indexer", "c4_backs", "c4_index")),
    (pr.OpRole.QUANT, ("quant",)),
    (pr.OpRole.ACT, ("silu", "gelu", "act")),
    (pr.OpRole.ADD, ("inject", "post_attn", "post_moe", "residual", "add")),
    (pr.OpRole.GATHER, ("embed", "gather", "route_pack")),
    (pr.OpRole.PROJ, PROJ_HINTS),
)


@dataclass(frozen=True, slots=True)
class ParsedTensorType:
    space: pr.Space
    dtype: str
    axes: pr.FrozenMapping[str, int]
    nbytes: int


def parse_space(raw: str | None) -> pr.Space:
    up = (raw or "HBM").upper()
    if up in ("DM", "SRAM", "SPM"):
        return pr.Space.DM
    return pr.Space(up) if up in ("TRF", "VRF") else pr.Space.HBM


def infer_role(raw: str | None, name: str) -> pr.OpRole:
    if raw:
        try:
            return pr.OpRole(raw.lower())
        except ValueError:
            pass
    low = name.lower()
    return next((r for r, ks in ROLE_HINTS if any(k in low for k in ks)), pr.OpRole.VE)


def parse_tensor_type(raw: str) -> ParsedTensorType:
    if not (m := TENSOR_TY_RE.match(raw.strip())):
        return ParsedTensorType(pr.Space.HBM, "bf16", pr.FrozenMapping(), 0)
    sp, dt = pr.Space.DM if m.group(1) == "Dm" else pr.Space.HBM, m.group(2).lower()
    parts = [p.strip() for p in m.group(3).split(",") if p.strip()]
    axes, elems = {}, 1
    for i, tok in enumerate(parts):
        val = int(tok) if tok.isdigit() else 1
        key = (
            "Rows"
            if i == 0 and len(parts) >= 2 and tok.isdigit()
            else (f"D{i}" if tok.isdigit() else tok)
        )
        axes[key], elems = val, elems * val
    nb = max(1, math.ceil(elems * pr.dtype_bytes(dt))) if axes else 0
    return ParsedTensorType(sp, dt, pr.FrozenMapping(axes), nb)


def parse_cshape(
    raw: Any, dt: str = "bf16", f8: bool = False, f4: bool = False
) -> pr.ContractionShape | None:
    if isinstance(raw, pr.ContractionShape):
        return raw
    if not isinstance(raw, Mapping) or not all(k in raw for k in ("m", "k", "n")):
        return None
    i8, i4 = bool(raw.get("fp8", f8)), bool(raw.get("fp4", f4))
    i32 = bool(raw.get("fp32", pr.dtype_bytes(dt) == 4.0 and not (i8 or i4)))
    dims = (int(raw["m"]), int(raw["k"]), int(raw["n"]), int(raw.get("groups", 1)))
    return pr.ContractionShape(*dims, i8, i4, i32, bool(raw.get("sharded", True)))


def infer_contraction_shape(
    role: pr.OpRole,
    ins: Sequence[int],
    outs: Sequence[int],
    ts: Mapping[int, pr.TensorSpec],
    attrs: Mapping[str, Any] | None = None,
) -> pr.ContractionShape | None:
    if role != pr.OpRole.PROJ:
        return None
    o = ts.get(outs[0]) if outs else None
    a, w = (ts.get(ins[0]) if ins else None), (ts.get(ins[1]) if len(ins) > 1 else None)
    wdt = w.dtype if w else (o.dtype if o else "bf16")
    wf8 = bool((o and o.fp8) or (w and w.fp8) or pr.dtype_bytes(wdt) == 1.0)
    wf4 = bool((o and o.fp4) or (w and w.fp4) or pr.dtype_bytes(wdt) == 0.5)
    if attrs:
        for cand in (
            attrs.get("shape"),
            attrs.get("contraction"),
            attrs.get("contraction_shape"),
            attrs,
        ):
            if (found := parse_cshape(cand, wdt, wf8, wf4)) is not None:
                return found
    if o and o.contraction is not None:
        c = o.contraction
        f8, f4 = c.fp8 or wf8, c.fp4 or wf4
        return pr.ContractionShape(
            c.m, c.k, c.n, c.groups, f8, f4, c.fp32 and not (f8 or f4), c.sharded
        )
    if not a or not o or not a.axes or not o.axes:
        return None
    iv, ov = list(a.axes.values()), list(o.axes.values())
    k = max(1, math.prod(iv[1:]) if len(iv) > 1 else iv[0])
    n = max(1, math.prod(ov[1:]) if len(ov) > 1 else ov[0])
    return pr.ContractionShape(
        max(1, iv[0]), k, n, 1, wf8, wf4, pr.dtype_bytes(wdt) == 4.0 and not (wf8 or wf4)
    )


def ints_of(seq: Any) -> tuple[int, ...]:
    return tuple(int(x) for x in (seq or ()))


def parse_ssa_nodes(
    raw: Sequence[Mapping[str, Any]], ts: dict[int, pr.TensorSpec], counts: Mapping[str, int]
) -> tuple[pr.Node, ...]:
    out: list[pr.Node] = []
    for i, n in enumerate(raw):
        kind = str(n.get("kind", "op"))
        if kind == "op":
            ins, outs, ty_o = (
                ints_of(n.get("inputs")),
                ints_of(n.get("outputs")),
                n.get("ty_out", ()),
            )
            for oi, vid in enumerate(outs):
                if vid not in ts and oi < len(ty_o):
                    pt = parse_tensor_type(str(ty_o[oi]))
                    ts[vid] = pr.TensorSpec(vid, f"v{vid}", pt.space, pt.dtype, pt.axes, pt.nbytes)
            nm = str(n.get("module_path") or n.get("op") or f"op_{i}")
            ot = str(n.get("op") or n.get("module_path") or f"op_{i}")
            r = infer_role(n.get("role"), f"{nm} {ot}")
            raw_a = n.get("attrs")
            attrs = pr.FrozenMapping(raw_a) if isinstance(raw_a, Mapping) else pr.FrozenMapping()
            sh = parse_cshape(n.get("shape")) or infer_contraction_shape(r, ins, outs, ts, attrs)
            out.append(pr.Op(nm, ot, r, ins, outs, bool(n.get("effectful", False)), sh, attrs))
        elif kind in ("each", "fold"):
            rc = n.get("count", 1)
            cnt = int(counts[rc]) if isinstance(rc, str) and rc in counts else int(rc)
            body = parse_ssa_nodes(list(n.get("body", ())), ts, counts)
            nm, ax = str(n.get("name") or n.get("axis") or f"fold_{i}"), str(n.get("axis", "Layer"))
            vs = (
                ints_of(n.get("init")),
                ints_of(n.get("carry_in")),
                ints_of(n.get("carry_out")),
                ints_of(n.get("outputs")),
            )
            out.append(
                pr.Fold(
                    nm,
                    ax,
                    cnt,
                    *vs,
                    body,
                    int(n.get("max_back_edge_pages", 0)),
                    bool(n.get("dynamic_bound", False)),
                )
            )
        elif kind == "branch":
            arms = tuple(
                pr.BranchArm(
                    str(a.get("name", f"arm_{j}")),
                    parse_ssa_nodes(list(a.get("body", ())), ts, counts),
                    ints_of(a.get("outputs")),
                    bool(a.get("active", True)),
                )
                for j, a in enumerate(n.get("arms", ()))
            )
            out.append(
                pr.Branch(
                    str(n.get("name", f"branch_{i}")),
                    arms,
                    ints_of(n.get("outputs")),
                    n.get("active_arm"),
                    pr.FrozenMapping(n.get("attrs"))
                    if isinstance(n.get("attrs"), dict)
                    else pr.FrozenMapping(),
                )
            )
        elif kind == "window":
            p = parse_ssa_nodes(list(n.get("prologue", ())), ts, counts)
            b = parse_ssa_nodes(list(n.get("body", ())), ts, counts)
            e = parse_ssa_nodes(list(n.get("epilogue", ())), ts, counts)
            out.append(
                pr.Window(
                    str(n.get("name", f"window_{i}")),
                    int(n.get("depth", 2)),
                    p,
                    b,
                    e,
                    ints_of(n.get("outputs")),
                )
            )
        else:
            raise pr.SsaError(f"unsupported seq-ssa/1 node kind: {kind}")
    return tuple(out)


def load_ssa_json(data: Mapping[str, Any]) -> pr.Program:
    try:
        doc = SsaDocIn.model_validate(data)
    except ValidationError as exc:
        raise pr.SsaError(f"invalid seq-ssa/1 document: {format_pydantic_error(exc)}") from exc
    ts: dict[int, pr.TensorSpec] = {}
    for vid_s, sp in doc.tensor_specs.items():
        vid, dt = int(vid_s), sp.dtype.lower()
        ax = pr.FrozenMapping(sp.axes)
        nbytes = (
            sp.bytes
            if sp.bytes is not None
            else (
                max(1, math.ceil(math.prod(max(1, v) for v in ax.values()) * pr.dtype_bytes(dt)))
                if ax
                else 0
            )
        )
        ts[vid] = pr.TensorSpec(
            vid,
            sp.name or f"t{vid}",
            parse_space(sp.space),
            dt,
            ax,
            nbytes,
            sp.weight_bytes,
            parse_cshape(sp.contraction, dt, sp.fp8, sp.fp4),
            sp.macs,
            sp.restore_elems,
            sp.fp8,
            sp.fp4,
            sp.comm_chips,
            sp.sharded,
        )
    ins: list[int] = []
    for item in doc.inputs:
        ins.append(item.id)
        if item.id not in ts:
            pt = parse_tensor_type(item.ty)
            ts[item.id] = pr.TensorSpec(
                item.id, item.name or f"in{item.id}", pt.space, pt.dtype, pt.axes, pt.nbytes
            )
    nodes = parse_ssa_nodes(doc.nodes, ts, doc.counts)
    inferred = max((max(t.comm_chips or 1, t.axes.get("Chip", 1)) for t in ts.values()), default=1)
    chips = max(1, doc.chips_hint) if doc.chips_hint is not None else inferred
    return pr.Program(
        doc.name,
        tuple(ins),
        tuple(doc.outputs),
        nodes,
        pr.FrozenMapping(ts),
        pr.FrozenMapping(doc.counts),
        chips_hint=chips,
    )
