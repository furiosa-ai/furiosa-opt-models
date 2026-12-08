"""seq-ssa/1 JSON loader and serializer."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from . import program as pr
from .program import (
    ContractionShape,
    FrozenMapping,
    Node,
    Op,
    OpRole,
    Program,
    Space,
    SsaError,
    TensorSpec,
    dtype_bytes,
)

_TY_RE = re.compile(r"^(Hbm|Dm)?Tensor<\s*([A-Za-z0-9_]+)\s*,\s*\[([^\]]*)\]\s*>$")
_HINTS: tuple[tuple[OpRole, tuple[str, ...]], ...] = (
    (OpRole.PCIE, ("pcie", "allreduce", "all_reduce", "reduce_scatter")),
    (OpRole.NORM, ("norm",)),
    (OpRole.WY, ("gdn_rec", "wy_", "recurrence")),
    (OpRole.ATTEND, ("attend", "attn_core", "indexer", "c4_backs", "c4_index")),
    (OpRole.QUANT, ("quant",)),
    (OpRole.ACT, ("silu", "gelu", "act")),
    (OpRole.ADD, ("inject", "post_attn", "post_moe", "residual", "add")),
    (OpRole.GATHER, ("embed", "gather", "route_pack")),
    (
        OpRole.PROJ,
        (
            "proj",
            "matmul",
            "gemm",
            "expand",
            "wo_",
            "qkv",
            "down",
            "up",
            "routed",
            "shared",
            "head",
            "dense",
        ),
    ),
)


def parse_space(raw: str | None) -> Space:
    up = (raw or "HBM").upper()
    if up in ("DM", "SRAM", "SPM"):
        return Space.DM
    return Space(up) if up in ("TRF", "VRF") else Space.HBM


def infer_role(raw: str | None, name: str) -> OpRole:
    if raw:
        try:
            return OpRole(raw.lower())
        except ValueError:
            pass
    low = name.lower()
    return next((r for r, ks in _HINTS if any(k in low for k in ks)), OpRole.VE)


def _parse_ty(ty: str) -> tuple[Space, str, dict[str, int], int]:
    m = _TY_RE.match(ty.strip())
    if not m:
        return Space.HBM, "bf16", {}, 0
    sp, dt = Space.DM if m.group(1) == "Dm" else Space.HBM, m.group(2).lower()
    parts = [p.strip() for p in m.group(3).split(",") if p.strip()]
    axes, elems = {}, 1
    for i, tok in enumerate(parts):
        val = int(tok) if tok.isdigit() else 1
        k = (
            "Rows"
            if (i == 0 and len(parts) >= 2 and tok.isdigit())
            else (f"D{i}" if tok.isdigit() else tok)
        )
        axes[k], elems = val, elems * val
    return sp, dt, axes, max(1, math.ceil(elems * dtype_bytes(dt))) if axes else 0


def _cshape(
    raw: Any, dt: str = "bf16", f8: bool = False, f4: bool = False
) -> ContractionShape | None:
    if not isinstance(raw, Mapping):
        return None
    i8, i4 = bool(raw.get("fp8", f8)), bool(raw.get("fp4", f4))
    i32 = bool(raw.get("fp32", dtype_bytes(dt) == 4.0 and not (i8 or i4)))
    g, sh = int(raw.get("groups", 1)), bool(raw.get("sharded", True))
    return ContractionShape(int(raw["m"]), int(raw["k"]), int(raw["n"]), g, i8, i4, i32, sh)


def infer_contraction_shape(
    role: OpRole, ins: tuple[int, ...], outs: tuple[int, ...], ts: Mapping[int, TensorSpec]
) -> ContractionShape | None:
    if role != OpRole.PROJ or not outs:
        return None
    o = ts.get(outs[0])
    a, w = (ts.get(ins[0]) if ins else None), (ts.get(ins[1]) if len(ins) > 1 else None)
    wdt = w.dtype if w else (o.dtype if o else "bf16")
    w_f8 = bool((o and o.fp8) or (w and w.fp8) or dtype_bytes(wdt) == 1.0)
    w_f4 = bool((o and o.fp4) or (w and w.fp4) or dtype_bytes(wdt) == 0.5)
    if o and o.contraction is not None:
        c = o.contraction
        f8, f4 = (c.fp8 or w_f8), (c.fp4 or w_f4)
        f32 = c.fp32 and not (f8 or f4)
        return ContractionShape(c.m, c.k, c.n, c.groups, f8, f4, f32, c.sharded)
    if not a or not o or not a.axes or not o.axes:
        return None
    iv, ov = list(a.axes.values()), list(o.axes.values())
    k = max(1, math.prod(iv[1:]) if len(iv) > 1 else iv[0])
    n = max(1, math.prod(ov[1:]) if len(ov) > 1 else ov[0])
    f32 = dtype_bytes(wdt) == 4.0 and not (w_f8 or w_f4)
    return ContractionShape(max(1, iv[0]), k, n, 1, w_f8, w_f4, f32)


def _ints(seq: Any) -> tuple[int, ...]:
    return tuple(int(x) for x in (seq or ()))


def _parse_nodes(
    raw: list[Mapping[str, Any]], ts: dict[int, TensorSpec], counts: Mapping[str, int]
) -> tuple[Node, ...]:
    out: list[Node] = []
    for i, n in enumerate(raw):
        kind = str(n.get("kind", "op"))
        if kind == "op":
            ins, outs, ty_o = _ints(n.get("inputs")), _ints(n.get("outputs")), n.get("ty_out", ())
            for oi, vid in enumerate(outs):
                if vid not in ts and oi < len(ty_o):
                    sp, dt, ax, nb = _parse_ty(str(ty_o[oi]))
                    ts[vid] = TensorSpec(vid, f"v{vid}", sp, dt, FrozenMapping(ax), nb)
            nm = str(n.get("module_path") or n.get("op") or f"op_{i}")
            ot = str(n.get("op") or nm)
            r = infer_role(n.get("role"), f"{nm} {ot}")
            sh = _cshape(n.get("shape")) or infer_contraction_shape(r, ins, outs, ts)
            out.append(Op(nm, ot, r, ins, outs, bool(n.get("effectful", False)), sh))
        elif kind in ("each", "fold"):
            rc = n.get("count", 1)
            cnt = int(counts[rc]) if isinstance(rc, str) and rc in counts else int(rc)
            nm = str(n.get("name") or n.get("axis") or f"fold_{i}")
            body = _parse_nodes(list(n.get("body", ())), ts, counts)
            ci, co = _ints(n.get("carry_in")), _ints(n.get("carry_out"))
            init, outs = _ints(n.get("init")), _ints(n.get("outputs"))
            mbp = int(n.get("max_back_edge_pages", 0))
            out.append(pr.Fold(nm, str(n.get("axis", "Layer")), cnt, init, ci, co, outs, body, mbp))
        elif kind == "branch":
            arms = tuple(
                pr.BranchArm(
                    str(a.get("name", f"arm_{j}")),
                    _parse_nodes(list(a.get("body", ())), ts, counts),
                    _ints(a.get("outputs")),
                    bool(a.get("active", True)),
                )
                for j, a in enumerate(n.get("arms", ()))
            )
            nm = str(n.get("name", f"branch_{i}"))
            out.append(pr.Branch(nm, arms, _ints(n.get("outputs")), n.get("active_arm")))
        elif kind == "window":
            p = _parse_nodes(list(n.get("prologue", ())), ts, counts)
            b = _parse_nodes(list(n.get("body", ())), ts, counts)
            e = _parse_nodes(list(n.get("epilogue", ())), ts, counts)
            nm = str(n.get("name", f"window_{i}"))
            out.append(pr.Window(nm, int(n.get("depth", 2)), p, b, e, _ints(n.get("outputs"))))
        else:
            raise SsaError(f"unsupported seq-ssa/1 node kind: {kind}")
    return tuple(out)


def load_ssa_json(data: Mapping[str, Any]) -> Program:
    if data.get("schema") != "seq-ssa/1":
        raise SsaError(f"expected schema 'seq-ssa/1', got {data.get('schema')!r}")
    counts = {str(k): int(v) for k, v in data.get("counts", {}).items()}
    ts: dict[int, TensorSpec] = {}
    for vid_s, sp in data.get("tensor_specs", {}).items():
        vid, dt = int(vid_s), str(sp.get("dtype", "bf16")).lower()
        ax = FrozenMapping({str(k): int(v) for k, v in sp.get("axes", {}).items()})
        f8, f4 = bool(sp.get("fp8", False)), bool(sp.get("fp4", False))
        cc = int(sp["comm_chips"]) if sp.get("comm_chips") is not None else None
        sh = bool(sp["sharded"]) if sp.get("sharded") is not None else None
        cs = _cshape(sp.get("contraction"), dt, f8, f4)
        ts[vid] = TensorSpec(
            vid,
            str(sp.get("name", f"t{vid}")),
            parse_space(sp.get("space")),
            dt,
            ax,
            int(sp.get("bytes", 0)),
            int(sp.get("weight_bytes", 0)),
            cs,
            int(sp.get("macs", 0)),
            int(sp.get("restore_elems", 0)),
            f8,
            f4,
            cc,
            sh,
        )
    ins: list[int] = []
    for item in data.get("inputs", ()):
        vid = int(item["id"])
        ins.append(vid)
        if vid not in ts:
            sp_v, dt, ax, nb = _parse_ty(str(item.get("ty", "")))
            ts[vid] = TensorSpec(
                vid, str(item.get("name", f"in{vid}")), sp_v, dt, FrozenMapping(ax), nb
            )
    nodes = _parse_nodes(list(data.get("nodes", ())), ts, counts)
    return Program(
        str(data.get("name", "program")),
        tuple(ins),
        _ints(data.get("outputs")),
        nodes,
        FrozenMapping(ts),
        FrozenMapping(counts),
    )
