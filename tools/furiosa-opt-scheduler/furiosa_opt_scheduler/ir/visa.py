"""Compiler --dump-visa JSON parser, seq-ssa/1 serializer, and unified Program loader."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import program as pr
from .ssa import infer_contraction_shape, load_ssa_json, parse_space

__all__ = ["dump_ssa_json", "load_program", "load_ssa_json", "load_visa_json"]


def collect_visa_dims(node: Any, out: dict[str, int]) -> None:
    if not isinstance(node, Mapping):
        return
    if "Symbol" in node:
        s = node["Symbol"]
        out[str(s.get("symbol", f"D{len(out)}"))] = int(s.get("size", 1))
    elif "Pair" in node:
        collect_visa_dims(node["Pair"].get("left"), out)
        collect_visa_dims(node["Pair"].get("right"), out)
    elif "Split" in node:
        collect_visa_dims(node["Split"].get("inner"), out)


def load_visa_json(data: Mapping[str, Any]) -> pr.Program:
    funcs = data.get("functions")
    if not isinstance(funcs, Mapping) or not funcs:
        raise pr.SsaError("expected non-empty 'functions' object in --dump-visa JSON")
    fn_name, fn = next(iter(funcs.items()))
    ts: dict[int, pr.TensorSpec] = {}
    ins: list[int] = []

    def add_decl(decl: Mapping[str, Any], name: str, vid: int) -> None:
        ax: dict[str, int] = {}
        for mv in (decl.get("shape", {}).get("mappings") or {}).values():
            collect_visa_dims(mv, ax)
        dt = str(decl.get("element_type", "bf16")).lower()
        nb = max(1, math.ceil(math.prod(ax.values()) * pr.dtype_bytes(dt))) if ax else 0
        sp = parse_space(decl.get("shape", {}).get("region"))
        ts[vid] = pr.TensorSpec(vid, name, sp, dt, pr.FrozenMapping(ax), nb)

    for p in fn.get("params", ()):
        t_obj = p.get("Tensor") or {}
        if "decl" in t_obj:
            vid = int(t_obj["decl"]["var"])
            ins.append(vid)
            add_decl(t_obj["decl"], str((t_obj.get("metadata") or {}).get("name", f"p{vid}")), vid)

    ops, nxt = [], max(ts, default=0) + 1
    for idx, stmt in enumerate(fn.get("body", ())):
        k = stmt.get("kind") or {}
        if "Decl" in k:
            vid = int(k["Decl"].get("var", nxt))
            nxt = max(nxt, vid + 1)
            add_decl(k["Decl"], f"v{vid}", vid)
        elif "TensorOp" in k:
            on, pay = next(iter(k["TensorOp"].items()))
            r = (
                pr.OpRole.PROJ
                if on == "Tu"
                else (pr.OpRole.GATHER if on == "Dma" else pr.OpRole.VE)
            )
            iv = tuple(int(v) for v in (pay.get("inputs") or ()) if isinstance(v, int))
            iv = iv or (tuple(ins[:2]) if r == pr.OpRole.PROJ else tuple(ins[:1]))
            ov = tuple(int(v) for v in (pay.get("outputs") or ()) if isinstance(v, int))
            if not ov:
                ref = ts.get(iv[0]) if iv else None
                rax = ref.axes if ref else pr.FrozenMapping({"Rows": 64, "N": 64})
                dt_o, nb_o = (ref.dtype if ref else "bf16"), (ref.nbytes if ref else 8192)
                ts[nxt] = pr.TensorSpec(nxt, f"v{nxt}", pr.Space.DM, dt_o, rax, nb_o)
                ov, nxt = (nxt,), nxt + 1
            sh = infer_contraction_shape(r, iv, ov, ts)
            ops.append(pr.Op(f"{fn_name}.{on.lower()}_{idx}", on.lower(), r, iv, ov, False, sh))
    outs = ops[-1].outputs if ops else tuple(ins[-1:])
    return pr.Program(
        fn_name, tuple(ins), outs, tuple(ops), pr.FrozenMapping(ts), source_kind="visa"
    )


def serialize_node(n: pr.Node) -> dict[str, Any]:
    if isinstance(n, pr.Op):
        d: dict[str, Any] = dict(
            kind="op",
            op=n.op_type,
            module_path=n.name,
            inputs=list(n.inputs),
            outputs=list(n.outputs),
            role=str(n.role),
        )
        if n.attrs:
            d["attrs"] = n.attrs.to_dict()
        return d
    if isinstance(n, pr.Fold):
        return dict(
            kind="each",
            name=n.name,
            axis=n.axis,
            count=n.count,
            init=list(n.init),
            carry_in=list(n.carry_in),
            carry_out=list(n.carry_out),
            outputs=list(n.outputs),
            body=[serialize_node(x) for x in n.body],
        )
    if isinstance(n, pr.Branch):
        arms = [
            dict(
                name=a.name,
                active=a.active,
                outputs=list(a.outputs),
                body=[serialize_node(x) for x in a.body],
            )
            for a in n.arms
        ]
        return dict(
            kind="branch", name=n.name, outputs=list(n.outputs), active_arm=n.active_arm, arms=arms
        )
    return dict(
        kind="window",
        name=n.name,
        depth=n.depth,
        outputs=list(n.outputs),
        prologue=[serialize_node(x) for x in n.prologue],
        body=[serialize_node(x) for x in n.body],
        epilogue=[serialize_node(x) for x in n.epilogue],
    )


def dump_ssa_json(program: pr.Program) -> dict[str, Any]:
    specs = {
        str(v): dict(space=str(t.space), dtype=t.dtype, axes=t.axes.to_dict(), bytes=t.nbytes)
        for v, t in program.tensors.items()
    }
    ins = [dict(id=v, name=program.tensors[v].name) for v in program.inputs if v in program.tensors]
    return dict(
        schema="seq-ssa/1",
        name=program.name,
        counts=program.counts.to_dict(),
        inputs=ins,
        outputs=list(program.outputs),
        nodes=[serialize_node(n) for n in program.nodes],
        tensor_specs=specs,
    )


def load_program(path_or_data: str | Path | Mapping[str, Any]) -> pr.Program:
    raw: Any = (
        json.loads(Path(path_or_data).read_text(encoding="utf-8"))
        if isinstance(path_or_data, (str, Path))
        else path_or_data
    )
    if not isinstance(raw, Mapping):
        raise pr.SsaError("program JSON must be an object")
    if raw.get("schema") == "seq-ssa/1":
        return load_ssa_json(raw)
    if "functions" in raw:
        return load_visa_json(raw)
    raise pr.SsaError(f"unrecognized program schema: {raw.get('schema')!r}")
