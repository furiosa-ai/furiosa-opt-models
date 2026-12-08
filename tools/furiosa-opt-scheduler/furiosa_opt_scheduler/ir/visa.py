"""Compiler --dump-visa JSON parser, seq-ssa/1 serializer, and unified Program loader."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import program as pr
from .program import (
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
from .ssa import infer_contraction_shape, load_ssa_json, parse_space

__all__ = ["dump_ssa_json", "load_program", "load_ssa_json", "load_visa_json"]


def _visa_dims(node: Any, out: dict[str, int]) -> None:
    if not isinstance(node, Mapping):
        return
    if "Symbol" in node:
        s = node["Symbol"]
        out[str(s.get("symbol", f"D{len(out)}"))] = int(s.get("size", 1))
    elif "Pair" in node:
        _visa_dims(node["Pair"].get("left"), out)
        _visa_dims(node["Pair"].get("right"), out)
    elif "Split" in node:
        _visa_dims(node["Split"].get("inner"), out)


def load_visa_json(data: Mapping[str, Any]) -> Program:
    funcs = data.get("functions")
    if not isinstance(funcs, Mapping) or not funcs:
        raise SsaError("expected non-empty 'functions' object in --dump-visa JSON")
    fn_name, fn = next(iter(funcs.items()))
    ts: dict[int, TensorSpec] = {}
    ins: list[int] = []

    def _add(decl: Mapping[str, Any], name: str, vid: int) -> None:
        ax: dict[str, int] = {}
        for mv in (decl.get("shape", {}).get("mappings") or {}).values():
            _visa_dims(mv, ax)
        dt = str(decl.get("element_type", "bf16")).lower()
        nb = max(1, math.ceil(math.prod(ax.values()) * dtype_bytes(dt))) if ax else 0
        sp = parse_space(decl.get("shape", {}).get("region"))
        ts[vid] = TensorSpec(vid, name, sp, dt, FrozenMapping(ax), nb)

    for p in fn.get("params", ()):
        t_obj = p.get("Tensor") or {}
        if "decl" in t_obj:
            vid = int(t_obj["decl"]["var"])
            ins.append(vid)
            nm = str((t_obj.get("metadata") or {}).get("name", f"p{vid}"))
            _add(t_obj["decl"], nm, vid)

    ops: list[Op] = []
    nxt = max(ts, default=0) + 1
    for idx, stmt in enumerate(fn.get("body", ())):
        k = stmt.get("kind") or {}
        if "Decl" in k:
            vid = int(k["Decl"].get("var", nxt))
            nxt = max(nxt, vid + 1)
            _add(k["Decl"], f"v{vid}", vid)
        elif "TensorOp" in k:
            on, pay = next(iter(k["TensorOp"].items()))
            r = OpRole.PROJ if on == "Tu" else (OpRole.GATHER if on == "Dma" else OpRole.VE)
            iv = tuple(int(v) for v in (pay.get("inputs") or ()) if isinstance(v, int))
            iv = iv or (tuple(ins[:2]) if r == OpRole.PROJ else tuple(ins[:1]))
            ov = tuple(int(v) for v in (pay.get("outputs") or ()) if isinstance(v, int))
            if not ov:
                ov, ref = (nxt,), ts.get(iv[0]) if iv else None
                rax = ref.axes if ref else FrozenMapping({"Rows": 64, "N": 64})
                nb = ref.nbytes if ref else 8192
                ts[nxt] = TensorSpec(
                    nxt, f"v{nxt}", Space.DM, ref.dtype if ref else "bf16", rax, nb
                )
                nxt += 1
            sh = infer_contraction_shape(r, iv, ov, ts)
            ops.append(Op(f"{fn_name}.{on.lower()}_{idx}", on.lower(), r, iv, ov, False, sh))
    outs = ops[-1].outputs if ops else tuple(ins[-1:])
    return Program(fn_name, tuple(ins), outs, tuple(ops), FrozenMapping(ts), source_kind="visa")


def _node_dict(n: Node) -> dict[str, Any]:
    if isinstance(n, Op):
        return {
            "kind": "op",
            "op": n.op_type,
            "module_path": n.name,
            "inputs": list(n.inputs),
            "outputs": list(n.outputs),
            "role": str(n.role),
        }
    if isinstance(n, pr.Fold):
        d: dict[str, Any] = {"kind": "each", "name": n.name, "axis": n.axis, "count": n.count}
        for k, v in (
            ("init", n.init),
            ("carry_in", n.carry_in),
            ("carry_out", n.carry_out),
            ("outputs", n.outputs),
        ):
            d[k] = list(v)
        d["body"] = [_node_dict(x) for x in n.body]
        return d
    if isinstance(n, pr.Branch):
        arms = [
            {
                "name": a.name,
                "active": a.active,
                "outputs": list(a.outputs),
                "body": [_node_dict(x) for x in a.body],
            }
            for a in n.arms
        ]
        return {
            "kind": "branch",
            "name": n.name,
            "outputs": list(n.outputs),
            "active_arm": n.active_arm,
            "arms": arms,
        }
    return {
        "kind": "window",
        "name": n.name,
        "depth": n.depth,
        "outputs": list(n.outputs),
        "prologue": [_node_dict(x) for x in n.prologue],
        "body": [_node_dict(x) for x in n.body],
        "epilogue": [_node_dict(x) for x in n.epilogue],
    }


def dump_ssa_json(program: Program) -> dict[str, Any]:
    specs = {
        str(v): {
            "space": str(t.space),
            "dtype": t.dtype,
            "axes": t.axes.to_dict(),
            "bytes": t.nbytes,
        }
        for v, t in program.tensors.items()
    }
    ins = [
        {"id": v, "name": program.tensors[v].name} for v in program.inputs if v in program.tensors
    ]
    return {
        "schema": "seq-ssa/1",
        "name": program.name,
        "counts": program.counts.to_dict(),
        "inputs": ins,
        "outputs": list(program.outputs),
        "nodes": [_node_dict(n) for n in program.nodes],
        "tensor_specs": specs,
    }


def load_program(path_or_data: str | Path | Mapping[str, Any]) -> Program:
    is_p = isinstance(path_or_data, (str, Path))
    raw: Any = json.loads(Path(path_or_data).read_text(encoding="utf-8")) if is_p else path_or_data
    if not isinstance(raw, Mapping):
        raise SsaError("program JSON must be an object")
    if raw.get("schema") == "seq-ssa/1":
        return load_ssa_json(raw)
    if "functions" in raw:
        return load_visa_json(raw)
    raise SsaError(f"unrecognized program schema: {raw.get('schema')!r}")
