"""Pure lossless vISA-to-vISA schedule transforms over npu-visa-syntax Program JSON."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .program import SsaError
from .visa_scalar import parse_loop_hint, require_int as as_id

__all__ = ["apply_loop_hints", "apply_op_order", "transform_visa_program"]

BARRIERS = frozenset({"Branch", "For", "PerCluster", "Panic", "Return"})
IN_RES = frozenset({"StoTrf", "TensorDmaDramChipShuffle", "LowLevelReshape", "LowLevelSlice"})
IN_OUT = frozenset({"Dma", "StoVrf", "TensorDmaSramRedistribute"})
OUT_OPS = IN_OUT | {"Tu", "DmaGather", "SpmWrite", "Memset"}
PHI_SPECS = (("tensor_phis", "lhs", "rhs1", "rhs2"), ("loop_carried", "result", "initial", "next"))
LOOP_BLOCKS = {
    "For": ("for", (("inner", ""),)),
    "PerCluster": ("per_cluster", (("inner", ""),)),
    "Branch": ("branch", (("then_branch", "then"), ("else_branch", "else"))),
}


@dataclass(frozen=True, slots=True)
class StmtEffects:
    reads: frozenset[str]
    writes: frozenset[str]
    barrier: str | None = None


def tag_map(obj: Any, label: str) -> list[Any]:
    if isinstance(obj, Mapping) and len(obj) == 1:
        tag, pay = next(iter(obj.items()))
        if isinstance(pay, Mapping):
            return [tag, pay]
    raise SsaError(f"malformed {label}: {obj!r}")


def collect_scalars(expr: Any, out: set[str]) -> None:
    if isinstance(expr, Mapping) and "Var" in expr:
        out.add(f"ScalarVar({as_id(expr['Var'], 'Var')})")
    elif isinstance(expr, Mapping) and "Const" not in expr:
        for v in expr.values():
            collect_scalars(v, out)
    elif isinstance(expr, (list, tuple)):
        for item in expr:
            collect_scalars(item, out)


def extract_stmt(stmt: Any, aliases: dict[int, set[int]]) -> StmtEffects:
    tag, pay = tag_map(stmt.get("kind") if isinstance(stmt, Mapping) else None, "StatementKind")
    reads, writes = set[str](), set[str]()

    def read_t(v: int) -> None:
        reads.update(f"TensorVar({x})" for x in {v, *aliases.get(v, {v})})

    def write_root(res: int, tgt: int) -> None:
        read_t(tgt)
        aliases[res] = set(aliases.get(tgt, {tgt}))
        writes.update(f"TensorVar({x})" for x in {res, tgt, *aliases[res]})

    if tag == "TensorOp":
        op, p = tag_map(pay, "TensorOp")
        if op in IN_OUT or op in IN_RES:
            read_t(as_id(p.get("input"), f"{op}.input"))
            if op in IN_RES:
                writes.add(f"TensorVar({as_id(p.get('result'), f'{op}.result')})")
        elif op == "Tu":
            if not isinstance(ins := p.get("inputs"), Mapping):
                raise SsaError(f"malformed Tu.inputs: {ins!r}")
            read_t(as_id(ins.get("sram_input"), "Tu.sram_input"))
            vrf = ins.get("vrf_inputs") or ()
            for v in (ins.get("interleaved_input"), ins.get("trf_input"), *vrf):
                if v is not None:
                    read_t(as_id(v, "Tu.inputs"))
        elif op in ("DmaScatter", "DmaGather"):
            ks = ("updates", "indices", "table") if op == "DmaScatter" else ("table", "indices")
            for k in ks:
                read_t(as_id(p.get(k), f"{op}.{k}"))
            if op == "DmaScatter":
                write_root(as_id(p.get("result"), "result"), as_id(p.get("table"), "table"))
            elif p.get("valid_length") is not None:
                reads.add(f"ScalarVar({as_id(p['valid_length'], 'valid_length')})")
        elif op == "BufferSelect":
            raw_c = p.get("candidates")
            cands = (
                [as_id(c, "candidates") for c in raw_c]
                if isinstance(raw_c, list)
                else (
                    [as_id(c, "Array") for c in raw_c["Array"]]
                    if isinstance(raw_c, Mapping) and isinstance(raw_c.get("Array"), list)
                    else (
                        [as_id(raw_c[k], k)]
                        if isinstance(raw_c, Mapping)
                        and (k := next(iter(raw_c), "")) in ("Slice", "Bytes")
                        else []
                    )
                )
            )
            reads.update(f"TensorVar({x})" for c in cands for x in {c, *aliases.get(c, {c})})
            od = p.get("output")
            res = as_id(od.get("var") if isinstance(od, Mapping) else p.get("result"), "result")
            idx_v = p.get("index")
            if isinstance(idx_v, Mapping) and "Var" in idx_v:
                reads.add(f"ScalarVar({as_id(idx_v['Var'], 'index')})")
            elif isinstance(idx_v, int):
                reads.add(f"ScalarVar({as_id(idx_v, 'index')})")
            writes.add(f"TensorVar({res})")
            aliases[res] = {x for c in cands for x in aliases.get(c, {c})} or {res}
        elif op == "BufferWrite":
            tbl, upd = as_id(p.get("table"), "table"), as_id(p.get("update"), "update")
            read_t(tbl)
            read_t(upd)
            write_root(as_id(p.get("result"), "result"), tbl)
        elif op == "SpmWrite":
            sk = p.get("kind")
            if isinstance(sk, Mapping) and isinstance(st := sk.get("Store"), Mapping):
                reads.update(f"ScalarVar({as_id(st.get(k), k)})" for k in ("index", "value"))
        elif op != "Memset":
            raise SsaError(f"unsupported TensorOp: {op!r}")
        if op in OUT_OPS:
            bt, bp = tag_map(p.get("output"), "OutputBinding")
            if bt == "Fresh":
                writes.add(f"TensorVar({as_id(bp.get('result'), 'Fresh.result')})")
            elif bt == "WriteView":
                write_root(as_id(bp.get("result"), "result"), as_id(bp.get("target"), "target"))
            else:
                raise SsaError(f"unsupported OutputBinding: {bt!r}")
    elif tag in BARRIERS:
        for fld, dst, a, b in PHI_SPECS:
            for it in (x for x in pay.get(fld) or () if isinstance(x, Mapping)):
                va, vb = as_id(it.get(a), a), as_id(it.get(b), b)
                aliases[as_id(it.get(dst), dst)] = aliases.get(va, {va}) | aliases.get(vb, {vb})
        return StmtEffects(frozenset(), frozenset(), tag)
    elif tag == "Decl":
        writes.add(f"TensorVar({as_id(pay.get('var'), 'Decl.var')})")
    elif tag in ("Alias", "AliasMut"):
        var, src = as_id(pay.get("var"), tag), as_id(pay.get("src"), tag)
        read_t(src)
        writes.add(f"TensorVar({var})")
        aliases[var] = set(aliases.get(src, {src}))
        for t in (x for x in pay.get("tiles") or () if isinstance(x, Mapping) and "start" in x):
            reads.add(f"ScalarVar({as_id(t['start'], 'tile.start')})")
    elif tag == "ScalarOp":
        writes.add(f"ScalarVar({as_id(pay.get('result'), 'ScalarOp.result')})")
        collect_scalars(pay.get("value"), reads)
    elif tag in ("ScalarLoad", "SpmLoad"):
        writes.add(f"ScalarVar({as_id(pay.get('var'), f'{tag}.var')})")
        read_t(as_id(pay.get("src"), f"{tag}.src"))
        if tag == "SpmLoad":
            reads.add(f"ScalarVar({as_id(pay.get('index'), 'SpmLoad.index')})")
    else:
        raise SsaError(f"unsupported StatementKind: {tag!r}")
    return StmtEffects(frozenset(reads), frozenset(writes))


def get_function(program: dict[str, Any], fn_name: str) -> dict[str, Any]:
    fn = program["functions"].get(fn_name) if isinstance(program.get("functions"), dict) else None
    if not isinstance(fn, dict) or not isinstance(fn.get("body"), list):
        raise SsaError(f"unknown or malformed vISA function: {fn_name!r}")
    return fn


def apply_op_order(
    raw_visa: Mapping[str, Any], fn_name: str, stmt_order: Sequence[int]
) -> dict[str, Any]:
    fn = get_function(out := copy.deepcopy(dict(raw_visa)), fn_name)
    body, n = fn["body"], len(fn["body"])
    bad = any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n for i in stmt_order)
    if len(stmt_order) != n or bad or len(set(stmt_order)) != n:
        raise SsaError(f"stmt_order must permute range({n}), got {list(stmt_order)!r}")
    pos, aliases = {o: i for i, o in enumerate(stmt_order)}, dict[int, set[int]]()
    prev_b, prev_k, writers, readers = -1, "", dict[str, int](), dict[str, list[int]]()
    for i, eff in enumerate(extract_stmt(s, aliases) for s in body):
        if prev_b >= 0 and pos[prev_b] > pos[i]:
            raise SsaError(f"barrier ({prev_k}): stmt {prev_b} must precede stmt {i}")
        if eff.barrier is not None:
            for p in range(prev_b + 1, i):
                if pos[p] > pos[i]:
                    raise SsaError(f"barrier ({eff.barrier}): stmt {p} must precede stmt {i}")
            prev_b, prev_k = i, eff.barrier
        for v in sorted(eff.reads):
            if (w := writers.get(v)) is not None and pos[w] > pos[i]:
                raise SsaError(f"RAW on {v}: stmt {w} must precede stmt {i}")
            readers.setdefault(v, []).append(i)
        for v in sorted(eff.writes):
            if (w := writers.get(v)) is not None and pos[w] > pos[i]:
                raise SsaError(f"WAW on {v}: stmt {w} must precede stmt {i}")
            for r in readers.get(v, ()):
                if r < i and pos[r] > pos[i]:
                    raise SsaError(f"WAR on {v}: stmt {r} must precede stmt {i}")
            writers[v], readers[v] = i, []
    fn["body"] = [body[i] for i in stmt_order]
    return out


def apply_loop_hints(
    raw_visa: Mapping[str, Any], fn_name: str, hints: Mapping[str, str | int | None]
) -> dict[str, Any]:
    out, reg = copy.deepcopy(dict(raw_visa)), dict[str, list[dict[str, Any]]]()

    def walk(stmts: Sequence[Any], prefix: str) -> None:
        cnt = dict.fromkeys(LOOP_BLOCKS, 0)
        for stmt in stmts:
            k = stmt.get("kind") if isinstance(stmt, Mapping) else None
            if not isinstance(k, Mapping) or len(k) != 1:
                continue
            tag, pay = next(iter(k.items()))
            if not isinstance(pay, dict) or tag not in LOOP_BLOCKS:
                continue
            stem, subs = LOOP_BLOCKS[tag]
            path = f"{prefix}/{stem}_{cnt[tag]}" if prefix else f"{stem}_{cnt[tag]}"
            cnt[tag] += 1
            if tag == "For":
                meta = m if isinstance(m := stmt.get("metadata"), Mapping) else {}
                op, res = meta.get("operator"), meta.get("result")
                op_d = op.get("description") if isinstance(op, Mapping) else op
                res_n = res.get("name") if isinstance(res, Mapping) else None
                cand = (path, op_d, res_n, meta.get("name"))
                for lbl in {x for x in cand if isinstance(x, str) and x}:
                    reg.setdefault(lbl, []).append(pay)
            for fld, arm in subs:
                if isinstance(pay.get(fld), list):
                    walk(pay[fld], f"{path}/{arm}" if arm else path)

    walk(get_function(out, fn_name)["body"], "")
    for target, raw_hint in hints.items():
        parsed, hits = parse_loop_hint(raw_hint, allow_shorthand=True), reg.get(target)
        if not hits or len(hits) > 1:
            raise SsaError(f"invalid loop target {target!r} (matches={len(hits or ())})")
        hits[0]["loop_hint"] = parsed
    return out


def transform_visa_program(
    raw_visa: Mapping[str, Any],
    *,
    fn_name: str | None = None,
    op_order: Sequence[int] | None = None,
    loop_hints: Mapping[str, str | int | None] | None = None,
) -> dict[str, Any]:
    if (target := fn_name) is None:
        ls, fns = raw_visa.get("launches"), raw_visa.get("functions")
        first = ls[0] if isinstance(ls, (list, tuple)) and ls else ()
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], str) and first[0]:
            target = first[0]
        elif isinstance(fns, Mapping) and len(fns) == 1:
            target = str(next(iter(fns)))
        else:
            raise SsaError("cannot resolve fn_name: pass fn_name or launches[0][0]")
    get_function(out := copy.deepcopy(dict(raw_visa)), target)
    out = apply_op_order(out, target, op_order) if op_order is not None else out
    return apply_loop_hints(out, target, loop_hints) if loop_hints is not None else out
