"""Post-inlining vISA node grouping and Module field-path recovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir import program as ir
from .module_spans import (
    ATOMIC_ROLES as ATOMIC_ROLES,
    NodeSummary as NodeSummary,
    partition_spans,
    summarize_node,
)
from .schedule_verify import RAW_VISA_PATH_RE

STORAGE_LEAVES = frozenset(
    "tensor weight bias scale scales codes packed quant affine epsilon gamma beta alpha".split()
)
RAW_WEIGHT_LEAVES = frozenset("wgate wkv gu dn w1 w2 w3".split())
RAW_WEIGHT_PREFIXES = ("w_", "wq_", "wk_", "wv_", "wo_")
RAW_WEIGHT_SUFFIXES = ("_w", "_sc", "_scale")
WEIGHT_LEAVES = STORAGE_LEAVES | frozenset(
    "norm down up gate inject q_a kv_a wq_b wo_a wo_b gu dn shared_down "
    "q_proj k_proj v_proj o_proj in_proj out_proj proj linear router embed lm_head experts".split()
)
WEIGHT_ROOTS = frozenset(("model", "weights", "params"))
NON_WEIGHT_ROOTS = frozenset(
    ("state", "cache", "kv", "kv_cache", "input", "inputs", "output", "outputs")
)


def is_raw_leaf(leaf: str) -> bool:
    return (
        leaf in STORAGE_LEAVES
        or leaf in RAW_WEIGHT_LEAVES
        or leaf.startswith(RAW_WEIGHT_PREFIXES)
        or leaf.endswith(RAW_WEIGHT_SUFFIXES)
    )


ROLE_LEAF_NAMES = {
    ir.OpRole.PCIE: "collective",
    ir.OpRole.GATHER: "gather",
    ir.OpRole.MULTICAST: "multicast",
    ir.OpRole.NORM: "norm",
    ir.OpRole.QUANT: "quant",
    ir.OpRole.ACT: "act",
    ir.OpRole.ADD: "add",
    ir.OpRole.ATTEND: "attend",
    ir.OpRole.WY: "recurrence",
    ir.OpRole.PROJ: "proj",
}


@dataclass(frozen=True, slots=True)
class LiftedCall:
    path: str
    ops: Sequence[ir.Op]
    primary: ir.Op
    in_vids: Sequence[int]
    out_vids: frozenset[int]
    out_vid: int
    stateful: bool


def extract_weight_fields(program: ir.Program) -> dict[int, str]:
    raw_paths: dict[int, list[str]] = {}
    for vid in program.inputs:
        ts = program.tensors.get(vid)
        if ts is None or "." not in ts.name:
            continue
        parts = [p for p in ts.name.split(".") if p]
        while len(parts) > 1 and parts[-1].isdigit():
            parts.pop()
        if (
            len(parts) < 2
            or parts[0] in NON_WEIGHT_ROOTS
            or not (
                parts[-1] in WEIGHT_LEAVES
                or is_raw_leaf(parts[-1])
                or (len(parts) >= 3 and parts[0] in WEIGHT_ROOTS)
            )
        ):
            continue
        while len(parts) > 1 and (parts[-1] in STORAGE_LEAVES or parts[-1].isdigit()):
            parts.pop()
        raw_paths[vid] = parts
    if not raw_paths:
        return {}
    roots = {ps[0] for ps in raw_paths.values()}
    strip = len(roots) == 1 and all(len(ps) >= 2 for ps in raw_paths.values())
    trimmed = {vid: (ps[1:] if strip else ps) for vid, ps in raw_paths.items()}
    leaf_owners = {
        tuple(ps[:-1])
        for ps in trimmed.values()
        if len(ps) >= 2 and ps[-1].endswith(("_sc", "_scale"))
    }
    out: dict[int, str] = {}
    for vid, ps in trimmed.items():
        cur = ps[:-1] if len(ps) >= 2 and tuple(ps[:-1]) in leaf_owners else list(ps)
        while len(cur) >= 2 and is_raw_leaf(cur[-1]):
            cur.pop()
        out[vid] = ".".join(cur)
    return out


def pick_primary_op(ops: Sequence[ir.Op], stateful: bool) -> ir.Op:
    if (p := next((o for o in ops if o.role == ir.OpRole.PROJ), None)) is not None:
        return p
    if stateful:
        if s := next((o for o in ops if o.role in (ir.OpRole.ATTEND, ir.OpRole.WY)), None):
            return s
    ve = (ir.OpRole.NORM, ir.OpRole.ACT, ir.OpRole.ADD, ir.OpRole.VE)
    return next((o for o in reversed(ops) if o.role in ve), ops[-1])


def derive_call_path(
    span: Sequence[NodeSummary],
    in_vids: Sequence[int],
    prod_path: Mapping[int, str],
    act_in: frozenset[int],
    prog_outs: frozenset[int],
) -> str:
    if wfs := list(dict.fromkeys(w for s in span for w in s.wfields)):
        return wfs[0]
    kinds, outs = {s.kind for s in span}, frozenset().union(*(s.outs for s in span))
    if "phase" in kinds and span[0].ops:
        return str(span[0].ops[0].attrs.get("pair_with") or span[0].ops[0].name)
    if "atomic" in kinds and span[0].ops:
        return span[0].ops[0].name
    if "attend" in kinds or "act" in kinds:
        parents = [
            p.rsplit(".", 1)[0]
            for v in in_vids
            if "." in (p := prod_path.get(v, ""))
            and "::" not in p
            and not RAW_VISA_PATH_RE.search(p)
        ]
        if "attend" in kinds:
            direct = [
                p
                for v in in_vids
                if (p := prod_path.get(v, "")) and "::" not in p and not RAW_VISA_PATH_RE.search(p)
            ]
            return parents[0] if parents else (direct[0] if direct else "attend")
        return f"{parents[0]}.act" if parents else "act"
    if "add" in kinds:
        branch_p = prod_path.get(in_vids[-1], "") if in_vids else ""
        if "." in branch_p:
            parent = branch_p.rsplit(".", 1)[0]
            stem = "attn" if parent.endswith("attn") else parent.rsplit(".", 1)[-1]
            return f"{stem}_add"
        return "add"
    if span[0].index == 0 and (set(in_vids) & act_in):
        return "stage_in"
    if outs & prog_outs:
        return "stage_out"
    ops = [o for s in span for o in s.ops]
    prim = pick_primary_op(ops, any(s.stateful for s in span)) if ops else None
    return ROLE_LEAF_NAMES.get(prim.role, "stage") if prim is not None else "stage"


def is_structural_fold(node: ir.Node, wfields: Mapping[int, str]) -> bool:
    if not isinstance(node, ir.Fold) or node.count < 2:
        return False
    if node.dynamic_bound or any(not isinstance(b, ir.Op) for b in node.body):
        return True
    ops = ir.collect_ops(node.body)
    return len({wfields[v] for o in ops for v in o.inputs if v in wfields}) >= 2 or len(ops) > 8


def build_node_calls(
    nodes: Sequence[ir.Node],
    wfields: Mapping[int, str],
    act_in: frozenset[int],
    state_vids: frozenset[int],
    prog_outs: frozenset[int],
    prod_rank: dict[int, int],
    prod_path: dict[int, str],
) -> list[LiftedCall]:
    if not nodes:
        return []
    sums = [summarize_node(i, nd, wfields, state_vids) for i, nd in enumerate(nodes)]
    calls, rank_base = [], max(prod_rank.values(), default=-1) + 1
    for gi, idxs in enumerate(partition_spans(sums, act_in, prog_outs)):
        span = [sums[i] for i in idxs]
        ops = [o for s in span for o in s.ops]
        if not ops:
            continue
        outs = frozenset().union(*(s.outs for s in span))
        ext = sorted(
            dict.fromkeys(v for s in span for v in s.ext_ins if v not in outs and v in prod_rank),
            key=prod_rank.__getitem__,
        )
        stf = any(s.stateful for s in span)
        path = derive_call_path(span, ext, prod_path, act_in, prog_outs)
        fb = next((v for o in reversed(ops) for v in reversed(o.outputs)), -1)
        ov = next((v for v in prog_outs if v in outs), fb)
        calls.append(LiftedCall(path, ops, pick_primary_op(ops, stf), ext, outs, ov, stf))
        for v in outs:
            prod_rank[v], prod_path[v] = rank_base + gi, path
    return calls


def build_lifted_calls(program: ir.Program, wfields: Mapping[int, str]) -> list[LiftedCall]:
    first_ops = ir.collect_ops((program.nodes[0],)) if program.nodes else ()
    entry_ins = set(first_ops[0].inputs) if first_ops else set()
    non_w = [v for v in program.inputs if v not in wfields]
    act_in = frozenset(v for v in non_w if v in entry_ins) or frozenset(non_w)
    state_vids = frozenset(v for v in non_w if v not in act_in)
    return build_node_calls(
        program.nodes,
        wfields,
        act_in,
        state_vids,
        frozenset(program.outputs),
        {v: -1 for v in act_in},
        {},
    )
