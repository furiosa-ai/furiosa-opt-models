"""Post-inlining vISA node grouping and Module field-path recovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir import program as ir
from ..space.moe_leaves import is_moe_leaf
from .schedule_verify import RAW_VISA_PATH_RE

STORAGE_LEAVES = frozenset(
    "tensor weight bias scale scales codes packed quant affine epsilon gamma beta alpha".split()
)
WEIGHT_LEAVES = STORAGE_LEAVES | frozenset(
    "norm down up gate inject q_a kv_a wq_b wo_a wo_b gu dn shared_down "
    "q_proj k_proj v_proj o_proj in_proj out_proj proj linear router embed lm_head experts".split()
)
ATOMIC_ROLES = frozenset((ir.OpRole.NORM, ir.OpRole.ADD, ir.OpRole.ACT, ir.OpRole.PCIE))
WEIGHT_ROOTS = frozenset(("model", "weights", "params"))
ROLE_LEAF_NAMES = {
    ir.OpRole.PCIE: "collective", ir.OpRole.GATHER: "gather", ir.OpRole.MULTICAST: "multicast",
    ir.OpRole.NORM: "norm", ir.OpRole.QUANT: "quant", ir.OpRole.ACT: "act", ir.OpRole.ADD: "add",
    ir.OpRole.ATTEND: "attend", ir.OpRole.WY: "recurrence", ir.OpRole.PROJ: "proj",
}


@dataclass(frozen=True, slots=True)
class NodeSummary:
    index: int
    kind: str
    ops: Sequence[ir.Op]
    wfields: Sequence[str]
    ext_ins: Sequence[int]
    outs: frozenset[int]
    stateful: bool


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
        if len(parts) < 2 or not (
            parts[-1] in WEIGHT_LEAVES or (len(parts) >= 3 and parts[0] in WEIGHT_ROOTS)
        ):
            continue
        while len(parts) > 1 and (parts[-1] in STORAGE_LEAVES or parts[-1].isdigit()):
            parts.pop()
        raw_paths[vid] = parts
    if not raw_paths:
        return {}
    roots = {ps[0] for ps in raw_paths.values()}
    strip = len(roots) == 1 and all(len(ps) >= 2 for ps in raw_paths.values())
    return {vid: ".".join(ps[1:] if strip else ps) for vid, ps in raw_paths.items()}


def summarize_node(
    idx: int, node: ir.Node, wfields: Mapping[int, str], state_vids: frozenset[int]
) -> NodeSummary:
    ops, produced = list(ir.collect_ops((node,))), set()
    if isinstance(node, ir.Fold):
        produced.update((*node.carry_in, *node.outputs))
    elif isinstance(node, ir.Branch):
        produced.update(node.outputs)
    for op in ops:
        produced.update(op.outputs)
    init = node.init if isinstance(node, ir.Fold) else ()
    raw_ins = [*init, *(v for o in ops for v in o.inputs)]
    skip_in = produced | set(wfields) | state_vids
    ext_ins = list(dict.fromkeys(v for v in raw_ins if v not in skip_in))
    wfs = list(dict.fromkeys(wfields[v] for o in ops for v in o.inputs if v in wfields))
    srcs = {str(o.attrs.get("source", "")).split(":")[0] for o in ops if o.attrs.get("source")}
    stateful = any(v in state_vids for o in ops for v in o.inputs) or any(
        "ops/attention/" in s for s in srcs
    )
    is_atom = (
        not srcs
        and len(ops) == 1
        and not RAW_VISA_PATH_RE.search(ops[0].name)
        and (ops[0].role in ATOMIC_ROLES or is_moe_leaf(ops[0]))
    )
    is_lin = any("ops/linear/" in s for s in srcs) or any(o.role == ir.OpRole.PROJ for o in ops)
    if any(str(o.attrs.get("phase", "")).lower() in ("begin", "finish") for o in ops):
        kind = "phase"
    elif wfs and is_lin:
        kind = "linear_core"
    elif not wfs and srcs and all("ops/linear/kernel" in s for s in srcs):
        kind = "linear_pre"
    elif not wfs and srcs and all("ops/linear/mod" in s for s in srcs):
        kind = "linear_post"
    elif any("ops/normalization/" in s for s in srcs):
        kind = "norm"
    elif srcs and all("ops/pointwise/add" in s for s in srcs):
        kind = "add"
    elif stateful:
        kind = "attend"
    elif any("ops/pointwise/activation" in s or "ops/pointwise/multiply" in s for s in srcs):
        kind = "act"
    else:
        kind = "atomic" if is_atom else "stage"
    return NodeSummary(idx, kind, ops, wfs, ext_ins, frozenset(produced), stateful)


def partition_spans(
    sums: Sequence[NodeSummary], act_in: frozenset[int], prog_outs: frozenset[int]
) -> list[list[int]]:
    n, owner, groups = len(sums), [-1] * len(sums), []

    def claim(indices: list[int]) -> None:
        gid = len(groups)
        groups.append(indices)
        for i in indices:
            owner[i] = gid

    for i, s in enumerate(sums):
        if s.kind in ("phase", "atomic") and owner[i] < 0:
            claim([i])
    for i, s in enumerate(sums):
        if s.kind == "linear_core" and owner[i] < 0:
            span = [i]
            if i > 0 and owner[i - 1] < 0 and sums[i - 1].kind == "linear_pre":
                if sums[i - 1].outs & set(s.ext_ins):
                    span.insert(0, i - 1)
            if i + 1 < n and owner[i + 1] < 0 and sums[i + 1].kind == "linear_post":
                if s.outs & set(sums[i + 1].ext_ins):
                    span.append(i + 1)
            claim(span)
    i = 0
    while i < n:
        if owner[i] >= 0 or sums[i].kind not in ("norm", "add"):
            i += 1
            continue
        k, cur_w, span, j = sums[i].kind, set(sums[i].wfields), [i], i + 1
        while j < n and owner[j] < 0 and sums[j].kind == k:
            nw = set(sums[j].wfields)
            if cur_w and nw and not (cur_w & nw):
                break
            cur_w |= nw
            span.append(j)
            j += 1
        claim(span)
        i = j
    if n > 0 and owner[0] < 0 and sums[0].kind == "stage" and (set(sums[0].ext_ins) & act_in):
        claim([0])
    i, tail = n - 1, []
    while i >= 0 and owner[i] < 0 and sums[i].kind == "stage":
        tail.append(i)
        i -= 1
    if tail and any(sums[t].outs & prog_outs for t in tail):
        claim(list(reversed(tail)))
    i = 0
    while i < n:
        if owner[i] >= 0:
            i += 1
            continue
        span, j = [i], i + 1
        while j < n and owner[j] < 0:
            span.append(j)
            j += 1
        claim(span)
        i = j
    groups.sort(key=lambda g: g[0])
    return groups


def pick_primary_op(ops: Sequence[ir.Op], stateful: bool) -> ir.Op:
    if (p := next((o for o in ops if o.role == ir.OpRole.PROJ), None)) is not None:
        return p
    if stateful:
        if (s := next((o for o in ops if o.role in (ir.OpRole.ATTEND, ir.OpRole.WY)), None)):
            return s
    ve = (ir.OpRole.NORM, ir.OpRole.ACT, ir.OpRole.ADD, ir.OpRole.VE)
    return next((o for o in reversed(ops) if o.role in ve), ops[-1])


def derive_call_path(
    span: Sequence[NodeSummary], in_vids: Sequence[int], prod_path: Mapping[int, str],
    act_in: frozenset[int], prog_outs: frozenset[int],
) -> str:
    if wfs := list(dict.fromkeys(w for s in span for w in s.wfields)):
        return wfs[0]
    kinds, outs = {s.kind for s in span}, frozenset().union(*(s.outs for s in span))
    if "phase" in kinds and span[0].ops:
        return str(span[0].ops[0].attrs.get("pair_with") or span[0].ops[0].name)
    if "atomic" in kinds and span[0].ops:
        return span[0].ops[0].name
    if "attend" in kinds or "act" in kinds:
        leaf = "attend" if "attend" in kinds else "act"
        parents = [p.rsplit(".", 1)[0] for v in in_vids if "." in (p := prod_path.get(v, ""))]
        return f"{parents[0]}.{leaf}" if parents else leaf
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
    nodes: Sequence[ir.Node], wfields: Mapping[int, str], act_in: frozenset[int],
    state_vids: frozenset[int], prog_outs: frozenset[int],
    prod_rank: dict[int, int], prod_path: dict[int, str],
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
        program.nodes, wfields, act_in, state_vids, frozenset(program.outputs),
        {v: -1 for v in act_in}, {},
    )
