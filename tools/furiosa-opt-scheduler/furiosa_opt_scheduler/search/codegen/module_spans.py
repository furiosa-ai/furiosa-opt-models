"""Node summarization and contiguous span partitioning for module lifting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir import program as ir
from ..space.moe_leaves import is_moe_leaf
from .schedule_verify import RAW_VISA_PATH_RE

ATOMIC_ROLES = frozenset((ir.OpRole.NORM, ir.OpRole.ADD, ir.OpRole.ACT, ir.OpRole.PCIE))


@dataclass(frozen=True, slots=True)
class NodeSummary:
    index: int
    kind: str
    ops: Sequence[ir.Op]
    wfields: Sequence[str]
    ext_ins: Sequence[int]
    outs: frozenset[int]
    stateful: bool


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
