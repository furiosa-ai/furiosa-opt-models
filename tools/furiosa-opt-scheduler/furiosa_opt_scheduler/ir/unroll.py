"""AST Program unrolling, DAG-preserving op reordering, and op-order validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

from .dag import DagPoset
from .program import (
    Branch,
    BranchArm,
    Fold,
    Node,
    Op,
    Program,
    TensorSpec,
    Window,
    child_blocks,
    collect_ops,
)


@dataclass(frozen=True, slots=True)
class UnrolledOp:
    op: Op
    op_name: str


@dataclass(frozen=True, slots=True)
class CarryConstraint:
    vid: int
    max_pages: int
    fold_name: str


class CarryEdge(NamedTuple):
    prev_vid: int
    next_vid: int


@dataclass(frozen=True, slots=True)
class UnrollTrace:
    ops: tuple[UnrolledOp, ...]
    ext_outputs: tuple[int, ...]
    tensors: dict[int, TensorSpec]
    cross_pairs: tuple[tuple[int, int], ...]
    carries: tuple[CarryConstraint, ...]
    run_spans: tuple[tuple[int, int], ...]
    fold_iters: tuple[tuple[tuple[int, ...], ...], ...] = ()
    carry_edges: Sequence[CarryEdge] = ()


def reorder_nodes(nodes: Sequence[Node], op_order: Sequence[str]) -> tuple[Node, ...]:
    rk = {nm: i for i, nm in enumerate(op_order)}
    out: list[Node] = []
    run: list[Op] = []
    for n in nodes:
        if isinstance(n, Op):
            run.append(n)
            continue
        if run:
            out.extend(sorted(run, key=lambda o: rk.get(o.name, 10**9)))
            run.clear()
        if isinstance(n, Fold):
            out.append(replace(n, body=reorder_nodes(n.body, op_order)))
        elif isinstance(n, Branch):
            arms = [
                BranchArm(a.name, reorder_nodes(a.body, op_order), a.outputs, a.active)
                for a in n.arms
            ]
            out.append(replace(n, arms=tuple(arms)))
        elif isinstance(n, Window):
            p, b, e = (reorder_nodes(s, op_order) for s in (n.prologue, n.body, n.epilogue))
            out.append(replace(n, prologue=p, body=b, epilogue=e))
    if run:
        out.extend(sorted(run, key=lambda o: rk.get(o.name, 10**9)))
    return tuple(out)


def validate_op_order(
    nodes: Sequence[Node],
    unrolled: Sequence[UnrolledOp],
    op_order: Sequence[str],
    ir_eff: Sequence[str],
) -> list[str]:
    errs: list[str] = []
    if len(op_order) != len(set(op_order)):
        errs.append("invalid op_order: duplicate op names")
    act, ord_s = {u.op_name for u in unrolled}, set(op_order)
    if ord_s != act:
        errs.append(f"invalid op_order: missing={sorted(act - ord_s)[:4]}")
    if errs:
        return errs
    if ir_eff:
        rk = {nm: i for i, nm in enumerate(op_order)}
        eff = [nm for nm in ir_eff if nm in rk]
        if eff != sorted(eff, key=lambda nm: rk[nm]):
            return ["invalid op_order: reorders effectful ops"]

    def check_runs(seq: Sequence[Node]) -> None:
        run: list[Op] = []
        for n in seq:
            if isinstance(n, Op):
                run.append(n)
                continue
            if run and not DagPoset.from_ops(run).is_topological(range(len(run))):
                errs.append(f"invalid non-topological op_order near {run[0].name!r}")
            run.clear()
            for blk in child_blocks(n, active_only=True):
                check_runs(blk)
        if run and not DagPoset.from_ops(run).is_topological(range(len(run))):
            errs.append(f"invalid non-topological op_order near {run[0].name!r}")

    check_runs(nodes)
    return errs


def unroll_program(
    program: Program,
    nodes: Sequence[Node] | None = None,
    *,
    for_lb: bool = False,
    branch_choices: Mapping[str, int] | None = None,
) -> UnrollTrace:
    nvid = [max(program.tensors, default=0) + 1000]
    vmap, orig_of = {v: v for v in program.inputs}, {}
    out_ops, cross, carries, spans, f_iters = [], [], [], [], []
    c_edges: list[CarryEdge] = []

    def walk(seq: Sequence[Node], vm: dict[int, int], depth: int = 0) -> None:
        rs: int | None = None
        for node in seq:
            if isinstance(node, Op):
                rs = len(out_ops) if rs is None else rs
                ins_l: list[int] = []
                for v in node.inputs:
                    if v not in vm and depth > 0:
                        nv = nvid[0]
                        nvid[0] += 1
                        vm[v], orig_of[nv] = nv, v
                    ins_l.append(vm.get(v, v))
                ins = tuple(ins_l)
                outs = []
                for v in node.outputs:
                    nv = nvid[0]
                    nvid[0] += 1
                    vm[v], orig_of[nv] = nv, v
                    outs.append(nv)
                out_ops.append(
                    UnrolledOp(replace(node, inputs=ins, outputs=tuple(outs)), node.name)
                )
                continue
            if rs is not None and len(out_ops) > rs:
                spans.append((rs, len(out_ops)))
            rs = None
            if isinstance(node, Fold):
                cur = [vm.get(v, v) for v in node.init]
                trips = 0 if (for_lb and node.dynamic_bound) else node.count
                it_meta: list[tuple[int, ...]] = []
                for it in range(trips):
                    op0 = len(out_ops)
                    prev_cur = list(cur)
                    inner = {**vm, **dict(zip(node.carry_in, cur, strict=True))}
                    walk(node.body, inner, depth + 1)
                    cur = [inner.get(co, co) for co in node.carry_out]
                    for pv, nv in zip(prev_cur, cur, strict=True):
                        if pv != nv:
                            c_edges.append(CarryEdge(pv, nv))
                    if depth == 0 and trips >= 4 and len(out_ops) > op0:
                        it_meta.append((op0, len(out_ops), *cur))
                    if trips >= 2 and it + 1 < trips:
                        carries.extend(
                            CarryConstraint(v, node.max_back_edge_pages, node.name) for v in cur
                        )
                if trips > 0 and len(it_meta) == trips:
                    f_iters.append(tuple(it_meta))
                for ov, val in zip(node.outputs, cur, strict=True):
                    vm[ov] = val
                    if val not in program.tensors:
                        orig_of[val] = ov
            elif isinstance(node, Branch):
                if node.active_arm is not None:
                    arm = node.arms[node.active_arm]
                elif branch_choices is not None and node.name in branch_choices:
                    arm = node.arms[branch_choices[node.name]]
                else:
                    act_arms = [a for a in node.arms if a.active] or list(node.arms)
                    if for_lb and node.attrs.get("non_empty"):
                        act_arms = [a for a in act_arms if collect_ops(a.body)] or act_arms
                    pick = min if for_lb else max
                    arm = pick(act_arms, key=lambda a: len(collect_ops(a.body)))
                inner = dict(vm)
                walk(arm.body, inner, depth + 1)
                for ov, av in zip(node.outputs, arm.outputs, strict=True):
                    vm[ov] = val = inner.get(av, av)
                    if val not in program.tensors:
                        orig_of[val] = ov
            elif isinstance(node, Window):
                p0 = len(out_ops)
                walk(node.prologue, vm, depth + 1)
                b0 = len(out_ops)
                walk(node.body, vm, depth + 1)
                e0 = len(out_ops)
                walk(node.epilogue, vm, depth + 1)
                if node.depth >= 2:
                    cross.extend((pi, bi) for pi in range(p0, b0) for bi in range(b0, e0))
        if rs is not None and len(out_ops) > rs:
            spans.append((rs, len(out_ops)))

    walk(nodes if nodes is not None else program.nodes, vmap, 0)
    u_ts = dict(program.tensors)
    for nv, ov in orig_of.items():
        if ov in program.tensors:
            u_ts[nv] = program.tensors[ov]
    ext_o = tuple(vmap.get(v, v) for v in program.outputs)
    return UnrollTrace(
        tuple(out_ops),
        ext_o,
        u_ts,
        tuple(cross),
        tuple(carries),
        tuple(spans),
        tuple(f_iters),
        tuple(c_edges),
    )
