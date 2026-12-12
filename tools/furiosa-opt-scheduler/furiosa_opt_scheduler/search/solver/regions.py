"""Hierarchical AST partitioning into flat and nested solver region plans."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from ...ir import program as pr
from ..space.cuts import CutCandidate


class CarryPair(NamedTuple):
    out_vid: int
    in_vid: int


class CarryEdgeRef(NamedTuple):
    src_idx: int
    src_port: int
    dst_idx: int
    dst_port: int


class RegionPlan(NamedTuple):
    name: str
    kind: str
    trips: int
    arm: int | None
    fops: Sequence[pr.Op]
    sub: pr.Program
    clim: Mapping[int, int] | None
    carry_pairs: Sequence[CarryPair] = ()


def resolve_carry_edges(ops: Sequence[pr.Op], pairs: Sequence[CarryPair]) -> list[CarryEdgeRef]:
    """Map Fold (carry_out, carry_in) vid pairs to (producer, consumer) op-port edges."""
    if not pairs:
        return []
    prods = {v: (i, po) for i, op in enumerate(ops) for po, v in enumerate(op.outputs)}
    out: list[CarryEdgeRef] = []
    for cp in pairs:
        if (hit := prods.get(cp.out_vid)) is None:
            continue
        u, po = hit
        for v, op in enumerate(ops):
            for pi, iv in enumerate(op.inputs):
                if iv == cp.in_vid:
                    out.append(CarryEdgeRef(u, po, v, pi))
    return out


class RegionSplit(NamedTuple):
    specs: list[RegionPlan]
    fallbacks: dict[str, str]


def build_regions(
    program: pr.Program, domains: Mapping[str, Sequence[CutCandidate]]
) -> RegionSplit:
    """Partition top-level AST nodes into solver regions and inactive-arm fallbacks."""
    specs: list[RegionPlan] = []
    fallbacks: dict[str, str] = {}
    top_ops: list[pr.Op] = []
    meta = (program.tensors, program.counts, program.source_kind, program.chips_hint)

    def add(
        rname: str,
        kind: str,
        cnt: int,
        arm: int | None,
        nodes: Sequence[pr.Node],
        ins: Sequence[int],
        outs: Sequence[int],
        clim: Mapping[int, int] | None = None,
        cpairs: Sequence[CarryPair] = (),
    ) -> None:
        if fops := pr.collect_ops(nodes):
            sub = pr.Program(rname, tuple(ins), tuple(outs), tuple(fops), *meta)
            specs.append(RegionPlan(rname, kind, cnt, arm, fops, sub, clim, cpairs))

    def flush(tag: int) -> None:
        if top_ops:
            add(
                f"{program.name}.seq_{tag}",
                "seq",
                1,
                None,
                top_ops,
                top_ops[0].inputs,
                top_ops[-1].outputs,
            )
            top_ops.clear()

    for idx, node in enumerate(program.nodes):
        if isinstance(node, pr.Op):
            top_ops.append(node)
            continue
        flush(idx)
        if isinstance(node, pr.Fold):
            cl = (
                dict.fromkeys(node.carry_out, node.max_back_edge_pages) if node.count >= 2 else None
            )
            cpairs = (
                tuple(
                    CarryPair(co, ci) for co, ci in zip(node.carry_out, node.carry_in, strict=True)
                )
                if node.count >= 2
                else ()
            )
            lb_cnt = 0 if node.dynamic_bound else node.count
            if any(not isinstance(b, pr.Op) for b in node.body):
                if fops := pr.collect_ops(node.body):
                    sub = pr.Program(node.name, node.carry_in, node.carry_out, node.body, *meta)
                    specs.append(RegionPlan(node.name, "fold", lb_cnt, None, fops, sub, cl, cpairs))
            else:
                add(
                    node.name,
                    "fold",
                    lb_cnt,
                    None,
                    node.body,
                    node.carry_in,
                    node.carry_out,
                    cl,
                    cpairs,
                )
        elif isinstance(node, pr.Branch):
            arms = node.arms
            if node.active_arm is not None:
                ai = node.active_arm
            else:
                act_i = [i for i, a in enumerate(arms) if a.active] or [0]
                ai = max(act_i, key=lambda i: len(pr.collect_ops(arms[i].body)))
            arm_n = arms[ai]
            br_cnt = 0 if node.active_arm is None else 1
            add(f"{node.name}.{arm_n.name}", "branch", br_cnt, ai, arm_n.body, (), arm_n.outputs)
            for oi, other in enumerate(node.arms):
                if oi != ai:
                    for op in pr.collect_ops(other.body):
                        fallbacks.setdefault(op.name, domains[op.name][0].name)
        elif isinstance(node, pr.Window):
            wb = (*node.prologue, *node.body, *node.epilogue)
            add(node.name, "window", 1, None, wb, (), node.outputs)
    flush(len(program.nodes))
    return RegionSplit(specs, fallbacks)
