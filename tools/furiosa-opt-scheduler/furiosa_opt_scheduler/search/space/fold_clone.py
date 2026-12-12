"""SSA-preserving AST node cloning and vid remapping for Fold decomposition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import assert_never

from ...ir.program import Branch, BranchArm, Fold, FrozenMapping, Node, Op, TensorSpec, Window


def alloc_vid(orig: int, tensors: dict[int, TensorSpec], nxt: list[int]) -> int:
    nv = nxt[0]
    nxt[0] = nv + 1
    if (ts := tensors.get(orig)) is not None:
        tensors[nv] = replace(ts, vid=nv, name=f"{ts.name}_{nv}")
    return nv


def bind_outs(
    vids: Sequence[int],
    vmap: dict[int, int],
    pinned: Mapping[int, int],
    tensors: dict[int, TensorSpec],
    nxt: list[int],
) -> list[int]:
    out: list[int] = []
    for v in vids:
        nv = pinned[v] if v in pinned else alloc_vid(v, tensors, nxt)
        vmap[v] = nv
        out.append(nv)
    return out


def clone_node(
    node: Node,
    stage_tag: str,
    origin: str,
    vmap: dict[int, int],
    pinned: Mapping[int, int],
    tensors: dict[int, TensorSpec],
    nxt: list[int],
) -> Node:
    match node:
        case Op():
            ins = tuple(vmap.get(v, v) for v in node.inputs)
            outs = tuple(bind_outs(node.outputs, vmap, pinned, tensors, nxt))
            attrs = FrozenMapping(
                dict(node.attrs.items()) | {"fold_stage": stage_tag, "fold_origin": origin}
            )
            return replace(
                node, name=f"{node.name}.{stage_tag}", inputs=ins, outputs=outs, attrs=attrs
            )
        case Fold():
            init_v = tuple(vmap.get(v, v) for v in node.init)
            ci_v = tuple(alloc_vid(v, tensors, nxt) for v in node.carry_in)
            inner = {**vmap, **dict(zip(node.carry_in, ci_v, strict=True))}
            body = tuple(clone_block(node.body, stage_tag, origin, inner, {}, tensors, nxt))
            co_v = tuple(inner.get(v, v) for v in node.carry_out)
            outs = tuple(bind_outs(node.outputs, vmap, pinned, tensors, nxt))
            return replace(
                node,
                name=f"{node.name}.{stage_tag}",
                init=init_v,
                carry_in=ci_v,
                carry_out=co_v,
                outputs=outs,
                body=body,
            )
        case Branch():
            arms: list[BranchArm] = []
            for arm in node.arms:
                amap = dict(vmap)
                abody = tuple(clone_block(arm.body, stage_tag, origin, amap, {}, tensors, nxt))
                aouts = tuple(amap.get(v, v) for v in arm.outputs)
                arms.append(replace(arm, body=abody, outputs=aouts))
            outs = tuple(bind_outs(node.outputs, vmap, pinned, tensors, nxt))
            return replace(node, name=f"{node.name}.{stage_tag}", arms=tuple(arms), outputs=outs)
        case Window():
            pro = tuple(clone_block(node.prologue, stage_tag, origin, vmap, {}, tensors, nxt))
            bod = tuple(clone_block(node.body, stage_tag, origin, vmap, {}, tensors, nxt))
            epi = tuple(clone_block(node.epilogue, stage_tag, origin, vmap, {}, tensors, nxt))
            wouts = tuple(vmap.get(v, v) for v in node.outputs)
            return replace(
                node,
                name=f"{node.name}.{stage_tag}",
                prologue=pro,
                body=bod,
                epilogue=epi,
                outputs=wouts,
            )
        case unreachable:
            assert_never(unreachable)


def clone_block(
    nodes: Sequence[Node],
    stage_tag: str,
    origin: str,
    vmap: dict[int, int],
    pinned: Mapping[int, int],
    tensors: dict[int, TensorSpec],
    nxt: list[int],
) -> list[Node]:
    return [clone_node(nd, stage_tag, origin, vmap, pinned, tensors, nxt) for nd in nodes]


def resolve_vid(vid: int, rmap: Mapping[int, int]) -> int:
    seen: set[int] = set()
    while vid in rmap and vid not in seen:
        seen.add(vid)
        vid = rmap[vid]
    return vid


def remap_node(node: Node, rmap: Mapping[int, int]) -> Node:
    if not rmap:
        return node

    def rseq(seq: Sequence[Node]) -> list[Node]:
        return [remap_node(b, rmap) for b in seq]

    def rids(vids: Sequence[int]) -> list[int]:
        return [resolve_vid(v, rmap) for v in vids]

    match node:
        case Op():
            return replace(node, inputs=tuple(rids(node.inputs)))
        case Fold():
            return replace(
                node,
                init=tuple(rids(node.init)),
                carry_out=tuple(rids(node.carry_out)),
                body=tuple(rseq(node.body)),
            )
        case Branch():
            arms = tuple(
                replace(a, body=tuple(rseq(a.body)), outputs=tuple(rids(a.outputs)))
                for a in node.arms
            )
            return replace(node, arms=arms)
        case Window():
            return replace(
                node,
                prologue=tuple(rseq(node.prologue)),
                body=tuple(rseq(node.body)),
                epilogue=tuple(rseq(node.epilogue)),
                outputs=tuple(rids(node.outputs)),
            )
        case unreachable:
            assert_never(unreachable)
