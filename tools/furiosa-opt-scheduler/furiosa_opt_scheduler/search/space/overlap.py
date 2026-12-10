"""Step-level forward/forward microbatch overlap program transformations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

from ...ir.program import (
    ContractionShape,
    Fold,
    FrozenMapping,
    Node,
    Op,
    OpRole,
    Program,
    TensorSpec,
)
from .sp_transform import (
    half_spec,
    sequence_parallel_program as sequence_parallel_program,
    split_weight_spec as split_weight_spec,
    tensor_rows,
)


class MicrobatchClone(NamedTuple):
    ops: list[Op]
    carry_in: list[int]
    carry_out: list[int]
    vmap: dict[int, int]


def is_shared_moe(op: Op) -> bool:
    return op.role == OpRole.PROJ and op.shape is not None and op.shape.groups >= 2


def next_vid(nxt_vid: list[int]) -> int:
    vid = nxt_vid[0]
    nxt_vid[0] = vid + 1
    return vid


def clone_microbatch(
    ops: Sequence[Op],
    carry_in: Sequence[int],
    carry_out: Sequence[int],
    suffix: str,
    half_idx: int,
    share_moe_weights: bool,
    tensors: dict[int, TensorSpec],
    nxt_vid: list[int],
) -> MicrobatchClone:
    internal = {v for o in ops for v in o.outputs}
    vmap: dict[int, int] = {}
    c_ins: list[int] = []
    for cv in carry_in:
        nv = next_vid(nxt_vid)
        if cv in tensors:
            tensors[nv] = half_spec(tensors[cv])
        vmap[cv] = nv
        c_ins.append(nv)
    out_ops: list[Op] = []
    for o in ops:
        sh = o.shape
        is_moe = is_shared_moe(o)
        g_old = sh.groups if (is_moe and sh is not None) else 1
        g_half = math.ceil(g_old / 2)
        g_new = (
            (g_half if half_idx == 0 else max(1, g_old - g_half))
            if (is_moe and share_moe_weights)
            else g_old
        )
        ins: list[int] = []
        for idx, v in enumerate(o.inputs):
            if v in vmap:
                ins.append(vmap[v])
            elif v in internal:
                nv = next_vid(nxt_vid)
                if v in tensors:
                    tensors[nv] = half_spec(tensors[v])
                vmap[v] = nv
                ins.append(nv)
            elif is_moe and share_moe_weights and idx == 1 and v in tensors:
                wv = next_vid(nxt_vid)
                tensors[wv] = split_weight_spec(tensors[v], g_new, g_old)
                ins.append(wv)
            else:
                ins.append(v)
        new_sh: ContractionShape | None = sh
        if sh is not None:
            new_m = sh.m if (is_moe and share_moe_weights) else max(1, sh.m // 2)
            new_sh = replace(sh, groups=g_new, m=new_m) if is_moe else replace(sh, m=new_m)
        outs: list[int] = []
        for v in o.outputs:
            if (nv := vmap.get(v)) is None:
                nv = next_vid(nxt_vid)
                vmap[v] = nv
                if (ts := tensors.get(v)) is not None:
                    ts2 = half_spec(ts)
                    if is_moe and share_moe_weights and ts2.restore_elems > 0:
                        ts2 = replace(
                            ts2, restore_elems=max(1, round(ts2.restore_elems * g_new / g_old))
                        )
                    if new_sh is not None and ts2.contraction is not None:
                        ts2 = replace(ts2, contraction=new_sh)
                    tensors[nv] = ts2
            outs.append(nv)
        out_ops.append(
            replace(
                o, name=f"{o.name}.{suffix}", inputs=tuple(ins), outputs=tuple(outs), shape=new_sh
            )
        )
    return MicrobatchClone(out_ops, c_ins, [vmap.get(v, v) for v in carry_out], vmap)


def interleave_slice(
    ops: Sequence[Op], mb0_ops: Sequence[Op], mb1_ops: Sequence[Op], lo: int, hi: int
) -> list[Node]:
    out: list[Node] = []
    start = lo
    for idx in range(lo, hi):
        if ops[idx].effectful:
            out.extend((*mb0_ops[start : idx + 1], *mb1_ops[start : idx + 1]))
            start = idx + 1
    if start < hi:
        out.extend((*mb0_ops[start:hi], *mb1_ops[start:hi]))
    return out


def guard_effectful(ops: Sequence[Op]) -> list[Op]:
    return [
        replace(o, attrs=FrozenMapping(dict(o.attrs.items()) | {"runtime_branch_guarded": True}))
        if o.effectful
        else o
        for o in ops
    ]


def mb_fold(
    fold: Fold,
    share_moe_weights: bool,
    tensors: dict[int, TensorSpec],
    nxt_vid: list[int],
    *,
    runtime_branch_guarded: bool = False,
) -> Fold:
    ops = [n for n in fold.body if isinstance(n, Op)]
    if len(ops) != len(fold.body) or not fold.carry_in:
        return fold
    if max((tensor_rows(tensors.get(v)) for o in ops for v in o.outputs), default=0) < 2:
        return fold
    mb0 = clone_microbatch(
        ops, fold.carry_in, fold.carry_out, "mb0", 0, share_moe_weights, tensors, nxt_vid
    )
    mb1 = clone_microbatch(
        ops, fold.carry_in, fold.carry_out, "mb1", 1, share_moe_weights, tensors, nxt_vid
    )
    mb0_ops = guard_effectful(mb0.ops) if runtime_branch_guarded else list(mb0.ops)
    mb1_ops = guard_effectful(mb1.ops) if runtime_branch_guarded else list(mb1.ops)
    first_moe = next((i for i, o in enumerate(ops) if share_moe_weights and is_shared_moe(o)), None)
    if first_moe is not None:
        pre_vids = set(fold.carry_in) | {v for o in ops[:first_moe] for v in o.outputs}
        joined: dict[int, int] = {}
        join_ops: list[Node] = []
        for idx in range(first_moe, len(ops)):
            if not is_shared_moe(ops[idx]):
                continue
            for p_idx, v in enumerate(ops[idx].inputs):
                if (
                    p_idx != 1
                    and v in pre_vids
                    and v in mb0.vmap
                    and v in mb1.vmap
                    and v not in joined
                ):
                    jv = next_vid(nxt_vid)
                    if v in tensors:
                        tensors[jv] = tensors[v]
                    joined[v] = jv
                    join_ops.append(
                        Op(
                            f"{ops[idx].name}.mb_join_{v}",
                            "mb_join",
                            OpRole.SYNC,
                            (mb0.vmap[v], mb1.vmap[v]),
                            (jv,),
                        )
                    )
            r0 = {mb0.vmap[v]: jv for v, jv in joined.items()}
            r1 = {mb1.vmap[v]: jv for v, jv in joined.items()}
            mb0_ops[idx] = replace(
                mb0_ops[idx], inputs=tuple(r0.get(v, v) for v in mb0_ops[idx].inputs)
            )
            mb1_ops[idx] = replace(
                mb1_ops[idx], inputs=tuple(r1.get(v, v) for v in mb1_ops[idx].inputs)
            )
        interleaved = (
            interleave_slice(ops, mb0_ops, mb1_ops, 0, first_moe)
            + join_ops
            + interleave_slice(ops, mb0_ops, mb1_ops, first_moe, len(ops))
        )
    else:
        interleaved = interleave_slice(ops, mb0_ops, mb1_ops, 0, len(ops))
    extra_outs: list[int] = []
    for ov in fold.outputs:
        nv = next_vid(nxt_vid)
        if ov in tensors:
            tensors[nv] = half_spec(tensors[ov])
        extra_outs.append(nv)
    return replace(
        fold,
        init=(*fold.init, *fold.init),
        carry_in=(*mb0.carry_in, *mb1.carry_in),
        carry_out=(*mb0.carry_out, *mb1.carry_out),
        outputs=(*fold.outputs, *extra_outs),
        body=tuple(interleaved),
    )


def microbatch_program(
    program: Program,
    factor: int = 2,
    *,
    share_moe_weights: bool = True,
    runtime_branch_guarded: bool = False,
) -> Program:
    """Split each Fold body into 2 interleaved microbatches for forward/forward engine overlap."""
    if factor == 1:
        return program
    if factor != 2:
        raise ValueError(f"microbatch_factor must be 1 or 2, got {factor}")
    tensors = dict(program.tensors.items())
    nxt_vid = [max(tensors, default=-1) + 1]
    nodes: list[Node] = [
        mb_fold(
            n,
            share_moe_weights,
            tensors,
            nxt_vid,
            runtime_branch_guarded=runtime_branch_guarded,
        )
        if isinstance(n, Fold)
        else n
        for n in program.nodes
    ]
    return replace(program, nodes=tuple(nodes), tensors=FrozenMapping(tensors))


def prepare_program(
    program: Program,
    *,
    chips: int,
    sequence_parallel: bool = False,
    microbatch_factor: int = 1,
    share_moe_weights: bool = True,
    runtime_branch_guarded: bool = False,
) -> Program:
    out = (
        sequence_parallel_program(program, chips) if (sequence_parallel and chips >= 2) else program
    )
    return (
        microbatch_program(
            out,
            microbatch_factor,
            share_moe_weights=share_moe_weights,
            runtime_branch_guarded=runtime_branch_guarded,
        )
        if microbatch_factor > 1
        else out
    )
