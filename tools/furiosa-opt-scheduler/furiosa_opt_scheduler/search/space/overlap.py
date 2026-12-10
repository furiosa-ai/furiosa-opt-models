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
    tensor_rows,
)


class MicrobatchClone(NamedTuple):
    ops: list[Op]
    carry_in: list[int]
    carry_out: list[int]


def split_weight_spec(ts: TensorSpec, new_g: int, old_g: int) -> TensorSpec:
    if old_g <= 0 or new_g == old_g:
        return ts
    frac = new_g / old_g
    axes = dict(ts.axes.items())
    if "G" in axes:
        axes["G"] = new_g
    nb = max(1, round(ts.nbytes * frac)) if ts.nbytes > 0 else ts.nbytes
    wb = max(1, round(ts.weight_bytes * frac)) if ts.weight_bytes > 0 else ts.weight_bytes
    return replace(ts, axes=FrozenMapping(axes), nbytes=nb, weight_bytes=wb)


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
        nv = nxt_vid[0]
        nxt_vid[0] += 1
        if cv in tensors:
            tensors[nv] = half_spec(tensors[cv])
        vmap[cv] = nv
        c_ins.append(nv)
    out_ops: list[Op] = []
    for o in ops:
        sh = o.shape
        is_moe = o.role == OpRole.PROJ and sh is not None and sh.groups > 1
        g_old = sh.groups if (is_moe and sh is not None) else 1
        g_new = (
            (math.ceil(g_old / 2) if half_idx == 0 else max(1, g_old - math.ceil(g_old / 2)))
            if (is_moe and share_moe_weights and g_old >= 2)
            else g_old
        )
        ins: list[int] = []
        for idx, v in enumerate(o.inputs):
            if v in vmap:
                ins.append(vmap[v])
            elif v in internal:
                nv = nxt_vid[0]
                nxt_vid[0] += 1
                if v in tensors:
                    tensors[nv] = half_spec(tensors[v])
                vmap[v] = nv
                ins.append(nv)
            elif is_moe and share_moe_weights and idx == 1 and v in tensors:
                wv = nxt_vid[0]
                nxt_vid[0] += 1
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
            nv = vmap.get(v)
            if nv is None:
                nv = nxt_vid[0]
                nxt_vid[0] += 1
                vmap[v] = nv
                if (ts := tensors.get(v)) is not None:
                    ts2 = half_spec(ts)
                    if is_moe and share_moe_weights and ts2.restore_elems > 0:
                        re = max(1, round(ts2.restore_elems * g_new / g_old))
                        ts2 = replace(ts2, restore_elems=re)
                    if new_sh is not None and ts2.contraction is not None:
                        ts2 = replace(ts2, contraction=new_sh)
                    tensors[nv] = ts2
            outs.append(nv)
        out_ops.append(
            replace(
                o, name=f"{o.name}.{suffix}", inputs=tuple(ins), outputs=tuple(outs), shape=new_sh
            )
        )
    return MicrobatchClone(out_ops, c_ins, [vmap.get(v, v) for v in carry_out])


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
    if runtime_branch_guarded:
        mb0 = MicrobatchClone(
            [
                replace(
                    o, attrs=FrozenMapping(dict(o.attrs.items()) | {"runtime_branch_guarded": True})
                )
                if o.effectful
                else o
                for o in mb0.ops
            ],
            mb0.carry_in,
            mb0.carry_out,
        )
        mb1 = MicrobatchClone(
            [
                replace(
                    o, attrs=FrozenMapping(dict(o.attrs.items()) | {"runtime_branch_guarded": True})
                )
                if o.effectful
                else o
                for o in mb1.ops
            ],
            mb1.carry_in,
            mb1.carry_out,
        )
    # Interleave microbatches across effectful collective segments for ping-pong overlap.
    interleaved: list[Node] = []
    start = 0
    for idx, o in enumerate(ops):
        if o.effectful:
            interleaved.extend(mb0.ops[start : idx + 1])
            interleaved.extend(mb1.ops[start : idx + 1])
            start = idx + 1
    if start < len(ops):
        interleaved.extend(mb0.ops[start:])
        interleaved.extend(mb1.ops[start:])
    extra_outs: list[int] = []
    for ov in fold.outputs:
        nv = nxt_vid[0]
        nxt_vid[0] += 1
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
