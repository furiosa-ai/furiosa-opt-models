"""Sequence-parallel graph transformation (allreduce -> RS_bf16 + M/chips + AG_fp8)."""

from __future__ import annotations

from dataclasses import replace

from ...ir.program import (
    Fold,
    FrozenMapping,
    Node,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
    dtype_bytes,
)


def tensor_rows(ts: TensorSpec | None) -> int:
    if ts is None:
        return 0
    for key in ("Rows", "M", "B"):
        if key in ts.axes and ts.axes[key] > 0:
            return ts.axes[key]
    return 0


def tensor_width(ts: TensorSpec | None) -> int:
    if ts is None:
        return 0
    r = tensor_rows(ts)
    if r > 0 and len(ts.axes) >= 2:
        prod = 1
        for k, v in ts.axes.items():
            if k not in ("Rows", "M", "B") and v > 0:
                prod *= v
        if prod > 0:
            return prod
    return max(0, round(ts.nbytes / (max(1, r) * max(0.5, dtype_bytes(ts.dtype)))))


def scale_rows_spec(ts: TensorSpec, new_rows: int, old_rows: int) -> TensorSpec:
    if old_rows <= 0 or new_rows <= 0 or new_rows == old_rows:
        return ts
    ratio = new_rows / old_rows
    axes = dict(ts.axes.items())
    for key in ("Rows", "M", "B"):
        if axes.get(key) == old_rows:
            axes[key] = new_rows
            break
    nb = max(1, round(ts.nbytes * ratio)) if ts.nbytes > 0 else ts.nbytes
    mc = max(1, round(ts.macs * ratio)) if ts.macs > 0 else ts.macs
    sh = (
        replace(ts.contraction, m=new_rows)
        if (ts.contraction and ts.contraction.m == old_rows)
        else ts.contraction
    )
    return replace(ts, axes=FrozenMapping(axes), nbytes=nb, macs=mc, contraction=sh)


def half_spec(ts: TensorSpec) -> TensorSpec:
    r = tensor_rows(ts)
    if r >= 2:
        return scale_rows_spec(ts, max(1, r // 2), r)
    return replace(ts, nbytes=max(1, ts.nbytes // 2)) if ts.nbytes >= 2 else ts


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


def is_sp_proj(
    op: Op, carry_w: int, cons: dict[int, list[Op]], tensors: dict[int, TensorSpec]
) -> bool:
    sh = op.shape
    if sh is None or sh.groups != 1:
        return False
    if carry_w > 0 and sh.n == carry_w:
        return True
    if sh.n > 512 or not op.outputs or not (cs := cons.get(op.outputs[0], ())):
        return False
    for c in cs:
        if c.role == OpRole.PROJ:
            if c.shape is None or c.shape.groups > 1 or c.shape.n != carry_w:
                return False
        elif c.role in (OpRole.ADD, OpRole.VE):
            if not any(tensor_width(tensors.get(v)) == carry_w for v in c.inputs):
                return False
        else:
            return False
    return True


def sp_fold(
    fold: Fold,
    chips: int,
    tensors: dict[int, TensorSpec],
    nxt_vid: list[int],
    *,
    slab_min_rows: int | None = None,
    partial_dtype: str = "bf16",
) -> Fold:
    ops = [n for n in fold.body if isinstance(n, Op)]
    if len(ops) != len(fold.body) or not fold.carry_in:
        return fold
    if any(o.attrs.get("collective") in ("reduce_scatter", "all_gather") for o in ops):
        return fold
    if not any(
        o.role == OpRole.PCIE and o.attrs.get("collective", "allreduce") == "allreduce" for o in ops
    ):
        return fold
    c0 = tensors.get(fold.carry_in[0])
    rows = tensor_rows(c0)
    if rows < 1 or (rows < chips and slab_min_rows is None):
        return fold
    min_r = (2 * chips) if slab_min_rows is None else max(chips, slab_min_rows)
    sp_rows, carry_w = max(1, rows // chips), tensor_width(c0)
    cons: dict[int, list[Op]] = {}
    for o in ops:
        for v in o.inputs:
            cons.setdefault(v, []).append(o)
    sp_vids: set[int] = set(fold.carry_in)
    sp_ops: set[str] = set()
    ar_ops: set[str] = set()
    for o in ops:
        if o.role == OpRole.PCIE and o.attrs.get("collective", "allreduce") == "allreduce":
            ar_ops.add(o.name)
            sp_vids.update(o.outputs)
            continue
        act_ins = (o.inputs[0],) if (o.role == OpRole.PROJ and o.inputs) else o.inputs
        if not act_ins or not all(v in sp_vids for v in act_ins):
            continue
        out0 = tensors.get(o.outputs[0]) if o.outputs else None
        if out0 is not None and tensor_rows(out0) not in (0, rows):
            continue
        if o.role in (OpRole.NORM, OpRole.ADD, OpRole.VE, OpRole.ACT, OpRole.QUANT):
            oc = cons.get(o.outputs[0], ()) if o.outputs else ()
            if any(c.role == OpRole.PROJ and c.shape and c.shape.groups > 1 for c in oc):
                continue
            sp_ops.add(o.name)
            sp_vids.update(o.outputs)
        elif o.role == OpRole.PROJ and is_sp_proj(o, carry_w, cons, tensors):
            sp_ops.add(o.name)
            sp_vids.update(o.outputs)
    if not sp_ops or not ar_ops:
        return fold
    ag_map: dict[int, int] = {}
    new_body: list[Node] = []
    for o in ops:
        if o.name in ar_ops:
            attrs = dict(o.attrs.items())
            attrs["collective"] = "reduce_scatter"
            attrs.setdefault("slab_min_rows", min_r)
            attrs.setdefault("partial_dtype", partial_dtype)
            new_body.append(replace(o, attrs=FrozenMapping(attrs)))
            continue
        if o.name in sp_ops:
            sh = replace(o.shape, m=sp_rows) if (o.shape and o.shape.m == rows) else o.shape
            new_body.append(replace(o, shape=sh))
            for ov in o.outputs:
                if any(c.name not in sp_ops and c.name not in ar_ops for c in cons.get(ov, ())):
                    if ov not in ag_map and (orig := tensors.get(ov)) is not None:
                        ag_v = nxt_vid[0]
                        nxt_vid[0] += 1
                        ag_b = max(1, round(orig.nbytes / max(0.5, dtype_bytes(orig.dtype))))
                        tensors[ag_v] = TensorSpec(
                            ag_v,
                            f"{orig.name}_ag",
                            Space.DM,
                            "fp8",
                            orig.axes,
                            ag_b,
                            comm_chips=chips,
                        )
                        ag_map[ov] = ag_v
                        ag_op = Op(
                            f"{o.name}.ag_fp8",
                            "all_gather",
                            OpRole.PCIE,
                            (ov,),
                            (ag_v,),
                            True,
                            None,
                            FrozenMapping({"collective": "all_gather", "slab_min_rows": min_r}),
                        )
                        new_body.append(ag_op)
            continue
        new_body.append(replace(o, inputs=tuple(ag_map.get(v, v) for v in o.inputs)))
    for v in sp_vids:
        if (ts := tensors.get(v)) is not None:
            tensors[v] = scale_rows_spec(ts, sp_rows, rows)
    return replace(fold, body=tuple(new_body))


def sequence_parallel_program(
    program: Program,
    chips: int,
    *,
    slab_min_rows: int | None = None,
    partial_dtype: str = "bf16",
) -> Program:
    """Rewrite Fold allreduce + token-wise residual chains into RS_bf16 + M/chips + AG_fp8."""
    if chips < 2:
        return program
    tensors = dict(program.tensors.items())
    nxt_vid = [max(tensors, default=-1) + 1]
    nodes: list[Node] = [
        sp_fold(
            n,
            chips,
            tensors,
            nxt_vid,
            slab_min_rows=slab_min_rows,
            partial_dtype=partial_dtype,
        )
        if isinstance(n, Fold)
        else n
        for n in program.nodes
    ]
    return replace(program, nodes=tuple(nodes), tensors=FrozenMapping(tensors))
