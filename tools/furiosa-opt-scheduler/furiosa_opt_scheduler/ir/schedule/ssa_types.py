"""Generic input type inference and `where`-bound synthesis for `unquote_ssa`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from . import ssa
from .ssa import SsaSchedule, SsaStep, ValId
from .terms import OpKind

__all__ = ["InputTyping", "fold_moves", "is_moved_arg", "op_type_args", "pack_items", "val_uses"]

TYPED_DST_KINDS = frozenset({OpKind.TRANSFER, OpKind.CONTRACT, OpKind.TILE_LOAD})


def is_moved_arg(
    step: ssa.OpStep, arg_idx: int, val: ValId, move_map: PyMapping[ValId, ValId]
) -> bool:
    """Returns `True` iff tensor argument `arg_idx` (`val`) is passed by value into `step`."""
    return (val in move_map and move_map[val] in step.outs) or (
        OpKind.parse(step.op) is OpKind.TILE_STORE and arg_idx == 0
    )


def pack_items(items: tuple[str, ...]) -> str:
    """Packs Rust tuple elements (`()`, `a`, or `(a, b)`)."""
    return "()" if not items else items[0] if len(items) == 1 else f"({', '.join(items)})"


def val_uses(steps: tuple[SsaStep, ...]) -> dict[ValId, int]:
    """Counts total references to each `ValId` across `steps`."""
    counts: dict[ValId, int] = {}
    for st in steps:
        match st:
            case ssa.OpStep():
                for a in st.args:
                    if isinstance(a, ssa.TensorRef):
                        counts[a.val] = counts.get(a.val, 0) + 1
            case ssa.FoldStep():
                for c in st.carries:
                    counts[c.init] = counts.get(c.init, 0) + 1
                for k, v in val_uses(st.body).items():
                    counts[k] = counts.get(k, 0) + v
            case ssa.BranchStep():
                for v in st.inputs:
                    counts[v] = counts.get(v, 0) + 1
                for k, v in val_uses((*st.then_body, *st.else_body)).items():
                    counts[k] = counts.get(k, 0) + v
    return counts


def fold_moves(step: ssa.FoldStep) -> dict[ValId, ValId]:
    """Identifies single-use carry params moved directly into their updating op."""
    uses = val_uses(step.body)
    return {c.param: c.result for c in step.carries if uses.get(c.param, 0) == 1}


def op_type_args(step: ssa.OpStep, val_type: PyMapping[ValId, str]) -> tuple[str, ...]:
    """Computes Rust generic type arguments for `step` from its `OpKind` and `const_args`."""
    const_vals = tuple(v for _, v in step.const_args)
    dst_vals = tuple(val_type[v] for v in step.outs)
    dst_ty = () if not dst_vals else (pack_items(dst_vals),)
    match OpKind.parse(step.op):
        case OpKind.TRANSFER | OpKind.CONTRACT | OpKind.TILE_LOAD:
            return (*const_vals, *dst_ty, step.method.format_rust())
        case OpKind.TILE_STORE:
            return (*const_vals, step.method.format_rust())
        case OpKind.OTHER:
            return const_vals


@dataclass(frozen=True, slots=True)
class InputTyping:
    """Inferred generic input parameters `I0..In` and required `Op`/`DescribeOp` `where` bounds."""

    type_params: tuple[str, ...]
    val_type: PyMapping[ValId, str]
    param_bounds: tuple[str, ...]
    op_bounds: tuple[str, ...]

    @classmethod
    def of(
        cls,
        schedule: SsaSchedule,
        val_alias: PyMapping[ValId, str],
        produced: frozenset[ValId],
    ) -> InputTyping:
        parent = {v: v for v in schedule.tensors}

        def find(v: ValId) -> ValId:
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        def union(a: ValId, b: ValId) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        concrete_roots: set[ValId] = set()
        op_out_vals: set[ValId] = set()

        def scan_classes(steps: tuple[SsaStep, ...]) -> None:
            for st in steps:
                match st:
                    case ssa.OpStep():
                        op_out_vals.update(st.outs)
                        if st.op == "Empty" or OpKind.parse(st.op) in TYPED_DST_KINDS:
                            concrete_roots.update(st.outs)
                    case ssa.FoldStep():
                        for c in st.carries:
                            for v in (c.param, c.result, c.out):
                                union(c.init, v)
                            if c.init not in produced:
                                concrete_roots.add(c.init)
                        scan_classes(st.body)
                    case ssa.BranchStep():
                        for m in st.merges:
                            union(m.then_val, m.else_val)
                            union(m.then_val, m.out)
                        scan_classes((*st.then_body, *st.else_body))

        scan_classes(schedule.body)
        pinned = {find(v) for v in concrete_roots}
        out_roots = {find(v) for v in op_out_vals}
        root_inputs: dict[ValId, list[int]] = {}
        for idx, vid in enumerate(schedule.inputs):
            root_inputs.setdefault(find(vid), []).append(idx)

        root_param: dict[ValId, str] = {}
        type_params: list[str] = []
        param_bounds: list[str] = []
        for idx, vid in enumerate(schedule.inputs):
            root = find(vid)
            if root in pinned or len(root_inputs[root]) != 1:
                continue
            pname = f"I{idx}"
            root_param[root] = pname
            type_params.append(pname)
            trait = "SingleTensor" if root in out_roots else "TensorDesc"
            param_bounds.append(f"{pname}: {trait}")

        generic_set = frozenset(type_params)
        val_type = {
            v: root_param.get(find(v), f"mapping::{val_alias[v]}") for v in schedule.tensors
        }
        bounds: list[str] = []
        seen_bounds: set[str] = set()

        def scan_bounds(steps: tuple[SsaStep, ...], moves: PyMapping[ValId, ValId]) -> None:
            for st in steps:
                match st:
                    case ssa.OpStep():
                        if st.op == "Empty":
                            continue
                        touched = any(
                            val_type[a.val] in generic_set
                            for a in st.args
                            if isinstance(a, ssa.TensorRef)
                        ) or any(val_type[v] in generic_set for v in st.outs)
                        if not touched:
                            continue
                        targs = op_type_args(st, val_type)
                        op_ty = f"{st.op}<{', '.join(targs)}>" if targs else st.op
                        lifetimes: list[str] = []
                        arg_tys: list[str] = []
                        for idx, a in enumerate(st.args):
                            if isinstance(a, ssa.IndexRef):
                                arg_tys.append("usize")
                            elif is_moved_arg(st, idx, a.val, moves):
                                arg_tys.append(val_type[a.val])
                            else:
                                lt = f"'{chr(ord('a') + len(lifetimes))}"
                                lifetimes.append(lt)
                                arg_tys.append(f"&{lt} {val_type[a.val]}")
                        raw = pack_items(tuple(arg_tys))
                        out_ty = pack_items(tuple(val_type[v] for v in st.outs))
                        hrtb = f"for<{', '.join(lifetimes)}> " if lifetimes else ""
                        b = f"{op_ty}: {hrtb}Op<{raw}, Output = {out_ty}> + {hrtb}DescribeOp<{raw}>"
                        if b not in seen_bounds:
                            seen_bounds.add(b)
                            bounds.append(b)
                    case ssa.FoldStep():
                        scan_bounds(st.body, fold_moves(st))
                    case ssa.BranchStep():
                        scan_bounds((*st.then_body, *st.else_body), moves)

        scan_bounds(schedule.body, {})
        return cls(tuple(type_params), val_type, tuple(param_bounds), tuple(bounds))
