"""Generic input type inference and `where`-bound synthesis for canonical `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..mapping import render as render_mapping
from . import ir as sc
from .values import render_value_type

__all__ = [
    "METHOD_ONLY_OPS",
    "TYPED_METHOD_OPS",
    "InputTyping",
    "op_rust_name",
    "op_type_args",
    "pack_tuple",
]

TYPED_METHOD_OPS = frozenset(
    {
        "Transfer",
        "Contract",
        "Peer",
        "transfer::Gather",
        "transfer::Scatter",
    }
)
METHOD_ONLY_OPS = frozenset({"Add", "SwiGlu", "Normalize"})


def op_rust_name(op: sc.Op) -> str:
    """Qualifies indexed transfer `Gather`/`Scatter` without altering legacy unit `Scatter`."""
    if op.op in ("Gather", "Scatter") and any(isinstance(p, sc.TensorParam) for p in op.params):
        return f"transfer::{op.op}"
    return op.op


def pack_tuple(items: tuple[str, ...]) -> str:
    """Packs Rust tuple elements (`()`, `a`, or `(a, b)`)."""
    return "()" if not items else items[0] if len(items) == 1 else f"({', '.join(items)})"


def op_type_args(
    op: sc.Op,
    values: PyMapping[sc.ValId, sc.ValueType],
    val_type: PyMapping[sc.ValId, str],
    rescaled: PyMapping[tuple[str, int], str],
) -> tuple[str, ...]:
    """Computes Rust generic type arguments for `op` (`params`, `Dst`, and `method`)."""
    rust_op = op_rust_name(op)
    p_args: list[str] = []
    contract_fmt: str | None = None
    for param in op.params:
        match param:
            case sc.AxisParam(axis=sym):
                p_args.append(sym.symbol)
            case sc.MappingParam(mapping=m):
                p_args.append(render_mapping(m))
            case sc.TensorParam(tensor=t):
                matched = next((val_type[v] for v in op.outs if values[v] == t), None)
                p_args.append(matched if matched is not None else render_value_type(t, rescaled))
            case sc.TupleParam(items=items):
                rendered = tuple(
                    next(
                        (val_type[v] for v in op.outs if values[v] == item),
                        render_value_type(item, rescaled),
                    )
                    for item in items
                )
                p_args.append(pack_tuple(rendered))
            case sc.IntParam(value=v):
                p_args.append(str(v))
            case sc.ScalarParam(scalar=s):
                p_args.append(s.value)
            case sc.FormatParam(format=f):
                if rust_op == "Contract":
                    contract_fmt = f.value
                else:
                    p_args.append(f.value)
    m_rust = op.method.format_rust()
    has_dst_param = any(isinstance(p, sc.TensorParam | sc.TupleParam) for p in op.params)
    if rust_op in TYPED_METHOD_OPS:
        if not has_dst_param and op.outs:
            p_args.append(pack_tuple(tuple(val_type[v] for v in op.outs)))
        if rust_op == "Contract" and contract_fmt is not None:
            if not m_rust.startswith("Direct<") or not m_rust.endswith(">"):
                msg = f"unsupported Contract format method {m_rust} with {contract_fmt}"
                raise RuntimeError(msg)
            p_args.append(f"{m_rust[:-1]}, {contract_fmt}>")
        else:
            p_args.append(m_rust)
    elif rust_op in METHOD_ONLY_OPS:
        if m_rust != "Direct<Main>":
            p_args.append(m_rust)
    elif rust_op in ("Scale", "Encode", "Magnitude"):
        if m_rust != "Direct<Main>":
            msg = f"unrepresentable non-default method {m_rust} for {rust_op}"
            raise RuntimeError(msg)
    elif has_dst_param and m_rust != "Direct<Main>":
        p_args.append(m_rust)
    else:
        default_m = (
            "Tdma"
            if (rust_op == "Scatter" and not op.params)
            else "Direct<Sub>"
            if rust_op == "Zero"
            else "Direct<Main>"
        )
        if m_rust != default_m:
            p_args.append(m_rust)
    return tuple(p_args)


@dataclass(frozen=True, slots=True)
class InputTyping:
    """Inferred generic input params `I0..In` and required `Op`/`DescribeOp` `where` bounds."""

    type_params: tuple[str, ...]
    val_type: PyMapping[sc.ValId, str]
    param_bounds: tuple[str, ...]
    op_bounds: tuple[str, ...]

    @classmethod
    def of(
        cls,
        schedule: sc.ScheduleIr,
        val_alias: PyMapping[sc.ValId, str],
        rescaled: PyMapping[tuple[str, int], str],
    ) -> InputTyping:
        parent = {v: v for v in schedule.values}

        def find(v: sc.ValId) -> sc.ValId:
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        def union(a: sc.ValId, b: sc.ValId) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        concrete_roots: set[sc.ValId] = set()
        single_vals: set[sc.ValId] = set(schedule.outputs)
        count_vals: list[sc.ValId] = []

        def scan_classes(stmts: tuple[sc.Stmt, ...]) -> None:
            for st in stmts:
                match st:
                    case sc.Empty(out=vid):
                        concrete_roots.add(vid)
                    case sc.Op(args=args, outs=outs, aliases=aliases):
                        single_vals.update(outs)
                        for a in args:
                            if isinstance(a, sc.Idx) and isinstance(a.index, sc.Count):
                                count_vals.append(a.index.value)
                        for arg_i, out_i in aliases:
                            arg = args[arg_i]
                            if isinstance(arg, sc.Val):
                                union(arg.val, outs[out_i])
                                single_vals.add(arg.val)
                    case sc.Fold(start=start, end=end, carries=carries, body=body):
                        for b in (start, end):
                            if isinstance(b, sc.Count):
                                count_vals.append(b.value)
                        for c in carries:
                            for v in (c.param, c.result, c.out):
                                union(c.init, v)
                            single_vals.add(c.init)
                        scan_classes(body)
                    case sc.Branch(inputs=inps, merges=merges, then_body=tb, else_body=eb):
                        for idx, m in enumerate(merges):
                            union(m.then_val, m.else_val)
                            union(m.then_val, m.out)
                            if idx < len(inps):
                                union(inps[idx], m.out)
                            single_vals.add(m.out)
                        scan_classes(tb)
                        scan_classes(eb)

        scan_classes(schedule.body)
        pinned = {find(v) for v in concrete_roots}
        single_roots = {find(v) for v in single_vals}
        count_roots = {find(v) for v in count_vals}
        root_inputs: dict[sc.ValId, list[int]] = {}
        for idx, vid in enumerate(schedule.inputs):
            root_inputs.setdefault(find(vid), []).append(idx)

        root_param: dict[sc.ValId, str] = {}
        type_params: list[str] = []
        param_bounds: list[str] = []
        for idx, vid in enumerate(schedule.inputs):
            root = find(vid)
            if root in pinned or len(root_inputs[root]) != 1:
                continue
            pname = f"I{idx}"
            root_param[root] = pname
            type_params.append(pname)
            trait = "SingleTensor" if root in single_roots else "TensorDesc"
            if root in count_roots:
                trait = f"{trait} + CountCarrier"
            param_bounds.append(f"{pname}: {trait}")

        generic_set = frozenset(type_params)
        val_type = {v: root_param.get(find(v), f"mapping::{val_alias[v]}") for v in schedule.values}
        bounds: list[str] = []
        seen_bounds: set[str] = set()
        for cv in count_vals:
            cb = f"S: CountRange<{val_type[cv]}>"
            if cb not in seen_bounds:
                seen_bounds.add(cb)
                bounds.append(cb)

        def scan_bounds(stmts: tuple[sc.Stmt, ...]) -> None:
            for st in stmts:
                match st:
                    case sc.Empty():
                        pass
                    case sc.Op(args=args, outs=outs, aliases=aliases):
                        touched = any(
                            val_type[a.val] in generic_set for a in args if isinstance(a, sc.Val)
                        ) or any(val_type[v] in generic_set for v in outs)
                        if not touched:
                            continue
                        targs = op_type_args(st, schedule.values, val_type, rescaled)
                        rust_op = op_rust_name(st)
                        op_ty = f"{rust_op}<{', '.join(targs)}>" if targs else rust_op
                        aliased = frozenset(arg_i for arg_i, _ in aliases)
                        lifetimes: list[str] = []
                        arg_tys: list[str] = []
                        for idx, a in enumerate(args):
                            if isinstance(a, sc.Idx):
                                arg_tys.append("usize")
                            elif isinstance(a, sc.ScalarArg):
                                arg_tys.append("f32")
                            elif idx in aliased:
                                arg_tys.append(val_type[a.val])
                            else:
                                lt = f"'{chr(ord('a') + len(lifetimes))}"
                                lifetimes.append(lt)
                                arg_tys.append(f"&{lt} {val_type[a.val]}")
                        raw = pack_tuple(tuple(arg_tys))
                        out_ty = pack_tuple(tuple(val_type[v] for v in outs))
                        hrtb = f"for<{', '.join(lifetimes)}> " if lifetimes else ""
                        bound = (
                            f"{op_ty}: {hrtb}Op<{raw}, Output = {out_ty}> + {hrtb}DescribeOp<{raw}>"
                        )
                        if bound not in seen_bounds:
                            seen_bounds.add(bound)
                            bounds.append(bound)
                    case sc.Fold(body=body):
                        scan_bounds(body)
                    case sc.Branch(then_body=tb, else_body=eb):
                        scan_bounds(tb)
                        scan_bounds(eb)

        scan_bounds(schedule.body)
        return cls(tuple(type_params), val_type, tuple(param_bounds), tuple(bounds))
