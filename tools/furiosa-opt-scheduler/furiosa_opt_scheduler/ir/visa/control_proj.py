"""Projection of dynamic VISA `For` and `Branch` control bodies per single-origin `OpId`."""

from __future__ import annotations

from .. import work
from . import schema as vs
from .arms import for_static_trips
from .control import (
    Binary,
    Body,
    Branch,
    Const,
    ControlNode,
    Expr,
    Loop,
    PrefixScale,
    RawTile,
    Read,
    Select,
    Var,
    Widen,
    parse_expr,
)
from .lower import lower_op
from .meta import extract_origin

__all__ = ["project_control"]


def project_control(
    stmts: tuple[vs.RawStatement, ...], fn_name: str, chips: int
) -> dict[str, Body]:
    """Extracts ordered dynamic control bodies per single-origin `op:{id}` scope."""
    views: dict[int, tuple[int, Expr]] = {}
    reads: dict[int, Read] = {}
    op_seq: dict[str, list[ControlNode]] = {}
    has_dyn: set[str] = set()

    def trace_alias(src: int | None, var: int | None, tiles: tuple[RawTile, ...]) -> None:
        if src is None or var is None:
            return
        root, offset = views.get(src, (src, Const(0)))
        for tile in tiles:
            if (st := parse_expr(tile.start)) is not None:
                is_zero = isinstance(offset, Const) and offset.value == 0
                offset = st if is_zero else Binary("Add", offset, st)
        views[var] = (root, offset)

    def trace_read(st: vs.RawScalarFromTensor) -> Read | None:
        if st.var is None or st.tensor is None:
            return None
        root, idx = views.get(st.tensor, (st.tensor, Const(0)))
        lim = st.limit if st.limit is not None else (1 << 31) - 1
        rd = Read(st.var, root, idx, lim)
        reads[st.var] = rd
        return rd

    def build_sub(body: tuple[vs.RawStatement, ...]) -> tuple[Body, set[str]]:
        nodes: list[ControlNode] = []
        origs: set[str] = set()
        for stmt in body:
            orig, _ = extract_origin(stmt.metadata, fn_name, None)
            match stmt.kind:
                case vs.RawAlias(src=s, var=v, tiles=ts):
                    trace_alias(s, v, ts)
                case vs.RawScalarFromTensor() as sft:
                    if (rd := trace_read(sft)) is not None:
                        nodes.append(rd)
                case vs.RawTensorOpStmt(ops=ops) if len(ops) == 1:
                    tag, op = next(iter(ops.items()))
                    out_v = op.output_var()
                    if (
                        tag is vs.VisaOpKind.LOW_LEVEL_RESHAPE
                        and op.input is not None
                        and out_v is not None
                    ):
                        views[out_v] = views.get(op.input, (op.input, Const(0)))
                    low = lower_op(tag, op, orig, chips)
                    if low.items:
                        if (
                            tag is vs.VisaOpKind.DMA_GATHER
                            and op.prefix is not None
                            and op.prefix.lengths is not None
                            and op.prefix.sparse is not None
                            and op.prefix.lengths_shape is not None
                            and len(low.items) == 1
                            and isinstance(low.items[0], work.Hbm)
                        ):
                            root, row_e = views.get(
                                op.prefix.lengths, (op.prefix.lengths, Const(0))
                            )
                            lmap = op.prefix.lengths_shape.mappings.get("InSlice")
                            cnt = lmap.active_size() if lmap is not None else 1
                            cap = max(1, op.prefix.sparse.allocated())
                            off = parse_expr(op.prefix.offset) or Const(0)
                            nodes.append(PrefixScale(low.items[0], root, row_e, cnt, cap, off))
                        else:
                            nodes.extend(low.items)
                        if orig != fn_name:
                            origs.add(orig)
                case vs.RawFor() as lp:
                    sub, sub_o = build_sub(lp.inner)
                    origs.update(sub_o)
                    st_trips = for_static_trips(lp)
                    lo_e, hi_e = parse_expr(lp.begin), parse_expr(lp.end)
                    lo = lo_e.value if isinstance(lo_e, Const) else 0
                    hi = hi_e.value if isinstance(hi_e, Const) else (st_trips or 0)
                    ext = None if st_trips is not None else parse_expr(lp.extent)
                    if sub:
                        nodes.append(Loop(lp.variable or 0, lo, hi, ext, sub))
                case vs.RawBranch() as br:
                    y_n, y_o = build_sub(br.then_branch)
                    n_n, n_o = build_sub(br.else_branch)
                    origs.update(y_o | n_o)
                    if (cond := parse_expr(br.condition)) is not None and (y_n or n_n):
                        nodes.append(Branch(cond, y_n, n_n))
                case _:
                    pass
        return tuple(nodes), origs

    def scan(body: tuple[vs.RawStatement, ...]) -> None:
        for stmt in body:
            orig, _ = extract_origin(stmt.metadata, fn_name, None)
            match stmt.kind:
                case vs.RawAlias(src=s, var=v, tiles=ts):
                    trace_alias(s, v, ts)
                case vs.RawScalarFromTensor() as sft:
                    trace_read(sft)
                case vs.RawTensorOpStmt(ops=ops) if len(ops) == 1:
                    tag, op = next(iter(ops.items()))
                    out_v = op.output_var()
                    if (
                        tag is vs.VisaOpKind.LOW_LEVEL_RESHAPE
                        and op.input is not None
                        and out_v is not None
                    ):
                        views[out_v] = views.get(op.input, (op.input, Const(0)))
                    low = lower_op(tag, op, orig, chips)
                    if low.items and orig != fn_name:
                        op_seq.setdefault(orig, []).extend(low.items)
                case vs.RawFor() as lp:
                    if for_static_trips(lp) is None:
                        sub, sub_o = build_sub(lp.inner)
                        if len(sub_o) == 1:
                            only = next(iter(sub_o))
                            lo_e, hi_e = parse_expr(lp.begin), parse_expr(lp.end)
                            lo = lo_e.value if isinstance(lo_e, Const) else 0
                            hi = hi_e.value if isinstance(hi_e, Const) else 0
                            if (ext := parse_expr(lp.extent)) is not None:
                                op_seq.setdefault(only, []).append(
                                    Loop(lp.variable or 0, lo, hi, ext, sub)
                                )
                                has_dyn.add(only)
                                continue
                    scan(lp.inner)
                case vs.RawBranch() as br:
                    y_n, y_o = build_sub(br.then_branch)
                    n_n, n_o = build_sub(br.else_branch)
                    both = y_o | n_o
                    if len(both) == 1 and (cond := parse_expr(br.condition)) is not None:
                        only = next(iter(both))
                        op_seq.setdefault(only, []).append(Branch(cond, y_n, n_n))
                        has_dyn.add(only)
                    else:
                        scan(br.then_branch)
                        scan(br.else_branch)
                case _:
                    pass

    def free_vars(nodes: Body) -> tuple[int, ...]:
        found: list[int] = []

        def w_e(e: Expr, bound: frozenset[int]) -> None:
            match e:
                case Const():
                    pass
                case Var(id=vid):
                    if vid not in bound and vid not in found:
                        found.append(vid)
                case Widen(value=v):
                    w_e(v, bound)
                case Binary(left=l, right=r):
                    w_e(l, bound)
                    w_e(r, bound)
                case Select(test=t, yes=y, no=n):
                    w_e(t, bound)
                    w_e(y, bound)
                    w_e(n, bound)

        def w_b(bs: Body, bound: frozenset[int]) -> None:
            cur = bound
            for nd in bs:
                match nd:
                    case Read(var=v, index=idx):
                        w_e(idx, cur)
                        cur = cur | {v}
                    case Loop(var=v, extent=ext, body=inner):
                        if ext is not None:
                            w_e(ext, cur)
                        w_b(inner, cur | {v})
                    case Branch(test=t, yes=y, no=n):
                        w_e(t, cur)
                        w_b(y, cur)
                        w_b(n, cur)
                    case PrefixScale(row=r, offset=off):
                        w_e(r, cur)
                        w_e(off, cur)
                    case _:
                        pass

        w_b(nodes, frozenset())
        return tuple(found)

    scan(stmts)
    out: dict[str, Body] = {}
    for orig in has_dyn:
        seq = tuple(op_seq.get(orig, ()))
        prefix = tuple(reads[v] for v in free_vars(seq) if v in reads)
        out[orig] = (*prefix, *seq)
    return out
