"""Mapping extent algebra (`allocated`, `logical`, `trips`, `rescale`)."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from typing import TYPE_CHECKING, assert_never

if TYPE_CHECKING:
    from .nodes import Mapping, MappingNode

__all__ = [
    "allocated", "axis_sizes", "coalesced_run", "contiguous_run", "logical", "rescale", "trips",
]  # fmt: skip


def axis_sizes(node: MappingNode) -> dict[str, int]:
    """Collects `{symbol: max_size}` from all sized `Symbol` leaves in `node`."""
    from .nodes import Pair, Shift, Symbol, UnaryMapping

    out, stack = dict[str, int](), [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Symbol) and cur.size > 0:
            out[cur.symbol] = max(out.get(cur.symbol, 0), cur.size)
        elif isinstance(cur, Pair):
            stack.extend((cur.right, cur.left))
        elif isinstance(cur, UnaryMapping | Shift):
            stack.append(cur.inner if isinstance(cur, UnaryMapping) else cur.axis)
    return out


def allocated(node: MappingNode, sizes: PyMapping[str, int] | None = None) -> int:
    """Evaluates padded physical allocation extent."""
    from .nodes import At, Broadcast, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol

    def eval_node(cur: MappingNode) -> int:
        match cur:
            case Symbol(symbol=sym, size=sz):
                return sizes.get(sym, sz) if sizes else sz
            case Stride(inner=inner, stride=n):
                return (v + n - 1) // n if (v := eval_node(inner)) > 0 else 0
            case Pair(left=left, right=right):
                return eval_node(left) * eval_node(right)
            case Shift(axis=ax):
                return eval_node(ax)
            case At():
                return 1
            case Padding(inner=inner, padding=n):
                return max(n, eval_node(inner))
            case Modulo(modulo=n) | Resize(resize=n) | Broadcast(size=n):
                return n
            case _:
                raise TypeError(f"unsupported mapping node: {type(cur).__name__}")

    return eval_node(node)


def logical(node: MappingNode, sizes: PyMapping[str, int] | None = None) -> int:
    """Evaluates unpadded logical element count, recombining `(X / n, X % n)`."""
    from .nodes import At, Broadcast, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol

    match node:
        case Symbol(symbol=sym, size=sz):
            return sizes.get(sym, sz) if sizes else sz
        case Stride(inner=inner, stride=n):
            return (v + n - 1) // n if (v := inner.logical(sizes)) > 0 else 0
        case Modulo(inner=inner, modulo=n):
            return min(n, v) if (v := inner.logical(sizes)) > 0 else n
        case Padding(inner=inner):
            return inner.logical(sizes)
        case Resize(resize=n) | Broadcast(size=n):
            return n
        case Shift(axis=ax):
            return ax.logical(sizes)
        case Pair():
            fs: list[Mapping] = []
            stack: list[Mapping] = [node]
            while stack:
                cur = stack.pop()
                if isinstance(cur, Pair):
                    stack.extend((cur.right, cur.left))
                else:
                    fs.append(cur)
            used, total = set[int](), 1
            for i, f in enumerate(fs):
                if i in used:
                    continue
                mate = next(
                    (
                        j
                        for j, o in enumerate(fs)
                        if j not in used
                        and isinstance(f, Stride)
                        and isinstance(o, Modulo)
                        and o.modulo == f.stride
                        and o.inner == f.inner
                    ),
                    None,
                )
                used.update((i, mate) if mate is not None else (i,))
                total *= (
                    f.inner.logical(sizes)
                    if mate is not None and isinstance(f, Stride)
                    else f.logical(sizes)
                )
            return total
        case At():
            return 1
        case _:
            raise TypeError(f"unsupported mapping node: {type(node).__name__}")


def trips(node: MappingNode, sizes: PyMapping[str, int] | None = None) -> int:
    """Evaluates ceil-divided loop trip multiplicity."""
    from .nodes import At, Broadcast, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol

    match node:
        case Symbol(symbol=sym, size=sz):
            return sizes.get(sym, sz) if sizes else sz
        case Stride(inner=inner, stride=n):
            return (v + n - 1) // n if (v := inner.logical(sizes)) > 0 else 0
        case Pair(left=left, right=right):
            return left.trips(sizes) * right.trips(sizes)
        case Shift(axis=ax):
            return ax.trips(sizes)
        case Modulo() | Padding() | Resize() | Broadcast() | At():
            return 1
        case _:
            raise TypeError(f"unsupported mapping node: {type(node).__name__}")


def rescale(node: MappingNode, axis: str, old: int, new: int) -> Mapping:
    """Rewrites references to `axis` to extent `new`, preserving all other axes."""
    from .nodes import At, Broadcast, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol

    match node:
        case Symbol(symbol=sym):
            if sym != axis:
                return node
            suf = str(old)
            if old > 0 and old != new and sym.endswith(suf) and len(sym) > len(suf):
                return Symbol(symbol=f"{sym[: -len(suf)]}{new}", size=new)
            return Symbol(symbol=sym, size=new)
        case Stride(inner=inner, stride=n):
            r = inner.rescale(axis, old, new)
            return node if r is inner else Stride(inner=r, stride=n)
        case Modulo(inner=inner, modulo=n):
            r = inner.rescale(axis, old, new)
            return node if r is inner else Modulo(inner=r, modulo=new if n == old else n)
        case Resize(inner=inner, resize=n):
            r = inner.rescale(axis, old, new)
            return node if r is inner else Resize(inner=r, resize=new if n == old else n)
        case Padding(inner=inner, padding=n, padding_kind=pk):
            r = inner.rescale(axis, old, new)
            pad = new if n == old else max(n, r.allocated())
            return node if r is inner else Padding(inner=r, padding=pad, padding_kind=pk)
        case Pair(left=left, right=right):
            rl, rr = left.rescale(axis, old, new), right.rescale(axis, old, new)
            return node if rl is left and rr is right else Pair(left=rl, right=rr)
        case Shift(axis=ax, offset=off):
            r = ax.rescale(axis, old, new)
            return node if r is ax else Shift(axis=r, offset=off)
        case Broadcast() | At():
            return node
        case _:
            raise TypeError(f"unsupported mapping node: {type(node).__name__}")


def contiguous_run(src: Mapping, dst: Mapping | None = None) -> int:
    """Returns innermost contiguous element count of `src` within `dst`'s linear layout."""
    from .factors import factor_to_mapping, to_factors
    from .nodes import At, Broadcast, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol

    def flatten(node: Mapping) -> list[Mapping]:
        if isinstance(node, Pair):
            return [*flatten(node.left), *flatten(node.right)]
        if isinstance(node, Padding):
            return flatten(node.inner)
        if isinstance(node, Modulo | Stride | Resize) and radix(node) is None:
            sizes = node.axis_sizes()
            if (parts := to_factors(node, sizes)) is not None:
                return [factor_to_mapping(f, sizes) for f in parts]
        return [node]

    def radix(node: Mapping) -> tuple[str, int, int] | None:
        match node:
            case Symbol(symbol=sym, size=sz):
                return (sym, 1, sz) if sz > 0 else None
            case Modulo(inner=inner, modulo=m):
                r = radix(inner)
                return (r[0], r[1], min(r[2], m) if r[2] > 0 else m) if r is not None else None
            case Stride(inner=inner, stride=s):
                r = radix(inner)
                return (r[0], r[1] * s, (r[2] + s - 1) // s) if r is not None else None
            case Padding(inner=inner) | Shift(axis=inner):
                return radix(inner)
            case Resize(inner=inner, resize=n):
                r = radix(inner)
                return (r[0], r[1], n) if r is not None else None
            case At() | Broadcast() | Pair():
                return None
        assert_never(node)

    def normalize(node: Mapping) -> list[tuple[Mapping, tuple[str, int, int] | None]]:
        out: list[tuple[Mapping, tuple[str, int, int] | None]] = []
        for fac in flatten(node):
            if fac.active_size() <= 1:
                continue
            r = radix(fac)
            if (
                out
                and r is not None
                and (prev := out[-1][1]) is not None
                and prev[0] == r[0]
                and prev[1] == r[1] * r[2]
            ):
                out[-1] = (fac, (r[0], r[1], r[2] * prev[2]))
            else:
                out.append((fac, r))
        return out

    src_f = normalize(src)
    if dst is None:
        run = 1
        for fac, _ in reversed(src_f):
            if isinstance(fac, Stride):
                break
            run *= fac.active_size()
            if isinstance(fac, Modulo):
                break
        return run
    dst_f, run = normalize(dst), 1
    for idx, (fac, sr) in enumerate(reversed(src_f)):
        if idx >= len(dst_f):
            break
        dfac, dr = dst_f[-(idx + 1)]
        if sr is not None and dr is not None:
            if sr == dr:
                run *= sr[2]
                continue
            if sr[0] == dr[0] and sr[1] == dr[1]:
                run *= min(sr[2], dr[2])
            break
        if fac != dfac:
            break
        run *= fac.active_size()
    return run


def coalesced_run(part: Mapping, src: Mapping, dst: Mapping) -> int:
    """Returns contiguous elements when `part`'s inner slice axis extends `src` in `dst`."""
    from .nodes import Padding, Pair

    p_cur, s_cur = part, src
    while isinstance(p_cur, Pair):
        p_cur = p_cur.right
    if isinstance(p_cur, Padding):
        p_cur = p_cur.inner
    while isinstance(s_cur, Pair):
        s_cur = s_cur.right
    if p_cur.active_size() <= 1 or not (p_cur.axes() & s_cur.axes()):
        return 0
    return contiguous_run(Pair(left=p_cur, right=s_cur), dst)
