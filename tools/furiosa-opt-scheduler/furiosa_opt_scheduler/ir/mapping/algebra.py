"""Mapping extent algebra (`allocated`, `logical`, `trips`, `rescale`)."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nodes import Mapping, MappingNode

__all__ = ["allocated", "logical", "rescale", "trips"]


def allocated(node: MappingNode, sizes: PyMapping[str, int] | None = None) -> int:
    """Evaluates padded physical allocation extent."""
    from .nodes import At, Broadcast, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol

    match node:
        case Symbol(symbol=sym, size=sz):
            return sizes.get(sym, sz) if sizes else sz
        case Stride(inner=inner, stride=n):
            return (v + n - 1) // n if (v := inner.allocated(sizes)) > 0 else 0
        case Pair(left=left, right=right):
            return left.allocated(sizes) * right.allocated(sizes)
        case Shift(axis=ax):
            return ax.allocated(sizes)
        case At():
            return 1
        case Modulo(modulo=n) | Resize(resize=n) | Padding(padding=n) | Broadcast(size=n):
            return n
        case _:
            return 1


def logical(node: MappingNode, sizes: PyMapping[str, int] | None = None) -> int:
    """Evaluates unpadded logical element count, recombining `(X / n, X % n)`."""
    from .nodes import Broadcast, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol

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
        case _:
            return 1


def trips(node: MappingNode, sizes: PyMapping[str, int] | None = None) -> int:
    """Evaluates ceil-divided loop trip multiplicity."""
    from .nodes import Pair, Shift, Stride, Symbol

    match node:
        case Symbol(symbol=sym, size=sz):
            return sizes.get(sym, sz) if sizes else sz
        case Stride(inner=inner, stride=n):
            return (v + n - 1) // n if (v := inner.logical(sizes)) > 0 else 0
        case Pair(left=left, right=right):
            return left.trips(sizes) * right.trips(sizes)
        case Shift(axis=ax):
            return ax.trips(sizes)
        case _:
            return 1


def rescale(node: MappingNode, axis: str, old: int, new: int) -> Mapping:
    """Rewrites references to `axis` or `Tile{old}` to extent `new`, preserving other axes."""
    from .nodes import At, Broadcast, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol

    match node:
        case Symbol(symbol=sym):
            if sym == axis:
                return Symbol(symbol=sym, size=new)
            if old > 0 and sym == f"Tile{old}":
                return Symbol(symbol=f"Tile{new}", size=new)
            return node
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
            if r is inner:
                return node
            return Padding(inner=r, padding=new if n == old else n, padding_kind=pk)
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
