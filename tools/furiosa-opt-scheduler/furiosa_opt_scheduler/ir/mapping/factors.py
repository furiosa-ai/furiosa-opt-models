"""Closed 3-primitive normalized Factor algebra (`Split/Merge`, `Move`, `Permute`)."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

from .nodes import Broadcast, Mapping, Modulo, Padding, PaddingKind, Pair, Resize, Stride, Symbol

__all__ = [
    "Factor",
    "FactorKind",
    "MoveRule",
    "factor_to_mapping",
    "factors_to_mapping",
    "merge_factors",
    "move_factors",
    "permute_factors",
    "shards",
    "split_factor",
    "to_factors",
]


class FactorKind(StrEnum):
    AXIS = "Axis"
    BROADCAST = "Broadcast"
    PAD = "Pad"


@dataclass(frozen=True, slots=True)
class Factor:
    axis: str
    stride: int
    extent: int
    kind: FactorKind = FactorKind.AXIS
    pad_kind: PaddingKind | None = None
    live_extent: int | None = None

    @staticmethod
    @lru_cache(maxsize=32768)
    def parse(
        nodes: tuple[Mapping], items: tuple[tuple[str, int], ...]
    ) -> tuple[Factor, ...] | None:
        (node,) = nodes
        sizes = dict(items)

        def split_seq(
            fs: tuple[Factor, ...], inner: int
        ) -> tuple[tuple[Factor, ...], tuple[Factor, ...]] | None:
            tot = math.prod(f.extent for f in fs)
            if inner <= 0 or tot % inner != 0:
                return None
            if inner == 1:
                return fs, ()
            if inner == tot:
                return (), fs
            out_r, in_r, rem = list[Factor](), list[Factor](), inner
            for f in reversed(fs):
                if rem == 1:
                    out_r.append(f)
                elif rem % f.extent == 0:
                    in_r.append(f)
                    rem //= f.extent
                elif f.extent % rem == 0:
                    if f.kind is FactorKind.AXIS:
                        if (sp := split_factor(f, rem)) is None:
                            return None
                        out_r.append(sp[0])
                        in_r.append(sp[1])
                    else:
                        out_r.append(Factor(f.axis, 0, f.extent // rem, f.kind, f.pad_kind))
                        in_r.append(Factor(f.axis, 0, rem, f.kind, f.pad_kind))
                    rem = 1
                else:
                    return None
            return (tuple(reversed(out_r)), tuple(reversed(in_r))) if rem == 1 else None

        if isinstance(node, Broadcast):
            return (Factor("", 0, node.size, FactorKind.BROADCAST),) if node.size > 1 else ()
        if isinstance(node, Symbol):
            ext = sizes.get(node.symbol, node.size) or node.size
            return (Factor(node.symbol, 1, ext),) if ext > 1 else ()
        if isinstance(node, Padding):
            inner = Factor.parse((node.inner,), items)
            if inner is None:
                return None
            sz = max(1, node.inner.allocated(sizes))
            if node.padding <= sz:
                return inner
            if sz == 1:
                return (Factor("#", 0, node.padding, FactorKind.PAD, node.padding_kind, 1),)
            if node.padding % sz == 0:
                pf = Factor("#", 0, node.padding // sz, FactorKind.PAD, node.padding_kind, 1)
                return (pf, *inner)
            return None
        if isinstance(node, Pair):
            lf, rt = Factor.parse((node.left,), items), Factor.parse((node.right,), items)
            return (*lf, *rt) if lf is not None and rt is not None else None
        if isinstance(node, Stride | Modulo | Resize):
            k = (
                node.stride
                if isinstance(node, Stride)
                else node.modulo
                if isinstance(node, Modulo)
                else node.resize
            )
            inner = Factor.parse((node.inner,), items)
            if inner is None or (sp := split_seq(inner, k)) is None:
                return None
            return sp[0 if isinstance(node, Stride) else 1]
        return None

    @staticmethod
    @lru_cache(maxsize=32768)
    def build(merged: tuple[Factor, ...], items: tuple[tuple[str, int], ...]) -> Mapping:
        if not merged:
            return Broadcast(size=1)
        sizes = dict(items)
        nodes: list[Mapping] = []
        i = 0
        while i < len(merged):
            f = merged[i]
            if (
                f.kind is FactorKind.PAD
                and i + 1 < len(merged)
                and merged[i + 1].kind is FactorKind.AXIS
            ):
                nxt = merged[i + 1]
                nodes.append(
                    Padding(
                        inner=factor_to_mapping(nxt, sizes),
                        padding=f.extent * nxt.extent,
                        padding_kind=f.pad_kind or PaddingKind.TOP,
                    )
                )
                i += 2
            else:
                nodes.append(factor_to_mapping(f, sizes))
                i += 1
        acc = nodes[-1]
        for item in reversed(nodes[:-1]):
            acc = Pair(left=item, right=acc)
        return acc


@dataclass(frozen=True, slots=True)
class MoveRule:
    exclude: frozenset[str] = frozenset()
    allow_pad: bool = True
    allow_bcast: bool = True
    require_dst_axis: bool = False
    prefix_bcast: bool = False


def split_factor(f: Factor, inner: int) -> tuple[Factor, Factor] | None:
    if f.kind is not FactorKind.AXIS or inner <= 0 or f.extent % inner != 0:
        return None
    return (
        Factor(f.axis, f.stride * inner, f.extent // inner),
        Factor(f.axis, f.stride, inner),
    )


def merge_factors(factors: Sequence[Factor]) -> tuple[Factor, ...]:
    out: list[Factor] = []
    for f in factors:
        if f.extent <= 1:
            continue
        if (
            out
            and out[-1].kind is f.kind
            and out[-1].axis == f.axis
            and out[-1].pad_kind == f.pad_kind
            and (f.kind is not FactorKind.AXIS or out[-1].stride == f.stride * f.extent)
        ):
            st = f.stride if f.kind is FactorKind.AXIS else 0
            out[-1] = Factor(f.axis, st, out[-1].extent * f.extent, f.kind, f.pad_kind)
        else:
            out.append(f)
    return tuple(out)


def permute_factors(factors: Sequence[Factor], order: Sequence[int]) -> tuple[Factor, ...]:
    return tuple(factors[i] for i in order)


def to_factors(node: Mapping, sizes: PyMapping[str, int]) -> tuple[Factor, ...] | None:
    return Factor.parse((node,), tuple(sizes.items()))


def shards(node: Mapping, sizes: PyMapping[str, int], axes: Collection[str] | None = None) -> int:
    """Counts distinct partitions of `axes`, excluding replicas and padding."""
    return math.prod(
        f.extent
        for f in to_factors(node, sizes) or ()
        if f.kind is FactorKind.AXIS and (axes is None or f.axis in axes)
    )


def factor_to_mapping(f: Factor, sizes: PyMapping[str, int]) -> Mapping:
    if f.kind is FactorKind.BROADCAST:
        return Broadcast(size=f.extent)
    if f.kind is FactorKind.PAD:
        pk = f.pad_kind or PaddingKind.TOP
        return Padding(inner=Broadcast(size=1), padding=f.extent, padding_kind=pk)
    full = sizes.get(f.axis, f.stride * f.extent)
    sym = Symbol(symbol=f.axis, size=full)
    if f.stride == 1 and f.extent == full:
        return sym
    if f.stride * f.extent == full:
        return Stride(inner=sym, stride=f.stride)
    if f.stride == 1:
        return Modulo(inner=sym, modulo=f.extent)
    return Stride(inner=Modulo(inner=sym, modulo=f.stride * f.extent), stride=f.stride)


def factors_to_mapping(factors: Sequence[Factor], sizes: PyMapping[str, int]) -> Mapping:
    return Factor.build(merge_factors(factors), tuple(sizes.items()))


DEFAULT_MOVE = MoveRule()


def move_factors(
    src: Sequence[Factor], dst: Sequence[Factor], k: int, rule: MoveRule = DEFAULT_MOVE
) -> tuple[tuple[Factor, ...], tuple[Factor, ...], tuple[Factor, ...]] | None:
    rem, taken, new_src = k, list[Factor](), list(src)
    modes = ((FactorKind.PAD, rule.allow_pad), (FactorKind.BROADCAST, rule.allow_bcast))
    for kind, enabled in modes:
        if not enabled or rem == 1:
            continue
        for idx in range(len(new_src) - 1, -1, -1):
            if rem == 1:
                break
            f = new_src[idx]
            if f.kind is kind:
                take = rem if f.extent % rem == 0 else (f.extent if rem % f.extent == 0 else 0)
                if take == 0:
                    continue
                if take == f.extent:
                    new_src.pop(idx)
                else:
                    live = 1 if kind is FactorKind.PAD else None
                    new_src[idx] = Factor(f.axis, 0, f.extent // take, kind, f.pad_kind, live)
                rem //= take
    for idx in range(len(new_src) - 1, -1, -1):
        if rem == 1:
            break
        f = new_src[idx]
        if f.kind is FactorKind.AXIS and f.axis not in rule.exclude:
            take = rem if f.extent % rem == 0 else (f.extent if rem % f.extent == 0 else 0)
            if take == 0:
                continue
            if take == f.extent:
                taken.append(new_src.pop(idx))
            elif (sp := split_factor(f, take)) is not None:
                new_src[idx] = sp[0]
                taken.append(sp[1])
            else:
                continue
            rem //= take
    if rem != 1:
        return None
    dst_axes = {f.axis for f in dst if f.kind is FactorKind.AXIS}
    new_dst = list(dst)
    for mv in taken:
        if rule.require_dst_axis and mv.axis not in dst_axes:
            continue
        ins = next(
            (i for i, e in enumerate(new_dst) if e.kind is FactorKind.AXIS and e.axis == mv.axis),
            0,
        )
        new_dst.insert(ins, mv)
    out_src = (
        (Factor("", 0, k, FactorKind.BROADCAST), *new_src) if rule.prefix_bcast else tuple(new_src)
    )
    return merge_factors(out_src), merge_factors(new_dst), tuple(taken)
