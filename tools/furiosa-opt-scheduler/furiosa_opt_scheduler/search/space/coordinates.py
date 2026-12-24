"""Algebraic coordinate normalization, factor split/join/move, padding, and legality checks."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence

from ...cost.route import (
    KIND_MAP,
    NON_NAMED,
    Atom,
    Factor,
    FactorKind,
    coalesce_atoms,
    divisors,
    mapping_atoms,
    project_factors,
    split_atoms,
)
from ...ir import mapping as mp
from ...ir.schedule import ir as sc
from ...machine import Machine
from .tiles import collect_folds, value_tile_error

__all__ = [
    "KIND_MAP",
    "NON_NAMED",
    "Atom",
    "Factor",
    "FactorKind",
    "coalesce_atoms",
    "cut_axis",
    "divisors",
    "factor_to_mapping",
    "factors_to_mapping",
    "fold_hi_extent",
    "is_unit_pad",
    "join_factors",
    "leaves",
    "legal_coordinate",
    "mapping_atoms",
    "modulo",
    "normalize_factors",
    "outer_broadcast",
    "pad",
    "pair",
    "partial_pad_factor",
    "project_factors",
    "replace_pad_slots",
    "split_atoms",
    "split_factor",
    "stride",
    "strip_trailing_pad",
]


def pair(left: mp.Mapping, right: mp.Mapping) -> mp.Pair:
    return mp.Pair(left=left, right=right)


def stride(inner: mp.Mapping, s: int) -> mp.Stride:
    return mp.Stride(inner=inner, stride=s)


def modulo(inner: mp.Mapping, m: int) -> mp.Modulo:
    return mp.Modulo(inner=inner, modulo=m)


def pad(inner: mp.Mapping, p: int, pk: mp.PaddingKind = mp.PaddingKind.TOP) -> mp.Padding:
    return mp.Padding(inner=inner, padding=p, padding_kind=pk)


def leaves(n: mp.Mapping) -> tuple[mp.Mapping, ...]:
    return (*leaves(n.left), *leaves(n.right)) if isinstance(n, mp.Pair) else (n,)


def is_unit_pad(n: mp.Mapping) -> int:
    return (
        n.padding
        if isinstance(n, mp.Padding)
        and isinstance(n.inner, mp.Broadcast)
        and n.inner.size == 1
        and n.padding >= 2
        else 0
    )


def normalize_factors(n: mp.Mapping, sizes: PyMapping[str, int]) -> tuple[Factor, ...] | None:
    return project_factors(n, sizes, collapse=False)


def split_factor(f: Factor, d: int) -> tuple[Factor, Factor] | None:
    return (
        (Factor(f.axis, f.stride * d, f.extent // d), Factor(f.axis, f.stride, d))
        if f.kind is FactorKind.AXIS and d > 0 and f.extent % d == 0
        else None
    )


def join_factors(o: Factor, i: Factor) -> Factor | None:
    return (
        None
        if (
            o.kind is not i.kind
            or o.axis != i.axis
            or o.pad_kind is not i.pad_kind
            or (o.kind is FactorKind.AXIS and o.stride != i.stride * i.extent)
        )
        else Factor(
            o.axis,
            i.stride if o.kind is FactorKind.AXIS else 0,
            o.extent * i.extent,
            o.kind,
            o.pad_kind,
        )
    )


def fold_hi_extent(ir: sc.ScheduleIr, ax: str, eff: PyMapping[str, int]) -> dict[str, int]:
    ext_ax, hi = eff.get(ax, 0), dict(eff)
    for f in collect_folds(ir):
        if f.tile is not None and f.tile_sym == ax and (fe := eff.get(f.axis, 0)) > ext_ax:
            hi[ax] = max(hi.get(ax, ext_ax), 1 << (fe.bit_length() - 1))
    return hi


def cut_axis(n: mp.Mapping, ax: str, k: int, lm: int) -> mp.Mapping:
    if (
        lm <= 1
        and isinstance(n, mp.Pair)
        and isinstance(n.left, mp.Modulo)
        and isinstance(n.left.inner, mp.Symbol)
        and n.left.inner.symbol == ax
        and isinstance(n.right, mp.Pair)
        and isinstance(n.right.left, mp.Stride)
        and isinstance(n.right.left.inner, mp.Symbol)
        and n.right.left.inner.symbol == ax
    ):
        return pair(stride(n.left.inner, k), n.right.right)
    if (
        lm > 1
        and isinstance(n, mp.Stride)
        and isinstance(n.inner, mp.Symbol)
        and n.inner.symbol == ax
    ):
        return stride(n.inner, n.stride * k)
    if isinstance(n, mp.Symbol) and n.symbol == ax:
        return pair(stride(n, lm * k), modulo(n, lm)) if lm > 1 else stride(n, k)
    return (
        pair(cut_axis(n.left, ax, k, lm), cut_axis(n.right, ax, k, lm))
        if isinstance(n, mp.Pair)
        else n
    )


def partial_pad_factor(n: mp.Mapping, eff: PyMapping[str, int]) -> int:
    if isinstance(n, mp.Padding):
        sz = 1 if is_unit_pad(n) else n.inner.allocated(eff)
        f = n.padding // sz if sz > 0 and n.padding > sz and n.padding % sz == 0 else 1
        return f if f >= 2 and not (f & (f - 1)) else 1
    return (
        partial_pad_factor(n.left, eff) * partial_pad_factor(n.right, eff)
        if isinstance(n, mp.Pair)
        else 1
    )


def replace_pad_slots(
    node: mp.Mapping, sym: mp.Symbol, k: int, lm: int, pad_first: bool = False
) -> tuple[mp.Mapping, int]:
    def walk(cur: mp.Mapping, rk: int, st: int) -> tuple[mp.Mapping, int, int]:
        if rk <= 1:
            return cur, rk, st
        if (p := is_unit_pad(cur)) and not (p & (p - 1)) and isinstance(cur, mp.Padding):
            tk = min(rk, p)
            ex: mp.Mapping = modulo(stride(sym, st) if st > 1 else sym, tk)
            if tk == p:
                return ex, rk // tk, st * tk
            rp = pad(mp.Broadcast(size=1), p // tk, cur.padding_kind)
            return (pair(rp, ex) if pad_first else pair(ex, rp)), rk // tk, st * tk
        if isinstance(cur, mp.Pair):
            ln, rk1, s1 = walk(cur.left, rk, st)
            rn, rk2, s2 = walk(cur.right, rk1, s1)
            if (
                isinstance(ln, mp.Modulo)
                and isinstance(rn, mp.Modulo)
                and isinstance(ln.inner, mp.Stride)
                and isinstance(rn.inner, mp.Stride)
                and ln.inner.inner == sym
                and rn.inner.inner == sym
                and rn.inner.stride == ln.inner.stride * ln.modulo
            ):
                return modulo(ln.inner, ln.modulo * rn.modulo), rk2, s2
            return pair(ln, rn), rk2, s2
        return cur, rk, st

    res, rem, _ = walk(node, k, max(1, lm))
    return res, rem


def strip_trailing_pad(n: mp.Mapping) -> tuple[mp.Mapping, int] | None:
    if not isinstance(n, mp.Pair):
        return None
    return (
        (n.left, p)
        if (p := is_unit_pad(n.right))
        else (pair(n.left, s[0]), s[1])
        if (s := strip_trailing_pad(n.right))
        else None
    )


def outer_broadcast(n: mp.Mapping) -> int:
    return (
        n.size
        if isinstance(n, mp.Broadcast)
        else n.left.size
        if isinstance(n, mp.Pair) and isinstance(n.left, mp.Broadcast)
        else 1
    )


def legal_coordinate(
    vt: sc.ValueType, sizes: PyMapping[str, int], mach: Machine, *, trf_half: bool = False
) -> str | None:
    return (
        None
        if isinstance(vt, sc.Opaque)
        else next(
            (
                e
                for ax in (sorted(vt.axes()) or ("",))
                if (e := value_tile_error(vt, ax, mach.chip, sizes, trf_half=trf_half))
            ),
            None,
        )
    )


def factor_to_mapping(f: Factor, sizes: PyMapping[str, int]) -> mp.Mapping:
    """Renders one normalized `Factor` using only existing input `Symbol`s."""
    if f.kind is FactorKind.BROADCAST:
        return mp.Broadcast(size=f.extent)
    if f.kind is FactorKind.PAD:
        pk = f.pad_kind or mp.PaddingKind.TOP
        return mp.Padding(inner=mp.Broadcast(size=1), padding=f.extent, padding_kind=pk)
    full = sizes.get(f.axis, f.stride * f.extent)
    sym = mp.Symbol(symbol=f.axis, size=full)
    if f.stride == 1 and f.extent == full:
        return sym
    if f.stride * f.extent == full:
        return mp.Stride(inner=sym, stride=f.stride)
    if f.stride == 1:
        return mp.Modulo(inner=sym, modulo=f.extent)
    return mp.Stride(inner=mp.Modulo(inner=sym, modulo=f.stride * f.extent), stride=f.stride)


def factors_to_mapping(factors: Sequence[Factor], sizes: PyMapping[str, int]) -> mp.Mapping:
    """Coalesces adjacent contiguous `Factor`s and folds right into a canonical `Mapping`."""
    joined: list[Factor] = []
    for f in factors:
        if f.extent <= 1 and f.kind is not FactorKind.BROADCAST:
            continue
        if joined and (m := join_factors(joined[-1], f)) is not None:
            joined[-1] = m
        else:
            joined.append(f)
    if not joined:
        return mp.Broadcast(size=1)
    out = factor_to_mapping(joined[-1], sizes)
    for f in reversed(joined[:-1]):
        out = pair(factor_to_mapping(f, sizes), out)
    return out
