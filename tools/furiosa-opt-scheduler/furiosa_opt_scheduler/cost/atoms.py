from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from collections.abc import Sequence

from ..ir import mapping as mp
from ..ir.mapping import Factor, FactorKind

__all__ = [
    "Atom",
    "NON_NAMED",
    "divisors",
    "local_slice_cover",
    "mapping_atoms",
    "split_atoms",
    "coalesce_atoms",
    "project_factors",
]
Atom = tuple[str, int, int]
NON_NAMED = frozenset({"", "#"})
KIND_MAP = {"": "Broadcast", "#": "Pad"}


def divisors(n: int) -> tuple[int, ...]:
    lo = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0] if n > 0 else []
    return (*lo, *(n // d for d in reversed(lo) if n // d != d))


def coalesce_atoms(atoms: Sequence[Atom]) -> tuple[Atom, ...]:
    out: list[Atom] = []
    for ax, st, ex in atoms:
        if ex == 1:
            continue
        if out and out[-1][0] == ax and (ax in NON_NAMED or out[-1][1] == st * ex):
            out[-1] = (ax, 0 if ax in NON_NAMED else st, out[-1][2] * ex)
        else:
            out.append((ax, st, ex))
    return tuple(out)


def split_atoms(
    atoms: tuple[Atom, ...], factor: int
) -> tuple[tuple[Atom, ...], tuple[Atom, ...]] | None:
    tot = math.prod(ex for _, _, ex in atoms)
    if factor <= 0 or tot % factor != 0:
        return None
    if factor in (1, tot):
        return (atoms, ()) if factor == 1 else ((), atoms)
    out_r, in_r, rem = list[Atom](), list[Atom](), factor
    for ax, st, ex in reversed(atoms):
        if rem == 1:
            out_r.append((ax, st, ex))
        elif rem % ex == 0:
            in_r.append((ax, st, ex))
            rem //= ex
        elif ex % rem == 0:
            in_r.append((ax, st, rem))
            out_r.append((ax, st * rem, ex // rem))
            rem = 1
        else:
            return None
    return (tuple(reversed(out_r)), tuple(reversed(in_r))) if rem == 1 else None


def project_factors(n: mp.Mapping, sizes: PyMapping[str, int]) -> tuple[Factor, ...] | None:
    if isinstance(n, mp.Broadcast):
        return (Factor("", 0, n.size, FactorKind.BROADCAST),) if n.size > 1 else ()
    if isinstance(n, mp.Symbol):
        ext = sizes.get(n.symbol, n.size) or n.size
        return (Factor(n.symbol, 1, ext),) if ext > 1 else ()
    if isinstance(n, mp.Padding):
        if (ia := project_factors(n.inner, sizes)) is None:
            return None
        if n.padding <= (sz := max(1, n.inner.allocated(sizes))):
            return ia
        if sz == 1:
            return (Factor("#", 0, n.padding, FactorKind.PAD, n.padding_kind, live_extent=1),)
        if n.padding % sz == 0:
            pe = n.padding // sz
            return (Factor("#", 0, pe, FactorKind.PAD, n.padding_kind, live_extent=1), *ia)
        if len(ia) == 1 and ia[0].kind is FactorKind.AXIS:
            ax_name, ax_st = ia[0].axis, ia[0].stride
        else:
            ax_name = "+".join(f"{f.axis}:{f.stride}:{f.extent}" for f in ia) or "#"
            ax_st = 0
        return (Factor(ax_name, ax_st, n.padding, FactorKind.PAD, n.padding_kind, live_extent=sz),)
    if isinstance(n, mp.Pair):
        la = project_factors(n.left, sizes)
        ra = project_factors(n.right, sizes)
        return (*la, *ra) if la is not None and ra is not None else None
    if isinstance(n, mp.Stride | mp.Modulo | mp.Resize):
        k = (
            n.stride
            if isinstance(n, mp.Stride)
            else n.modulo
            if isinstance(n, mp.Modulo)
            else n.resize
        )
        if (ia := mapping_atoms(n.inner, sizes)) is None or (sp := split_atoms(ia, k)) is None:
            return None
        return tuple(
            Factor(x, s, e, FactorKind(KIND_MAP.get(x, "Axis")))
            for x, s, e in sp[0 if isinstance(n, mp.Stride) else 1]
        )
    return None


def mapping_atoms(n: mp.Mapping, sizes: PyMapping[str, int]) -> tuple[Atom, ...] | None:
    fs = project_factors(n, sizes)
    if fs is None:
        return None
    atoms = [
        (
            f"#{f.axis}:{f.live_extent}" if f.kind is FactorKind.PAD and f.axis != "#" else f.axis,
            f.stride,
            f.extent,
        )
        for f in fs
    ]
    return coalesce_atoms(atoms)


def local_slice_cover(src_sl: mp.Mapping, dst_sl: mp.Mapping, sizes: PyMapping[str, int]) -> bool:
    return (
        max(1, src_sl.allocated(sizes)) == max(1, dst_sl.allocated(sizes))
        and (sa := mapping_atoms(src_sl, sizes)) is not None
        and (da := mapping_atoms(dst_sl, sizes)) is not None
        and len(sa) == len(da)
        and all(s == d or (s[0] == "" and s[2] == d[2]) for s, d in zip(sa, da, strict=True))
    )
