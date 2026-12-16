"""Atom-factorized `InterTranspose` switch route matcher matching Rust `route::inter_transpose`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...ir.mapping import Broadcast, Mapping, Modulo, Padding, Pair, Stride, Symbol
from ...ir.schedule import layout as ly

__all__ = ["factorized_inter_transpose", "mapping_atoms", "split_atoms"]

Atom = tuple[str, int, int]


def mapping_atoms(node: Mapping, sizes: PyMapping[str, int]) -> tuple[Atom, ...] | None:
    """Projects `node` into normalized `(axis, stride, extent)` atoms matching Rust `ConstMap`."""
    match node:
        case Broadcast(size=sz):
            return (("", 0, sz),) if sz > 1 else ()
        case Symbol(symbol=sym, size=sz):
            ext = sizes.get(sym, sz) or sz
            return ((sym, 1, ext),) if ext > 1 else ()
        case Padding(inner=inner):
            return mapping_atoms(inner, sizes)
        case Pair(left=left, right=right):
            la, ra = mapping_atoms(left, sizes), mapping_atoms(right, sizes)
            return (*la, *ra) if la is not None and ra is not None else None
        case Stride(inner=inner, stride=s):
            inner_a = mapping_atoms(inner, sizes)
            if inner_a is None or len(inner_a) != 1:
                return None
            ax, st, ex = inner_a[0]
            if ex % s != 0:
                return None
            q = ex // s
            return ((ax, st * s, q),) if q > 1 else ()
        case Modulo(inner=inner, modulo=m):
            inner_a = mapping_atoms(inner, sizes)
            if inner_a is None or len(inner_a) != 1:
                return None
            ax, st, ex = inner_a[0]
            if ex % m != 0:
                return None
            return ((ax, st, m),) if m > 1 else ()
        case _:
            return None


def split_atoms(
    atoms: tuple[Atom, ...], factor: int
) -> tuple[tuple[Atom, ...], tuple[Atom, ...]] | None:
    """Splits `atoms` into `(outer, inner)` with `prod(inner) == factor` (1:1 with `ConstMap`)."""
    total = 1
    for _, _, ex in atoms:
        total *= ex
    if factor <= 0 or total % factor != 0:
        return None
    if factor == 1:
        return atoms, ()
    if factor == total:
        return (), atoms
    out_rev, in_rev, rem = list[Atom](), list[Atom](), factor
    for ax, st, ex in reversed(atoms):
        if rem == 1:
            out_rev.append((ax, st, ex))
        elif rem % ex == 0:
            in_rev.append((ax, st, ex))
            rem //= ex
        elif ex % rem == 0:
            in_rev.append((ax, st, rem))
            out_rev.append((ax, st * rem, ex // rem))
            rem = 1
        else:
            return None
    return (tuple(reversed(out_rev)), tuple(reversed(in_rev))) if rem == 1 else None


def factorized_inter_transpose(
    slices_pair: tuple[Mapping, Mapping],
    elems_pair: tuple[Mapping, Mapping],
    sizes: PyMapping[str, int],
    pes: int,
    cluster_slices: int,
) -> tuple[ly.InterTranspose, int] | None:
    """Matches Rust `route::inter_transpose` over factorized `(slice, time)` atoms."""
    src_slice, dst_slice = slices_pair
    src_elem, dst_elem = elems_pair
    in_sl, out_sl = mapping_atoms(src_slice, sizes), mapping_atoms(dst_slice, sizes)
    in_el, out_el = mapping_atoms(src_elem, sizes), mapping_atoms(dst_elem, sizes)
    if (
        in_sl is None
        or out_sl is None
        or in_el is None
        or out_el is None
        or not in_el
        or not out_el
    ):
        return None
    slices = max(1, src_slice.allocated(sizes))
    if slices != max(1, dst_slice.allocated(sizes)) or slices > cluster_slices:
        return None
    el_sz = max(1, src_elem.allocated(sizes))
    if el_sz != max(1, dst_elem.allocated(sizes)):
        return None
    pkt = min(in_el[-1][2], out_el[-1][2])
    sp_in, sp_out = split_atoms(in_el, pkt), split_atoms(out_el, pkt)
    if sp_in is None or sp_out is None or sp_in[1] != sp_out[1]:
        return None
    in_t_atoms, out_t_atoms, in_t = sp_in[0], sp_out[0], el_sz // pkt
    ring = 2
    while ring <= slices:
        s0 = 1
        while s0 < ring:
            s1 = ring // s0
            if (
                in_t % s1 == 0
                and (a := split_atoms(in_sl, s0)) is not None
                and (b := split_atoms(a[0], s1)) is not None
                and (oa := split_atoms(out_sl, s0)) is not None
                and (ob := split_atoms(oa[0], s1)) is not None
                and b[0] == ob[0]
                and a[1] == oa[1]
            ):
                max_t0 = in_t // s1
                for t0 in range(1, max_t0 + 1):
                    if (
                        max_t0 % t0 == 0
                        and (ta := split_atoms(in_t_atoms, t0)) is not None
                        and (tb := split_atoms(ta[0], s1)) is not None
                        and (ota := split_atoms(out_t_atoms, s1)) is not None
                        and (otb := split_atoms(ota[0], t0)) is not None
                        and tb[1] == ob[1]
                        and tb[0] == otb[0]
                        and ta[1] == otb[1]
                        and b[1] == ota[1]
                    ):
                        return (
                            ly.InterTranspose(slice1=s1, slice0=s0, time0=t0),
                            min(pes, max(2, ring)),
                        )
            s0 *= 2
        ring *= 2
    return None
