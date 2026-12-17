"""Atom-factorized switch route matchers with 1:1 Rust `route.rs` / `map.rs` parity."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from collections.abc import Sequence

from ...ir.mapping import Broadcast, Mapping, Modulo, Padding, Pair, Resize, Stride, Symbol
from ...ir.schedule import layout as ly

__all__ = [
    "coalesce_atoms", "factorized_inter_transpose", "factorized_route",
    "local_slice_cover", "mapping_atoms", "split_atoms",
]  # fmt: skip

Atom = tuple[str, int, int]
NON_NAMED = frozenset({"", "#"})


def coalesce_atoms(atoms: Sequence[Atom]) -> tuple[Atom, ...]:
    """Normalizes and merges adjacent atoms matching Rust `ConstMap::push`."""
    out: list[Atom] = []
    for ax, st, ex in atoms:
        if ex == 1:
            continue
        if out and out[-1][0] == ax:
            _, p_st, p_ex = out[-1]
            if ax in NON_NAMED:
                out[-1] = (ax, 0, p_ex * ex)
                continue
            if p_st == st * ex:
                out[-1] = (ax, st, p_ex * ex)
                continue
        out.append((ax, st, ex))
    return tuple(out)


def mapping_atoms(node: Mapping, sizes: PyMapping[str, int]) -> tuple[Atom, ...] | None:
    """Projects `node` into normalized `(axis, stride, extent)` atoms matching Rust `ConstMap`."""
    match node:
        case Broadcast(size=sz):
            return (("", 0, sz),) if sz > 1 else ()
        case Symbol(symbol=sym, size=sz):
            ext = sizes.get(sym, sz) or sz
            return ((sym, 1, ext),) if ext > 1 else ()
        case Padding(inner=inner, padding=pad):
            if (ia := mapping_atoms(inner, sizes)) is None:
                return None
            in_sz = max(1, inner.allocated(sizes))
            if pad <= in_sz:
                return ia
            if in_sz == 1 or pad % in_sz != 0:
                return (("#", 0, pad),)
            return coalesce_atoms((("#", 0, pad // in_sz), *ia))
        case Pair(left=left, right=right):
            la, ra = mapping_atoms(left, sizes), mapping_atoms(right, sizes)
            return coalesce_atoms((*la, *ra)) if la is not None and ra is not None else None
        case Stride(inner=inner, stride=s):
            ia = mapping_atoms(inner, sizes)
            return sp[0] if ia is not None and (sp := split_atoms(ia, s)) is not None else None
        case Modulo(inner=inner, modulo=m) | Resize(inner=inner, resize=m):
            ia = mapping_atoms(inner, sizes)
            return sp[1] if ia is not None and (sp := split_atoms(ia, m)) is not None else None
        case _:
            return None


def split_atoms(
    atoms: tuple[Atom, ...], factor: int
) -> tuple[tuple[Atom, ...], tuple[Atom, ...]] | None:
    """Splits `atoms` into `(outer, inner)` with `prod(inner) == factor` (1:1 with `ConstMap`)."""
    total = math.prod(ex for _, _, ex in atoms)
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


def local_slice_cover(src_slice: Mapping, dst_slice: Mapping, sizes: PyMapping[str, int]) -> bool:
    """Returns `True` iff `src_slice` covers every slice of `dst_slice` via `Broadcast` match."""
    if max(1, src_slice.allocated(sizes)) != max(1, dst_slice.allocated(sizes)):
        return False
    sa, da = mapping_atoms(src_slice, sizes), mapping_atoms(dst_slice, sizes)
    return (
        sa is not None and da is not None and len(sa) == len(da)
        and all(s == d or (s[0] == "" and s[2] == d[2]) for s, d in zip(sa, da, strict=True))
    )  # fmt: skip


def factorized_inter_transpose(
    slices_pair: tuple[Mapping, Mapping], elems_pair: tuple[Mapping, Mapping],
    sizes: PyMapping[str, int], pes: int, cluster_slices: int,
) -> tuple[ly.InterTranspose, int] | None:  # fmt: skip
    """Matches Rust `route::inter_transpose` over factorized `(slice, time)` atoms."""
    hit = factorized_route(slices_pair, elems_pair, sizes, pes, cluster_slices)
    return (hit[0], hit[1]) if hit is not None and isinstance(hit[0], ly.InterTranspose) else None


def factorized_route(
    slices_pair: tuple[Mapping, Mapping], elems_pair: tuple[Mapping, Mapping],
    sizes: PyMapping[str, int], pes: int, cluster_slices: int,
) -> tuple[ly.SwitchConfig, int] | None:  # fmt: skip
    """Resolves `SwitchConfig` over factorized `(slice, time)` atoms matching Rust `route.rs`."""
    src_slice, dst_slice = slices_pair
    src_elem, dst_elem = elems_pair
    in_sl, out_sl = mapping_atoms(src_slice, sizes), mapping_atoms(dst_slice, sizes)
    in_el, out_el = mapping_atoms(src_elem, sizes), mapping_atoms(dst_elem, sizes)
    slices = max(1, src_slice.allocated(sizes))
    if (
        in_sl is None or out_sl is None or in_el is None or out_el is None
        or slices != max(1, dst_slice.allocated(sizes)) or slices > cluster_slices
        or (slices & (slices - 1)) != 0
    ):  # fmt: skip
        return None
    in_t, out_t = in_el, out_el
    if (
        in_el and out_el and in_el != out_el and in_el[-1][:2] == out_el[-1][:2]
        and (sp_i := split_atoms(in_el, pkt := min(in_el[-1][2], out_el[-1][2]))) is not None
        and (sp_o := split_atoms(out_el, pkt)) is not None and sp_i[1] == sp_o[1]
    ):  # fmt: skip
        in_t, out_t = sp_i[0], sp_o[0]

    def disjoint(a: tuple[Atom, ...], b: tuple[Atom, ...]) -> bool:
        return all(
            ax1 in NON_NAMED or ax1 != ax2 or st1 * ex1 <= st2 or st2 * ex2 <= st1
            for ax1, st1, ex1 in a for ax2, st2, ex2 in b
        )  # fmt: skip

    def real_only(atoms: tuple[Atom, ...]) -> bool:
        return bool(atoms) and all(ax not in NON_NAMED for ax, _, _ in atoms)

    in_sz, out_sz = math.prod(ex for _, _, ex in in_t), math.prod(ex for _, _, ex in out_t)
    if out_sz < in_sz or out_sz % in_sz != 0:
        return None
    if out_sz == in_sz:
        if in_t == out_t:
            if in_sl == out_sl or local_slice_cover(src_slice, dst_slice, sizes):
                return (ly.Forwarding(), 1)
            for ring in (1 << k for k in range(2, slices.bit_length())):
                for s0 in (1 << j for j in range(1, ring.bit_length() - 1)):
                    s1 = ring // s0
                    if (
                        (a := split_atoms(in_sl, s0)) and (b := split_atoms(a[0], s1))
                        and (oa := split_atoms(out_sl, s1)) and (ob := split_atoms(oa[0], s0))
                        and b[0] == ob[0] and b[1] == oa[1] and a[1] == ob[1]
                    ):  # fmt: skip
                        return (ly.Transpose(slice1=s1, slice0=s0), min(pes, max(2, s1)))
        for ring in (1 << k for k in range(1, slices.bit_length())):
            for s0 in (1 << j for j in range(ring.bit_length() - 1)):
                s1 = ring // s0
                if (
                    in_sz % s1 == 0
                    and (a := split_atoms(in_sl, s0)) and (b := split_atoms(a[0], s1))
                    and (oa := split_atoms(out_sl, s0)) and (ob := split_atoms(oa[0], s1))
                    and b[0] == ob[0] and a[1] == oa[1]
                ):  # fmt: skip
                    for t0 in range(1, (max_t0 := in_sz // s1) + 1):
                        if (
                            max_t0 % t0 == 0
                            and (ta := split_atoms(in_t, t0)) and (tb := split_atoms(ta[0], s1))
                            and (ota := split_atoms(out_t, s1)) and (otb := split_atoms(ota[0], t0))
                            and tb[1] == ob[1] and tb[0] == otb[0]
                            and ta[1] == otb[1] and b[1] == ota[1]
                        ):  # fmt: skip
                            cfg = ly.InterTranspose(slice1=s1, slice0=s0, time0=t0)
                            return (cfg, min(pes, max(2, ring)))
        if in_t != out_t:
            return None

        def cov(atoms: tuple[Atom, ...]) -> tuple[set[tuple[str, int]], set[Atom]]:
            bits = {
                (ax, b) for ax, st, ex in atoms
                if ax not in NON_NAMED and (st & (st - 1)) == 0 and (ex & (ex - 1)) == 0
                for b in range(st.bit_length() - 1, (st * ex).bit_length() - 1)
            }  # fmt: skip
            raw = {
                (ax, st, ex) for ax, st, ex in atoms
                if ax not in NON_NAMED and ((st & (st - 1)) != 0 or (ex & (ex - 1)) != 0)
            }  # fmt: skip
            return bits, raw

        for ring in (1 << k for k in range(1, slices.bit_length())):
            if (
                (ic := split_atoms(in_sl, ring)) and (oc := split_atoms(out_sl, ring))
                and ic[0] == oc[0]
            ):  # fmt: skip
                if any(ax == "#" for ax, _, _ in ic[1]) and ring >= cluster_slices:
                    return None
                (ib, ir), (ob, or_) = cov(ic[1]), cov(oc[1])
                cfg_c = ly.CustomBroadcast(ring_size=ring)
                return (cfg_c, ring) if (ob <= ib and or_ <= ir) else None
        return None

    ratio = out_sz // in_sz
    if (ratio & (ratio - 1)) != 0 or slices % ratio != 0:
        return None
    if (ot := split_atoms(out_t, ratio)) is not None and ot[0] == in_t:
        for s0 in (1 << j for j in range((slices // ratio).bit_length())):
            if (
                (a := split_atoms(in_sl, s0)) and (b := split_atoms(a[0], ratio))
                and (oa := split_atoms(out_sl, s0)) and (ob := split_atoms(oa[0], ratio))
                and b[0] == ob[0] and a[1] == oa[1] and b[1] == ot[1]
                and real_only(b[1]) and disjoint(ob[1], in_sl) and disjoint(ob[1], in_t)
            ):  # fmt: skip
                return (ly.Broadcast1(slice1=ratio, slice0=s0), min(pes, max(2, ratio)))
        for s1 in (1 << j for j in range((slices // ratio).bit_length())):
            if (
                (a := split_atoms(in_sl, ratio)) and (b := split_atoms(a[0], s1))
                and (oa := split_atoms(out_sl, s1)) and (ob := split_atoms(oa[0], ratio))
                and b[0] == ob[0] and b[1] == oa[1] and a[1] == ot[1]
                and real_only(a[1]) and disjoint(ob[1], in_sl) and disjoint(ob[1], in_t)
            ):  # fmt: skip
                return (ly.TransposedBroadcast1(slice1=s1, slice0=ratio), min(pes, max(2, ratio)))
    if (
        (is_sp := split_atoms(in_sl, ratio)) and (os_sp := split_atoms(out_sl, ratio))
        and is_sp[0] == os_sp[0] and real_only(is_sp[1])
        and disjoint(os_sp[1], in_sl) and disjoint(os_sp[1], in_t)
    ):  # fmt: skip
        for s0 in (1 << j for j in range(ratio.bit_length())):
            s1 = ratio // s0
            if (s10 := split_atoms(is_sp[1], s0)) is None:
                continue
            for t0 in range(1, in_sz + 1):
                if (
                    in_sz % t0 == 0 and (ts := split_atoms(in_t, t0))
                    and (r1 := split_atoms(out_t, s0)) and (r2 := split_atoms(r1[0], t0))
                    and (r3 := split_atoms(r2[0], s1))
                    and r1[1] == s10[1] and r2[1] == ts[1]
                    and r3[1] == s10[0] and r3[0] == ts[0]
                ):  # fmt: skip
                    return (ly.Broadcast01(slice1=s1, slice0=s0, time0=t0), min(pes, max(2, s1)))
    return None
