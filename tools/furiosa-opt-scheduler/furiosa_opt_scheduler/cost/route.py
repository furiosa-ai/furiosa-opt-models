"""Shared coordinate atom extraction and Rust-parity `SwitchConfig` route matching."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from collections.abc import Sequence

from ..ir import mapping as mp
from ..ir.mapping import Factor, FactorKind
from ..ir.schedule import ir as sc
from ..ir.schedule import method as ly
from ..machine import Machine

__all__ = [
    "KIND_MAP",
    "NON_NAMED",
    "Atom",
    "Factor",
    "FactorKind",
    "coalesce_atoms",
    "component_switch_config",
    "covers_slice",
    "divisors",
    "factorized_route",
    "local_slice_cover",
    "mapping_atoms",
    "packet_elems",
    "project_factors",
    "split_atoms",
    "switch_route",
    "trf_switch_pair",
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


def project_factors(
    n: mp.Mapping, sizes: PyMapping[str, int], *, collapse: bool
) -> tuple[Factor, ...] | None:
    if isinstance(n, mp.Broadcast):
        return (Factor("", 0, n.size, FactorKind.BROADCAST),) if n.size > 1 else ()
    if isinstance(n, mp.Symbol):
        ext = sizes.get(n.symbol, n.size) or n.size
        return (Factor(n.symbol, 1, ext),) if ext > 1 else ()
    if isinstance(n, mp.Padding):
        if (ia := project_factors(n.inner, sizes, collapse=collapse)) is None:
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
        la = project_factors(n.left, sizes, collapse=collapse)
        ra = project_factors(n.right, sizes, collapse=collapse)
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
    fs = project_factors(n, sizes, collapse=True)
    if fs is None:
        return None
    atoms = [
        (
            f"#{f.axis}:{f.live_extent}"
            if f.kind is FactorKind.PAD and f.axis != "#"
            else f.axis,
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


def covers_slice(src_sl: mp.Mapping, dst_sl: mp.Mapping, sizes: PyMapping[str, int]) -> bool:
    sa, da = mapping_atoms(src_sl, sizes), mapping_atoms(dst_sl, sizes)
    if sa is None or da is None or src_sl.allocated(sizes) != dst_sl.allocated(sizes):
        return False
    if sa == da or local_slice_cover(src_sl, dst_sl, sizes):
        return True
    if sa and sa[0][0] == "":
        rem, idx = sa[0][2], 0
        while idx < len(da) and rem > 1 and rem % da[idx][2] == 0:
            rem, idx = rem // da[idx][2], idx + 1
        return rem == 1 and sa[1:] == da[idx:]
    return False


def packet_elems(scalar: mp.Scalar, machine: Machine) -> int:
    """Hardware switch packet width in elements (`packet_bytes // scalar.byte_size(1)`)."""
    pkt_b = machine.chip.cluster.switch.packet_bytes
    return max(1, pkt_b // max(1, scalar.byte_size(1)))


def switch_route(
    slices_pair: tuple[mp.Mapping, mp.Mapping],
    elems_pair: tuple[mp.Mapping, mp.Mapping],
    sizes: PyMapping[str, int],
    cluster: tuple[int, int],
    pkt_elems: int | None = None,
) -> tuple[ly.SwitchConfig, int] | None:
    """Matches Rust `route.rs` switch configs using exact hardware `Packet<D>` element split."""
    pes, cluster_slices = cluster
    src_sl, dst_sl, src_el, dst_el = *slices_pair, *elems_pair
    in_sl, out_sl = mapping_atoms(src_sl, sizes), mapping_atoms(dst_sl, sizes)
    in_el, out_el = mapping_atoms(src_el, sizes), mapping_atoms(dst_el, sizes)
    slices = max(1, src_sl.allocated(sizes))
    if (
        in_sl is None
        or out_sl is None
        or in_el is None
        or out_el is None
        or slices != max(1, dst_sl.allocated(sizes))
        or slices > cluster_slices
        or (slices & (slices - 1)) != 0
    ):
        return None
    in_t, out_t = in_el, out_el
    if pkt_elems is not None:
        if pkt_elems > 1:
            sp_i = split_atoms(in_el, pkt_elems)
            sp_o = split_atoms(out_el, pkt_elems)
            if sp_i is None or sp_o is None or sp_i[1] != sp_o[1]:
                return None
            in_t, out_t = sp_i[0], sp_o[0]
    elif (
        in_el
        and out_el
        and in_el != out_el
        and in_el[-1][:2] == out_el[-1][:2]
        and (pkt := math.gcd(min(in_el[-1][2], out_el[-1][2]), 32)) > 1
        and (sp_i := split_atoms(in_el, pkt)) is not None
        and (sp_o := split_atoms(out_el, pkt)) is not None
        and sp_i[1] == sp_o[1]
    ):
        in_t, out_t = sp_i[0], sp_o[0]

    def sp2(
        a: tuple[Atom, ...], inn: int, mid: int
    ) -> tuple[tuple[Atom, ...], tuple[Atom, ...], tuple[Atom, ...]] | None:
        return (
            (b[0], b[1], x[1])
            if ((x := split_atoms(a, inn)) and (b := split_atoms(x[0], mid)))
            else None
        )

    def disjoint_atom(atoms: tuple[Atom, ...], atom: Atom) -> bool:
        if atom[0] in NON_NAMED:
            return True
        a_end = atom[1] * atom[2]
        return all(
            b[0] != atom[0] or a_end <= b[1] or b[1] * b[2] <= atom[1] for b in atoms
        )

    def matches_outer(src: tuple[Atom, ...], dst: tuple[Atom, ...]) -> bool:
        if src == dst:
            return True
        if len(src) != len(dst):
            return False
        return all(
            a == b
            or (a[0] == "" and a[2] == b[2] and disjoint_atom(in_sl, b) and disjoint_atom(in_t, b))
            for a, b in zip(src, dst, strict=True)
        )

    def ok_bc(a: tuple[Atom, ...], b: tuple[Atom, ...]) -> bool:
        return (
            bool(a)
            and all(ax not in NON_NAMED for ax, _, _ in a)
            and all(disjoint_atom(in_sl, x) and disjoint_atom(in_t, x) for x in b)
        )

    in_sz, out_sz = math.prod(e for _, _, e in in_t), math.prod(e for _, _, e in out_t)
    if out_sz < in_sz or out_sz % in_sz != 0:
        return None
    if out_sz == in_sz:
        if in_t == out_t:
            if in_sl == out_sl or local_slice_cover(src_sl, dst_sl, sizes):
                return (ly.Forwarding(), 1)
            for ring in (1 << k for k in range(2, slices.bit_length())):
                for s0 in (1 << j for j in range(1, ring.bit_length() - 1)):
                    s1 = ring // s0
                    if (
                        (si := sp2(in_sl, s0, s1))
                        and (so := sp2(out_sl, s1, s0))
                        and si[0] == so[0]
                        and si[1] == so[2]
                        and si[2] == so[1]
                    ):
                        return (ly.Transpose(slice1=s1, slice0=s0), min(pes, max(2, s1)))
        for ring in (1 << k for k in range(1, slices.bit_length())):
            for s0 in (1 << j for j in range(ring.bit_length() - 1)):
                s1 = ring // s0
                if (
                    in_sz % s1 == 0
                    and (si := sp2(in_sl, s0, s1))
                    and (so := sp2(out_sl, s0, s1))
                    and matches_outer(si[0], so[0])
                    and matches_outer(si[2], so[2])
                ):
                    for t0 in divisors(in_sz // s1):
                        if (
                            (ti := sp2(in_t, t0, s1))
                            and (to := sp2(out_t, s1, t0))
                            and ti[1] == so[1]
                            and ti[0] == to[0]
                            and ti[2] == to[1]
                            and si[1] == to[2]
                        ):
                            return (
                                ly.InterTranspose(slice1=s1, slice0=s0, time0=t0),
                                min(pes, max(2, ring)),
                            )
        if in_t != out_t:
            return None

        def cov(a: tuple[Atom, ...]) -> tuple[set[tuple[str, int]], set[Atom]]:
            return (
                {
                    (ax, b)
                    for ax, st, ex in a
                    if ax not in NON_NAMED and not (st & (st - 1)) and not (ex & (ex - 1))
                    for b in range(st.bit_length() - 1, (st * ex).bit_length() - 1)
                },
                {
                    (ax, st, ex)
                    for ax, st, ex in a
                    if ax not in NON_NAMED and ((st & (st - 1)) != 0 or (ex & (ex - 1)) != 0)
                },
            )

        for ring in (1 << k for k in range(1, slices.bit_length())):
            if (
                (ic := split_atoms(in_sl, ring))
                and (oc := split_atoms(out_sl, ring))
                and ic[0] == oc[0]
            ):
                if any(ax.startswith("#") for ax, _, _ in ic[1]) and ring >= cluster_slices:
                    return None
                (ib, ir), (ob, or_) = cov(ic[1]), cov(oc[1])
                return (
                    (ly.CustomBroadcast(ring_size=ring), ring)
                    if ob <= ib and or_ <= ir
                    else None
                )
        return None
    ratio = out_sz // in_sz
    if (ratio & (ratio - 1)) != 0 or slices % ratio != 0:
        return None
    if (ot := split_atoms(out_t, ratio)) is not None and ot[0] == in_t:
        for s0 in (1 << j for j in range((slices // ratio).bit_length())):
            if (
                (si := sp2(in_sl, s0, ratio))
                and (so := sp2(out_sl, s0, ratio))
                and matches_outer(si[0], so[0])
                and si[2] == so[2]
                and si[1] == ot[1]
                and ok_bc(si[1], so[1])
            ):
                return (ly.Broadcast1(slice1=ratio, slice0=s0), min(pes, max(2, ratio)))
        for s1 in (1 << j for j in range((slices // ratio).bit_length())):
            if (
                (si := sp2(in_sl, ratio, s1))
                and (so := sp2(out_sl, s1, ratio))
                and si[0] == so[0]
                and si[1] == so[2]
                and si[2] == ot[1]
                and ok_bc(si[2], so[1])
            ):
                return (ly.TransposedBroadcast1(slice1=s1, slice0=ratio), min(pes, max(2, ratio)))
    if (
        (is_sp := split_atoms(in_sl, ratio))
        and (os_sp := split_atoms(out_sl, ratio))
        and is_sp[0] == os_sp[0]
        and ok_bc(is_sp[1], os_sp[1])
    ):
        for s0 in (1 << j for j in range(ratio.bit_length())):
            s1 = ratio // s0
            if (s10 := split_atoms(is_sp[1], s0)) is None:
                continue
            for t0 in divisors(in_sz):
                if (
                    (ts := split_atoms(in_t, t0))
                    and (ro := sp2(out_t, s0, t0))
                    and (r3 := split_atoms(ro[0], s1))
                    and ro[2] == s10[1]
                    and ro[1] == ts[1]
                    and r3[1] == s10[0]
                    and r3[0] == ts[0]
                ):
                    return (
                        ly.Broadcast01(slice1=s1, slice0=s0, time0=t0),
                        min(pes, max(2, s1)),
                    )
    if (
        ratio > 1
        and ot is not None
        and ot[0] == in_t
        and all(not disjoint_atom(in_sl, a) for a in ot[1])
    ):
        for ring in (1 << k for k in range(slices.bit_length())):
            if (
                (is_o := split_atoms(in_sl, ring))
                and (os_o := split_atoms(out_sl, ring))
                and is_o[0] == os_o[0]
            ):
                return (ly.CustomBroadcast(ring_size=ring), min(pes, max(2, ring)))
        return (ly.CustomBroadcast(ring_size=slices), min(pes, max(2, slices)))
    return None


def factorized_route(
    slices_pair: tuple[mp.Mapping, mp.Mapping],
    elems_pair: tuple[mp.Mapping, mp.Mapping],
    sizes: PyMapping[str, int],
    pes: int,
    cluster_slices: int,
) -> tuple[ly.SwitchConfig, int] | None:
    return switch_route(slices_pair, elems_pair, sizes, (pes, cluster_slices))


def trf_switch_pair(
    src_v: sc.ValueType, dst_v: sc.ValueType, eff: PyMapping[str, int], mach: Machine
) -> tuple[tuple[ly.SwitchConfig, int], tuple[ly.SwitchConfig, int] | None] | None:
    """Resolves `(data_hit, scale_hit)` switch configs for `Dm->Trf` or `Scaled` transfers."""
    pes = mach.chip.cluster.pes
    cl_sl = pes * mach.chip.cluster.pe.slices

    def check_one(src: sc.Dm, dst: sc.Trf | sc.Vrf) -> tuple[ly.SwitchConfig, int] | None:
        if (
            src.scalar != dst.scalar
            or src.chip != dst.chip
            or src.cluster.allocated(eff) != dst.cluster.allocated(eff)
            or src.slice.allocated(eff) != dst.slice.allocated(eff)
            or covers_slice(src.slice, dst.slice, eff)
        ):
            return None
        dst_el = (
            mp.Pair(left=dst.lane, right=dst.element) if isinstance(dst, sc.Trf) else dst.element
        )
        pkt_el = packet_elems(src.scalar, mach)
        sa, da = mapping_atoms(src.element, eff), mapping_atoms(dst_el, eff)
        sp_s = split_atoms(sa, pkt_el) if sa else None
        sp_d = split_atoms(da, pkt_el) if da else None
        if sp_s is None or sp_d is None or sp_s[1] != sp_d[1]:
            return None
        dst_t: mp.Mapping = (
            mp.Pair(left=dst.lane, right=mp.Stride(inner=dst.element, stride=pkt_el))
            if isinstance(dst, sc.Trf)
            else mp.Stride(inner=dst.element, stride=pkt_el)
        )
        hit = switch_route(
            (src.slice, dst.slice),
            (mp.Stride(inner=src.element, stride=pkt_el), dst_t),
            eff,
            (pes, cl_sl),
            pkt_elems=1,
        )
        if hit is not None and isinstance(hit[0], ly.Broadcast1 | ly.TransposedBroadcast1):
            r = hit[0].slice1 if isinstance(hit[0], ly.Broadcast1) else hit[0].slice0
            if (ot := split_atoms(sp_d[0], r)) is None or ot[0] != sp_s[0]:
                return None
        if (
            hit is not None
            and isinstance(hit[0], ly.CustomBroadcast)
            and (hit[1] <= 1 or (ot := split_atoms(sp_d[0], hit[1])) is None or ot[0] != sp_s[0])
        ):
            return None
        return hit

    if isinstance(src_v, sc.Dm) and isinstance(dst_v, sc.Trf):
        return (h, None) if (h := check_one(src_v, dst_v)) is not None else None
    if (
        isinstance(src_v, sc.Scaled)
        and isinstance(dst_v, sc.Scaled)
        and src_v.format == dst_v.format
        and isinstance(src_v.data, sc.Dm)
        and isinstance(src_v.scale, sc.Dm)
        and isinstance(dst_v.data, sc.Trf)
        and isinstance(dst_v.scale, sc.Vrf)
    ):
        d_hit, s_hit = check_one(src_v.data, dst_v.data), check_one(src_v.scale, dst_v.scale)
        return (d_hit, s_hit) if d_hit is not None and s_hit is not None else None
    return None


def component_switch_config(
    src: sc.UnscaledTensor,
    dst: sc.UnscaledTensor,
    sizes: PyMapping[str, int],
    machine: Machine,
) -> ly.SwitchConfig | None:
    """Derives the exact `SwitchConfig` for one unscaled transfer stream `(src -> dst)`."""
    if src == dst:
        return ly.Forwarding()
    if isinstance(src, sc.Dm) and isinstance(dst, sc.Trf):
        hit = trf_switch_pair(src, dst, sizes, machine)
        return hit[0][0] if hit is not None else None
    if isinstance(src, sc.Dm) and isinstance(dst, sc.Dm | sc.Vrf):
        pes = machine.chip.cluster.pes
        cl_sl = pes * machine.chip.cluster.pe.slices
        pkt_el = packet_elems(src.scalar, machine)
        fr = switch_route(
            (src.slice, dst.slice),
            (src.element, dst.element),
            sizes,
            (pes, cl_sl),
            pkt_elems=pkt_el,
        )
        return fr[0] if fr is not None else None
    return None
