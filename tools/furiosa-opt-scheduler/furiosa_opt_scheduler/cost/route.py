"""Shared coordinate atom extraction and Rust-parity `SwitchConfig` route matching."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping

from ..ir import mapping as mp
from ..ir import switch as ly
from ..machine import Machine
from .atoms import NON_NAMED, Atom, divisors, local_slice_cover, mapping_atoms, split_atoms

__all__ = ["packet_elems", "switch_route"]


def packet_elems(scalar: mp.Scalar, machine: Machine) -> int:
    """Hardware switch packet width in elements (`packet_bytes // scalar.byte_size(1)`)."""
    pkt_b = machine.chip.cluster.switch.packet_bytes
    return max(1, pkt_b // max(1, scalar.byte_size(1)))


def switch_route(
    slices_pair: tuple[mp.Mapping, mp.Mapping],
    elems_pair: tuple[mp.Mapping, mp.Mapping],
    sizes: PyMapping[str, int],
    cluster: tuple[int, int],
    pkt_elems: int,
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
    if pkt_elems > 1:
        sp_i = split_atoms(in_el, pkt_elems)
        sp_o = split_atoms(out_el, pkt_elems)
        if sp_i is None or sp_o is None or sp_i[1] != sp_o[1]:
            return None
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
        return all(b[0] != atom[0] or a_end <= b[1] or b[1] * b[2] <= atom[1] for b in atoms)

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
        for ring in (1 << k for k in range(1, slices.bit_length())):
            if (
                (is_o := split_atoms(in_sl, ring))
                and (os_o := split_atoms(out_sl, ring))
                and is_o[0] == os_o[0]
            ):
                return (ly.CustomBroadcast(ring_size=ring), min(pes, max(2, ring)))
        return (ly.CustomBroadcast(ring_size=slices), min(pes, max(2, slices)))
    return None
