//! The switch configuration a pair of mappings takes, derived at compile time.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::ops::primitives::method::SLICES;
use crate::tensor::map::{ConstMap, ConstMapping};

type RouteMarker<S, E, DS, DE, P> = PhantomData<fn() -> (S, E, DS, DE, P)>;

/// Compile-time switch route derived from `(SrcSlice, SrcElem) -> (DstSlice, DstElem)` with
/// innermost flit packet `Packet`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Route<SrcSlice, SrcElem, DstSlice, DstElem, Packet>(
    RouteMarker<SrcSlice, SrcElem, DstSlice, DstElem, Packet>,
);

impl<SrcSlice, SrcElem, DstSlice, DstElem, Packet>
    Route<SrcSlice, SrcElem, DstSlice, DstElem, Packet>
where
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    DstElem: ConstMapping,
    Packet: Count,
{
    pub const CONFIG: SwitchConfig = Self::derive();

    const fn derive() -> SwitchConfig {
        assert!(
            Packet::SIZE > 0
                && SrcElem::SIZE.is_multiple_of(Packet::SIZE)
                && DstElem::SIZE.is_multiple_of(Packet::SIZE),
            "Switch source and destination elements must divide by packet size"
        );
        if let (Some((src_time, src_pkt)), Some((dst_time, dst_pkt))) = (
            SrcElem::MAP.try_split_tail(Packet::SIZE),
            DstElem::MAP.try_split_tail(Packet::SIZE),
        ) {
            assert!(
                src_pkt.eq(dst_pkt),
                "Switch must preserve innermost packet axes"
            );
            return Route::resolve(SrcSlice::MAP, src_time, DstSlice::MAP, dst_time);
        }
        assert!(
            SrcElem::MAP.eq(DstElem::MAP),
            "Switch flat-flit routing requires identical source and destination element mappings"
        );
        Route::resolve_flat(SrcSlice::MAP, SrcElem::MAP, DstSlice::MAP)
    }
}

impl Route<(), (), (), (), ()> {
    pub(super) const fn resolve_flat(
        in_slice: ConstMap,
        elem: ConstMap,
        out_slice: ConstMap,
    ) -> SwitchConfig {
        let slices = in_slice.size();
        assert!(
            slices == out_slice.size(),
            "Switch input and output slice sizes must match"
        );
        assert!(
            slices > 0 && slices <= SLICES,
            "Switch slice size must be in 1..=256"
        );
        if Self::matches_outer(in_slice, out_slice, in_slice, elem) {
            return SwitchConfig::Forwarding;
        }
        if let Some(cfg) = Self::transpose(in_slice, out_slice, elem) {
            return cfg;
        }
        Self::custom_broadcast(in_slice, elem, out_slice, elem)
    }

    pub(super) const fn resolve(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
    ) -> SwitchConfig {
        let slices = in_slice.size();
        assert!(
            slices == out_slice.size(),
            "Switch input and output slice sizes must match"
        );
        assert!(
            slices > 0 && slices <= SLICES,
            "Switch slice size must be in 1..=256"
        );
        let (in_t, out_t) = (in_time.size(), out_time.size());
        assert!(
            in_t > 0 && out_t >= in_t,
            "Switch output time must be at least input time"
        );
        if Self::matches_outer(in_slice, out_slice, in_slice, in_time) && in_time.eq(out_time) {
            return SwitchConfig::Forwarding;
        }
        if out_t == in_t {
            if in_time.eq(out_time)
                && let Some(cfg) = Self::transpose(in_slice, out_slice, in_time)
            {
                return cfg;
            }
            if let Some(cfg) = Self::inter_transpose(in_slice, in_time, out_slice, out_time) {
                return cfg;
            }
            if let Some(plan) = Self::permuted_inter(in_slice, in_time, out_slice, out_time) {
                return plan.config;
            }
        }
        if out_t > in_t && out_t.is_multiple_of(in_t) {
            let ratio = out_t / in_t;
            if ratio.is_power_of_two() && slices.is_multiple_of(ratio) {
                if let Some(cfg) = Self::broadcast1(in_slice, in_time, out_slice, out_time, ratio) {
                    return cfg;
                }
                if let Some(cfg) =
                    Self::transposed_bcast1(in_slice, in_time, out_slice, out_time, ratio)
                {
                    return cfg;
                }
                if let Some(cfg) = Self::broadcast01(in_slice, in_time, out_slice, out_time, ratio)
                {
                    return cfg;
                }
                if let Some(plan) =
                    Self::permuted_bcast1(in_slice, in_time, out_slice, out_time, ratio)
                {
                    return plan.config;
                }
            }
        }
        Self::custom_broadcast(in_slice, in_time, out_slice, out_time)
    }

    pub(super) const fn matches_outer(
        src: ConstMap,
        dst: ConstMap,
        in_slice: ConstMap,
        in_time: ConstMap,
    ) -> bool {
        src.eq(dst) || src.matches_broadcast(dst, in_slice, in_time)
    }

    pub(super) const fn transpose(
        in_slice: ConstMap,
        out_slice: ConstMap,
        in_time: ConstMap,
    ) -> Option<SwitchConfig> {
        let slices = in_slice.size();
        let mut ring = 4;
        while ring <= slices {
            if slices.is_multiple_of(ring) {
                let mut slice0 = 2;
                while slice0 < ring {
                    let slice1 = ring / slice0;
                    if let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                        && let Some((s2, s1)) = s21.try_split_tail(slice1)
                        && let Some((os20, os1)) = out_slice.try_split_tail(slice1)
                        && let Some((os2, os0)) = os20.try_split_tail(slice0)
                        && Self::matches_outer(s2, os2, in_slice, in_time)
                        && Self::matches_outer(s1, os1, in_slice, in_time)
                        && Self::matches_outer(s0, os0, in_slice, in_time)
                    {
                        return Some(SwitchConfig::Transpose { slice1, slice0 });
                    }
                    slice0 *= 2;
                }
            }
            ring *= 2;
        }
        None
    }

    pub(super) const fn inter_transpose(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
    ) -> Option<SwitchConfig> {
        let (slices, in_t) = (in_slice.size(), in_time.size());
        let mut ring = 2;
        while ring <= slices {
            if slices.is_multiple_of(ring) {
                let mut slice0 = 1;
                while slice0 < ring {
                    let slice1 = ring / slice0;
                    if in_t.is_multiple_of(slice1)
                        && let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                        && let Some((s2, s1)) = s21.try_split_tail(slice1)
                        && let Some((os21, os0)) = out_slice.try_split_tail(slice0)
                        && let Some((os2, os1)) = os21.try_split_tail(slice1)
                        && Self::matches_outer(s2, os2, in_slice, in_time)
                        && Self::matches_outer(s0, os0, in_slice, in_time)
                    {
                        let max_t0 = in_t / slice1;
                        let mut time0 = 1;
                        while time0 <= max_t0 {
                            if max_t0.is_multiple_of(time0)
                                && let Some((t21, t0)) = in_time.try_split_tail(time0)
                                && let Some((t2, t1)) = t21.try_split_tail(slice1)
                                && let Some((ot20, ot1)) = out_time.try_split_tail(slice1)
                                && let Some((ot2, ot0)) = ot20.try_split_tail(time0)
                                && Self::matches_outer(t1, os1, in_slice, in_time)
                                && Self::matches_outer(t2, ot2, in_slice, in_time)
                                && Self::matches_outer(t0, ot0, in_slice, in_time)
                                && Self::matches_outer(s1, ot1, in_slice, in_time)
                            {
                                return Some(SwitchConfig::InterTranspose {
                                    slice1,
                                    slice0,
                                    time0,
                                });
                            }
                            time0 += 1;
                        }
                    }
                    slice0 *= 2;
                }
            }
            ring *= 2;
        }
        None
    }
}
