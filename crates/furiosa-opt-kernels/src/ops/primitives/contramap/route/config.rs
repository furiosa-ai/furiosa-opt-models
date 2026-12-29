//! Compile-time switch route, broadcast, and permutation layout derivation.

use core::marker::{ConstParamTy, PhantomData};

use furiosa_opt_std::prelude::*;

use crate::ops::primitives::method::SLICES;
use crate::tensor::map::{ConstMap, ConstMapping};

type RouteMarker<S, E, DS, DE, P> = PhantomData<fn() -> (S, E, DS, DE, P)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BroadcastLayout {
    pub(super) config: SwitchConfig,
    pub(super) slice1: usize,
    pub(super) dst_post: usize,
    pub(super) permute: bool,
}

impl BroadcastLayout {
    pub(super) const NONE: Self = Self {
        config: SwitchConfig::Forwarding,
        slice1: 1,
        dst_post: 1,
        permute: false,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InterLayout {
    pub(super) config: SwitchConfig,
    pub(super) slice1: usize,
    pub(super) src_post: usize,
    pub(super) dst_post: usize,
    pub(super) permute: bool,
}

impl InterLayout {
    pub(super) const NONE: Self = Self {
        config: SwitchConfig::Forwarding,
        slice1: 1,
        src_post: 1,
        dst_post: 1,
        permute: false,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub(super) enum Part {
    BroadcastPost,
    BroadcastSlice,
    InterSlice,
    InterSource,
    InterTarget,
    Ring,
    RingOuter,
}

#[derive(Clone, Debug)]
pub(super) struct Extent<const PART: Part, const PRE: bool, SS, SE, DS, DE, P>(
    PhantomData<(SS, SE, DS, DE, P)>,
);

impl<
    const PART: Part,
    const PRE: bool,
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for Extent<PART, PRE, SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new(match PART {
        Part::BroadcastPost => "BroadcastPost",
        Part::BroadcastSlice => "BroadcastSlice",
        Part::InterSlice => "InterSlice",
        Part::InterSource => "InterSource",
        Part::InterTarget => "InterTarget",
        Part::Ring => "Ring",
        Part::RingOuter => "RingOuter",
    });
    const SIZE: usize = {
        let (extent, slices) = match PART {
            Part::Ring => (Route::<SS, SE, DS, DE, P>::transpose_dims().0, 1),
            Part::RingOuter => (Route::<SS, SE, DS, DE, P>::transpose_dims().1, 1),
            Part::BroadcastSlice => (Route::<SS, SE, DS, DE, P>::broadcast_layout().slice1, 1),
            Part::BroadcastPost => (Route::<SS, SE, DS, DE, P>::broadcast_layout().dst_post, 1),
            Part::InterSlice => (Route::<SS, SE, DS, DE, P>::inter_layout().slice1, 1),
            Part::InterSource => {
                let layout = Route::<SS, SE, DS, DE, P>::inter_layout();
                (layout.src_post, layout.slice1)
            }
            Part::InterTarget => {
                let layout = Route::<SS, SE, DS, DE, P>::inter_layout();
                (layout.dst_post, layout.slice1)
            }
        };
        if PRE { extent * slices } else { extent }
    };
}

/// Compile-time switch route derived from `(SrcSlice, SrcElem) -> (DstSlice, DstElem)` with
/// innermost flit packet `Packet`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Route<SrcSlice, SrcElem, DstSlice, DstElem, Packet>(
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
    pub(super) const CONFIG: SwitchConfig = Self::derive();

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

    pub(super) const fn inter_layout() -> InterLayout {
        let (Some((in_t, _)), Some((out_t, _))) = (
            SrcElem::MAP.try_split_tail(Packet::SIZE),
            DstElem::MAP.try_split_tail(Packet::SIZE),
        ) else {
            return InterLayout::NONE;
        };
        let (in_s, out_s) = (SrcSlice::MAP, DstSlice::MAP);
        if in_s.size() != out_s.size() || in_t.size() != out_t.size() {
            return InterLayout::NONE;
        }
        if Route::matches_outer(in_s, out_s, in_s, in_t) && in_t.eq(out_t) {
            return InterLayout::NONE;
        }
        if in_t.eq(out_t) && Route::transpose(in_s, out_s, in_t).is_some() {
            return InterLayout::NONE;
        }
        if Route::inter_transpose(in_s, in_t, out_s, out_t).is_some() {
            return InterLayout::NONE;
        }
        match Route::permuted_inter(in_s, in_t, out_s, out_t) {
            Some(layout) => layout,
            None => InterLayout::NONE,
        }
    }

    pub(super) const fn broadcast_layout() -> BroadcastLayout {
        let (Some((in_t, _)), Some((out_t, _))) = (
            SrcElem::MAP.try_split_tail(Packet::SIZE),
            DstElem::MAP.try_split_tail(Packet::SIZE),
        ) else {
            return BroadcastLayout::NONE;
        };
        let (in_s, out_s) = (SrcSlice::MAP, DstSlice::MAP);
        if in_s.size() != out_s.size()
            || out_t.size() <= in_t.size()
            || !out_t.size().is_multiple_of(in_t.size())
        {
            return BroadcastLayout::NONE;
        }
        let ratio = out_t.size() / in_t.size();
        if !ratio.is_power_of_two() || !in_s.size().is_multiple_of(ratio) {
            return BroadcastLayout::NONE;
        }
        if Route::broadcast1(in_s, in_t, out_s, out_t, ratio).is_some()
            || Route::transposed_bcast1(in_s, in_t, out_s, out_t, ratio).is_some()
            || Route::broadcast01(in_s, in_t, out_s, out_t, ratio).is_some()
        {
            return BroadcastLayout::NONE;
        }
        match Route::permuted_bcast1(in_s, in_t, out_s, out_t, ratio) {
            Some(layout) => layout,
            None => BroadcastLayout::NONE,
        }
    }

    const fn transpose_dims() -> (usize, usize) {
        match Self::CONFIG {
            SwitchConfig::Transpose { slice1, slice0 } => (slice1 * slice0, slice1),
            _ => (1, 1),
        }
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
            if let Some(layout) = Self::permuted_inter(in_slice, in_time, out_slice, out_time) {
                return layout.config;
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
                if let Some(layout) =
                    Self::permuted_bcast1(in_slice, in_time, out_slice, out_time, ratio)
                {
                    return layout.config;
                }
            }
        }
        Self::custom_broadcast(in_slice, in_time, out_slice, out_time)
    }

    pub(super) const fn broadcast1(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
        slice1: usize,
    ) -> Option<SwitchConfig> {
        let Some((ot_outer, ot_moved)) = out_time.try_split_tail(slice1) else {
            return None;
        };
        if !ot_outer.eq(in_time) {
            return None;
        }
        let max_s0 = in_slice.size() / slice1;
        let mut slice0 = 1;
        while slice0 <= max_s0 {
            if let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                && let Some((s2, s1)) = s21.try_split_tail(slice1)
                && let Some((os21, os0)) = out_slice.try_split_tail(slice0)
                && let Some((os2, os1)) = os21.try_split_tail(slice1)
                && Self::matches_outer(s2, os2, in_slice, in_time)
                && s0.eq(os0)
                && s1.eq(ot_moved)
                && os1.disjoint(in_slice)
                && os1.disjoint(in_time)
            {
                return Some(SwitchConfig::Broadcast1 { slice1, slice0 });
            }
            slice0 *= 2;
        }
        None
    }

    const fn matches_outer(
        src: ConstMap,
        dst: ConstMap,
        in_slice: ConstMap,
        in_time: ConstMap,
    ) -> bool {
        src.eq(dst) || src.matches_broadcast(dst, in_slice, in_time)
    }

    const fn transpose(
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

    const fn inter_transpose(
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

    const fn transposed_bcast1(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
        slice0: usize,
    ) -> Option<SwitchConfig> {
        let Some((ot_outer, ot_moved)) = out_time.try_split_tail(slice0) else {
            return None;
        };
        if !ot_outer.eq(in_time) {
            return None;
        }
        let max_s1 = in_slice.size() / slice0;
        let mut slice1 = 1;
        while slice1 <= max_s1 {
            if let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                && let Some((s2, s1)) = s21.try_split_tail(slice1)
                && let Some((os2b, os1)) = out_slice.try_split_tail(slice1)
                && let Some((os2, obcast)) = os2b.try_split_tail(slice0)
                && s2.eq(os2)
                && s1.eq(os1)
                && s0.eq(ot_moved)
                && obcast.disjoint(in_slice)
                && obcast.disjoint(in_time)
            {
                return Some(SwitchConfig::TransposedBroadcast1 { slice1, slice0 });
            }
            slice1 *= 2;
        }
        None
    }

    const fn broadcast01(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
        ratio: usize,
    ) -> Option<SwitchConfig> {
        let Some((s2, s10)) = in_slice.try_split_tail(ratio) else {
            return None;
        };
        let Some((os2, otile)) = out_slice.try_split_tail(ratio) else {
            return None;
        };
        if !s2.eq(os2) || !otile.disjoint(in_slice) || !otile.disjoint(in_time) {
            return None;
        }
        let in_t = in_time.size();
        let mut slice0 = 1;
        while slice0 <= ratio {
            let slice1 = ratio / slice0;
            if let Some((s1, s0)) = s10.try_split_tail(slice0) {
                let mut time0 = 1;
                while time0 <= in_t {
                    if in_t.is_multiple_of(time0)
                        && let Some((t2, t0)) = in_time.try_split_tail(time0)
                        && let Some((rem1, ot_s0)) = out_time.try_split_tail(slice0)
                        && let Some((rem2, ot_t0)) = rem1.try_split_tail(time0)
                        && let Some((ot_t2, ot_s1)) = rem2.try_split_tail(slice1)
                        && ot_s0.eq(s0)
                        && ot_t0.eq(t0)
                        && ot_s1.eq(s1)
                        && ot_t2.eq(t2)
                    {
                        return Some(SwitchConfig::Broadcast01 {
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
        None
    }

    const fn custom_broadcast(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
    ) -> SwitchConfig {
        let (slices, in_t, out_t) = (in_slice.size(), in_time.size(), out_time.size());
        assert!(
            out_t.is_multiple_of(in_t),
            "Switch CustomBroadcast requires OutTime divisible by InTime"
        );
        let (ot_outer, _) = out_time.split_tail(out_t / in_t);
        assert!(
            ot_outer.eq(in_time),
            "Switch CustomBroadcast must preserve InTime as OutTime outer prefix"
        );
        let mut ring = 1;
        while ring <= slices {
            if slices.is_multiple_of(ring)
                && let Some((is_outer, _)) = in_slice.try_split_tail(ring)
                && let Some((os_outer, _)) = out_slice.try_split_tail(ring)
                && Self::matches_outer(is_outer, os_outer, in_slice, in_time)
            {
                return SwitchConfig::CustomBroadcast { ring_size: ring };
            }
            ring *= 2;
        }
        assert!(
            slices.is_power_of_two(),
            "Switch CustomBroadcast ring_size must be a power of 2 dividing slices"
        );
        SwitchConfig::CustomBroadcast { ring_size: slices }
    }

    const fn permuted_inter(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
    ) -> Option<InterLayout> {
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
                        let rem = in_t / slice1;
                        let mut src_post = 1;
                        while src_post <= rem {
                            if rem.is_multiple_of(src_post)
                                && let Some((st_outer, st_post)) = in_time.try_split_tail(src_post)
                                && let Some((st_pre, st_mid)) = st_outer.try_split_tail(slice1)
                                && Self::matches_outer(st_mid, os1, in_slice, in_time)
                            {
                                let src_rem = st_pre.concat(st_post);
                                let mut dst_post = 1;
                                while dst_post <= rem {
                                    if rem.is_multiple_of(dst_post)
                                        && let Some((dt_outer, dt_post)) =
                                            out_time.try_split_tail(dst_post)
                                        && let Some((dt_pre, dt_mid)) =
                                            dt_outer.try_split_tail(slice1)
                                        && Self::matches_outer(s1, dt_mid, in_slice, in_time)
                                        && Self::matches_outer(
                                            src_rem,
                                            dt_pre.concat(dt_post),
                                            in_slice,
                                            in_time,
                                        )
                                    {
                                        return Some(InterLayout {
                                            config: SwitchConfig::InterTranspose {
                                                slice1,
                                                slice0,
                                                time0: 1,
                                            },
                                            slice1,
                                            src_post,
                                            dst_post,
                                            permute: true,
                                        });
                                    }
                                    dst_post += 1;
                                }
                            }
                            src_post += 1;
                        }
                    }
                    slice0 *= 2;
                }
            }
            ring *= 2;
        }
        None
    }

    const fn permuted_bcast1(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
        slice1: usize,
    ) -> Option<BroadcastLayout> {
        let rem = in_time.size();
        let max_s0 = in_slice.size() / slice1;
        let mut dst_post = 1;
        while dst_post <= rem {
            if rem.is_multiple_of(dst_post)
                && let Some((ot_outer, ot_post)) = out_time.try_split_tail(dst_post)
                && let Some((ot_pre, ot_moved)) = ot_outer.try_split_tail(slice1)
                && ot_pre.concat(ot_post).eq(in_time)
            {
                let mut slice0 = 1;
                while slice0 <= max_s0 {
                    if let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                        && let Some((s2, s1)) = s21.try_split_tail(slice1)
                        && let Some((os21, os0)) = out_slice.try_split_tail(slice0)
                        && let Some((os2, os1)) = os21.try_split_tail(slice1)
                        && Self::matches_outer(s2, os2, in_slice, in_time)
                        && s0.eq(os0)
                        && s1.eq(ot_moved)
                        && os1.disjoint(in_slice)
                        && os1.disjoint(in_time)
                    {
                        return Some(BroadcastLayout {
                            config: SwitchConfig::Broadcast1 { slice1, slice0 },
                            slice1,
                            dst_post,
                            permute: true,
                        });
                    }
                    slice0 *= 2;
                }
            }
            dst_post += 1;
        }
        None
    }
}
