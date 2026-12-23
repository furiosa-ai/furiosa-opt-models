//! Compile-time `SwitchConfig` resolution across all 7 switch topologies from `(SrcSlice, SrcElem)`
//! to `(DstSlice, DstElem)`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::map::{ConstMap, ConstMapping, SizeOf};
use crate::specialize::SLICES;

type RouteMarker<S, E, DS, DE, P> = PhantomData<fn() -> (S, E, DS, DE, P)>;

pub trait NonBroadcast: M {}
impl<const SIZE: usize> !NonBroadcast for Broadcast<SIZE> {}
impl<A: AxisName> NonBroadcast for Symbol<A> {}
impl<L: M, F: Count> NonBroadcast for Stride<L, F> {}
impl<L: M, F: Count> NonBroadcast for Modulo<L, F> {}
impl<L: M, F: Count> NonBroadcast for Resize<L, F> {}
impl<L: M, F: Count, const KIND: PaddingKind> NonBroadcast for Padding<L, F, KIND> {}
impl<L: M, R: M> NonBroadcast for Pair<L, R> {}

pub trait NonPair: M {}
impl<const SIZE: usize> NonPair for Broadcast<SIZE> {}
impl<A: AxisName> NonPair for Symbol<A> {}
impl<L: M, F: Count> NonPair for Stride<L, F> {}
impl<L: M, F: Count> NonPair for Modulo<L, F> {}
impl<L: M, F: Count> NonPair for Resize<L, F> {}
impl<L: M, F: Count, const KIND: PaddingKind> NonPair for Padding<L, F, KIND> {}
impl<L: M, R: M> !NonPair for Pair<L, R> {}

/// Relabels matching-size `Broadcast<N>` slice slots in `Self` to `Dst`'s axes before `.switch()`.
pub trait AlignSlice<Dst: M>: M {
    type Aligned: M;
}

impl<const SIZE: usize, Dst: M> AlignSlice<Dst> for Broadcast<SIZE> {
    type Aligned = Dst;
}

impl<S: NonBroadcast + NonPair, Dst: M> AlignSlice<Dst> for S {
    type Aligned = S;
}

impl<SL, SR, Dst> AlignSlice<Dst> for Pair<SL, SR>
where
    SL: AlignSlice<Stride<Dst, Symbol<SizeOf<SR>>>>,
    SR: AlignSlice<Modulo<Dst, Symbol<SizeOf<SR>>>> + 'static,
    Dst: M,
{
    type Aligned = Pair<SL::Aligned, SR::Aligned>;
}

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
    pub const CONFIG: SwitchConfig = route::<SrcSlice, SrcElem, DstSlice, DstElem, Packet>();

    pub const fn config() -> SwitchConfig {
        Self::CONFIG
    }
}

/// Resolves `SwitchConfig` from `(SrcSlice, SrcTime) -> (DstSlice, DstTime)` at compile time.
pub const fn switch_config<SrcSlice, SrcTime, DstSlice, DstTime>() -> SwitchConfig
where
    SrcSlice: ConstMapping,
    SrcTime: ConstMapping,
    DstSlice: ConstMapping,
    DstTime: ConstMapping,
{
    resolve(SrcSlice::MAP, SrcTime::MAP, DstSlice::MAP, DstTime::MAP)
}

/// Resolves `SwitchConfig` from full in-slice `(SrcSlice, SrcElem) -> (DstSlice, DstElem)` split by
/// innermost packet `Packet`.
pub const fn route<SrcSlice, SrcElem, DstSlice, DstElem, Packet>() -> SwitchConfig
where
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    DstElem: ConstMapping,
    Packet: Count,
{
    assert!(
        Packet::SIZE > 0
            && SrcElem::SIZE.is_multiple_of(Packet::SIZE)
            && DstElem::SIZE.is_multiple_of(Packet::SIZE),
        "Switch source and destination elements must divide by packet size"
    );
    if let (Some((src_time, src_pkt)), Some((dst_time, dst_pkt))) = (
        SrcElem::MAP.try_split_inner(Packet::SIZE),
        DstElem::MAP.try_split_inner(Packet::SIZE),
    ) {
        assert!(
            src_pkt.eq(dst_pkt),
            "Switch must preserve innermost packet axes"
        );
        return resolve(SrcSlice::MAP, src_time, DstSlice::MAP, dst_time);
    }
    assert!(
        SrcElem::MAP.eq(DstElem::MAP),
        "Switch flat-flit routing requires identical source and destination element mappings"
    );
    resolve_flat(SrcSlice::MAP, SrcElem::MAP, DstSlice::MAP)
}

const fn resolve_flat(in_slice: ConstMap, elem: ConstMap, out_slice: ConstMap) -> SwitchConfig {
    let slices = in_slice.size();
    assert!(
        slices == out_slice.size(),
        "Switch input and output slice sizes must match"
    );
    assert!(
        slices > 0 && slices <= SLICES,
        "Switch slice size must be in 1..=256"
    );
    if matches_outer(in_slice, out_slice, in_slice, elem) {
        return SwitchConfig::Forwarding;
    }
    if let Some(cfg) = transpose(in_slice, out_slice) {
        return cfg;
    }
    custom_broadcast(in_slice, elem, out_slice, elem)
}

const fn resolve(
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
    if matches_outer(in_slice, out_slice, in_slice, in_time) && in_time.eq(out_time) {
        return SwitchConfig::Forwarding;
    }
    if out_t == in_t {
        if in_time.eq(out_time)
            && let Some(cfg) = transpose(in_slice, out_slice)
        {
            return cfg;
        }
        if let Some(cfg) = inter_transpose(in_slice, in_time, out_slice, out_time) {
            return cfg;
        }
        if let Some(plan) = permuted_inter_transpose(in_slice, in_time, out_slice, out_time) {
            return plan.config;
        }
    }
    if out_t > in_t && out_t.is_multiple_of(in_t) {
        let ratio = out_t / in_t;
        if ratio.is_power_of_two() && slices.is_multiple_of(ratio) {
            if let Some(cfg) = broadcast1(in_slice, in_time, out_slice, out_time, ratio) {
                return cfg;
            }
            if let Some(cfg) = transposed_broadcast1(in_slice, in_time, out_slice, out_time, ratio)
            {
                return cfg;
            }
            if let Some(cfg) = broadcast01(in_slice, in_time, out_slice, out_time, ratio) {
                return cfg;
            }
        }
    }
    custom_broadcast(in_slice, in_time, out_slice, out_time)
}

const fn transpose(in_slice: ConstMap, out_slice: ConstMap) -> Option<SwitchConfig> {
    let slices = in_slice.size();
    let mut ring = 4;
    while ring <= slices {
        if slices.is_multiple_of(ring) {
            let mut slice0 = 2;
            while slice0 < ring {
                let slice1 = ring / slice0;
                if let Some((s21, s0)) = in_slice.try_split_inner(slice0)
                    && let Some((s2, s1)) = s21.try_split_inner(slice1)
                    && let Some((os20, os1)) = out_slice.try_split_inner(slice1)
                    && let Some((os2, os0)) = os20.try_split_inner(slice0)
                    && s2.eq(os2)
                    && s1.eq(os1)
                    && s0.eq(os0)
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

const fn matches_outer(
    src: ConstMap,
    dst: ConstMap,
    in_slice: ConstMap,
    in_time: ConstMap,
) -> bool {
    src.eq(dst) || src.matches_broadcast(dst, in_slice, in_time)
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
                    && let Some((s21, s0)) = in_slice.try_split_inner(slice0)
                    && let Some((s2, s1)) = s21.try_split_inner(slice1)
                    && let Some((os21, os0)) = out_slice.try_split_inner(slice0)
                    && let Some((os2, os1)) = os21.try_split_inner(slice1)
                    && matches_outer(s2, os2, in_slice, in_time)
                    && matches_outer(s0, os0, in_slice, in_time)
                {
                    let max_t0 = in_t / slice1;
                    let mut time0 = 1;
                    while time0 <= max_t0 {
                        if max_t0.is_multiple_of(time0)
                            && let Some((t21, t0)) = in_time.try_split_inner(time0)
                            && let Some((t2, t1)) = t21.try_split_inner(slice1)
                            && let Some((ot20, ot1)) = out_time.try_split_inner(slice1)
                            && let Some((ot2, ot0)) = ot20.try_split_inner(time0)
                            && matches_outer(t1, os1, in_slice, in_time)
                            && matches_outer(t2, ot2, in_slice, in_time)
                            && matches_outer(t0, ot0, in_slice, in_time)
                            && matches_outer(s1, ot1, in_slice, in_time)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InterPlan {
    pub(crate) config: SwitchConfig,
    pub(crate) slice1: usize,
    pub(crate) src_post: usize,
    pub(crate) dst_post: usize,
    pub(crate) permute: bool,
}

impl InterPlan {
    const NONE: Self = Self {
        config: SwitchConfig::Forwarding,
        slice1: 1,
        src_post: 1,
        dst_post: 1,
        permute: false,
    };
}

pub(crate) const fn inter_plan<SrcSlice, SrcElem, DstSlice, DstElem, Packet>() -> InterPlan
where
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    DstElem: ConstMapping,
    Packet: Count,
{
    let (Some((in_t, _)), Some((out_t, _))) = (
        SrcElem::MAP.try_split_inner(Packet::SIZE),
        DstElem::MAP.try_split_inner(Packet::SIZE),
    ) else {
        return InterPlan::NONE;
    };
    let (in_s, out_s) = (SrcSlice::MAP, DstSlice::MAP);
    if in_s.size() != out_s.size() || in_t.size() != out_t.size() {
        return InterPlan::NONE;
    }
    if matches_outer(in_s, out_s, in_s, in_t) && in_t.eq(out_t) {
        return InterPlan::NONE;
    }
    if in_t.eq(out_t) && transpose(in_s, out_s).is_some() {
        return InterPlan::NONE;
    }
    if inter_transpose(in_s, in_t, out_s, out_t).is_some() {
        return InterPlan::NONE;
    }
    match permuted_inter_transpose(in_s, in_t, out_s, out_t) {
        Some(plan) => plan,
        None => InterPlan::NONE,
    }
}

#[derive(Clone, Debug)]
pub(crate) struct InterSlice1<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for InterSlice1<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("InterSlice1");
    const SIZE: usize = inter_plan::<SS, SE, DS, DE, P>().slice1;
}

#[derive(Clone, Debug)]
pub(crate) struct InterSrcPost<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for InterSrcPost<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("InterSrcPost");
    const SIZE: usize = inter_plan::<SS, SE, DS, DE, P>().src_post;
}

#[derive(Clone, Debug)]
pub(crate) struct InterSrcPreDiv<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for InterSrcPreDiv<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("InterSrcPreDiv");
    const SIZE: usize = {
        let p = inter_plan::<SS, SE, DS, DE, P>();
        p.slice1 * p.src_post
    };
}

#[derive(Clone, Debug)]
pub(crate) struct InterDstPost<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for InterDstPost<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("InterDstPost");
    const SIZE: usize = inter_plan::<SS, SE, DS, DE, P>().dst_post;
}

#[derive(Clone, Debug)]
pub(crate) struct InterDstPreDiv<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for InterDstPreDiv<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("InterDstPreDiv");
    const SIZE: usize = {
        let p = inter_plan::<SS, SE, DS, DE, P>();
        p.slice1 * p.dst_post
    };
}

const fn permuted_inter_transpose(
    in_slice: ConstMap,
    in_time: ConstMap,
    out_slice: ConstMap,
    out_time: ConstMap,
) -> Option<InterPlan> {
    let (slices, in_t) = (in_slice.size(), in_time.size());
    let mut ring = 2;
    while ring <= slices {
        if slices.is_multiple_of(ring) {
            let mut slice0 = 1;
            while slice0 < ring {
                let slice1 = ring / slice0;
                if in_t.is_multiple_of(slice1)
                    && let Some((s21, s0)) = in_slice.try_split_inner(slice0)
                    && let Some((s2, s1)) = s21.try_split_inner(slice1)
                    && let Some((os21, os0)) = out_slice.try_split_inner(slice0)
                    && let Some((os2, os1)) = os21.try_split_inner(slice1)
                    && matches_outer(s2, os2, in_slice, in_time)
                    && matches_outer(s0, os0, in_slice, in_time)
                {
                    let rem = in_t / slice1;
                    let mut src_post = 1;
                    while src_post <= rem {
                        if rem.is_multiple_of(src_post)
                            && let Some((st_outer, st_post)) = in_time.try_split_inner(src_post)
                            && let Some((st_pre, st_mid)) = st_outer.try_split_inner(slice1)
                            && matches_outer(st_mid, os1, in_slice, in_time)
                        {
                            let src_rem = st_pre.concat(st_post);
                            let mut dst_post = 1;
                            while dst_post <= rem {
                                if rem.is_multiple_of(dst_post)
                                    && let Some((dt_outer, dt_post)) =
                                        out_time.try_split_inner(dst_post)
                                    && let Some((dt_pre, dt_mid)) = dt_outer.try_split_inner(slice1)
                                    && matches_outer(s1, dt_mid, in_slice, in_time)
                                    && matches_outer(
                                        src_rem,
                                        dt_pre.concat(dt_post),
                                        in_slice,
                                        in_time,
                                    )
                                {
                                    return Some(InterPlan {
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

const fn broadcast1(
    in_slice: ConstMap,
    in_time: ConstMap,
    out_slice: ConstMap,
    out_time: ConstMap,
    slice1: usize,
) -> Option<SwitchConfig> {
    let Some((ot_outer, ot_moved)) = out_time.try_split_inner(slice1) else {
        return None;
    };
    if !ot_outer.eq(in_time) {
        return None;
    }
    let max_s0 = in_slice.size() / slice1;
    let mut slice0 = 1;
    while slice0 <= max_s0 {
        if let Some((s21, s0)) = in_slice.try_split_inner(slice0)
            && let Some((s2, s1)) = s21.try_split_inner(slice1)
            && let Some((os21, os0)) = out_slice.try_split_inner(slice0)
            && let Some((os2, os1)) = os21.try_split_inner(slice1)
            && matches_outer(s2, os2, in_slice, in_time)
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

const fn transposed_broadcast1(
    in_slice: ConstMap,
    in_time: ConstMap,
    out_slice: ConstMap,
    out_time: ConstMap,
    slice0: usize,
) -> Option<SwitchConfig> {
    let Some((ot_outer, ot_moved)) = out_time.try_split_inner(slice0) else {
        return None;
    };
    if !ot_outer.eq(in_time) {
        return None;
    }
    let max_s1 = in_slice.size() / slice0;
    let mut slice1 = 1;
    while slice1 <= max_s1 {
        if let Some((s21, s0)) = in_slice.try_split_inner(slice0)
            && let Some((s2, s1)) = s21.try_split_inner(slice1)
            && let Some((os2b, os1)) = out_slice.try_split_inner(slice1)
            && let Some((os2, obcast)) = os2b.try_split_inner(slice0)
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
    let Some((s2, s10)) = in_slice.try_split_inner(ratio) else {
        return None;
    };
    let Some((os2, otile)) = out_slice.try_split_inner(ratio) else {
        return None;
    };
    if !s2.eq(os2) || !otile.disjoint(in_slice) || !otile.disjoint(in_time) {
        return None;
    }
    let in_t = in_time.size();
    let mut slice0 = 1;
    while slice0 <= ratio {
        let slice1 = ratio / slice0;
        if let Some((s1, s0)) = s10.try_split_inner(slice0) {
            let mut time0 = 1;
            while time0 <= in_t {
                if in_t.is_multiple_of(time0)
                    && let Some((t2, t0)) = in_time.try_split_inner(time0)
                    && let Some((rem1, ot_s0)) = out_time.try_split_inner(slice0)
                    && let Some((rem2, ot_t0)) = rem1.try_split_inner(time0)
                    && let Some((ot_t2, ot_s1)) = rem2.try_split_inner(slice1)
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
    let (ot_outer, _) = out_time.split_inner(out_t / in_t);
    assert!(
        ot_outer.eq(in_time),
        "Switch CustomBroadcast must preserve InTime as OutTime outer prefix"
    );
    let mut ring = 1;
    while ring <= slices {
        if slices.is_multiple_of(ring)
            && let Some((is_outer, _)) = in_slice.try_split_inner(ring)
            && let Some((os_outer, _)) = out_slice.try_split_inner(ring)
            && matches_outer(is_outer, os_outer, in_slice, in_time)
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

#[cfg(test)]
mod tests {
    use super::*;

    axes![
        Hidden = 4096,
        QWidth = 4096,
        Cap = 512,
        OutGroups = 32,
        A = 16,
        B = 16,
        C = 256,
        D = 64,
        T = 8
    ];

    /// Identical slice and time mappings resolve to `Forwarding`.
    #[test]
    fn resolves_forwarding() {
        let cfg = const { switch_config::<m![C], m![T], m![C], m![T]>() };
        assert_eq!(cfg, SwitchConfig::Forwarding);
    }

    /// Pure slice swaps matching `switch_assertions::transpose` resolve to `Transpose`.
    #[test]
    fn resolves_transpose() {
        let single =
            const { switch_config::<m![C], m![T], m![C / 64, C % 2, C / 2 % 32], m![T]>() };
        assert_eq!(
            single,
            SwitchConfig::Transpose {
                slice1: 32,
                slice0: 2,
            }
        );

        let three = const {
            switch_config::<
                m![C / 128, C / 8 % 16, C % 8],
                m![T],
                m![C / 128, C % 8, C / 8 % 16],
                m![T],
            >()
        };
        assert_eq!(
            three,
            SwitchConfig::Transpose {
                slice1: 16,
                slice0: 8,
            }
        );

        let split = const {
            switch_config::<m![C / 16, C % 16], m![T], m![C / 16, C % 4, C / 4 % 4], m![T]>()
        };
        assert_eq!(
            split,
            SwitchConfig::Transpose {
                slice1: 4,
                slice0: 4,
            }
        );
    }

    /// Slice-time swaps resolve to `InterTranspose` for both general and degenerate cases.
    #[test]
    fn resolves_inter_transpose() {
        let general = const {
            switch_config::<m![C], m![T], m![C / 32, T / 2 % 2, C % 16], m![T / 4, T % 2, C / 16 % 2]>(
            )
        };
        assert_eq!(
            general,
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 16,
                time0: 2,
            }
        );

        type SrcSlice = m![Hidden / 16];
        type SrcElem = m![Cap % (Cap / 4), Cap % (Cap / 2) / (Cap / 4), Hidden % 16];
        type DstSlice = m![Hidden / 32, Cap % (Cap / 2) / (Cap / 4)];
        type DstElem = m![Cap % (Cap / 4), Hidden % 32];
        let from_route = Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::config();
        assert_eq!(
            from_route,
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 1,
                time0: 1,
            }
        );
    }

    /// Single-dimension slice-to-time broadcast resolves to `Broadcast1`.
    #[test]
    fn resolves_broadcast1() {
        type InSlice = m![Hidden / 1024, Cap / (Cap / 4), QWidth % 2048 / 128];
        type OutSlice = m![Hidden / 256, QWidth % 2048 / 128];
        type InTime = m![Cap % 8, QWidth % 128 / 64];
        type OutTime = m![Cap % 8, QWidth % 128 / 64, Cap / (Cap / 4)];
        let cfg = const { switch_config::<InSlice, InTime, OutSlice, OutTime>() };
        assert_eq!(
            cfg,
            SwitchConfig::Broadcast1 {
                slice1: 4,
                slice0: 16,
            }
        );
    }

    /// Interleaved slice0/slice1 broadcast with `time0` resolves to `Broadcast01`.
    #[test]
    fn resolves_broadcast01() {
        let cfg = const {
            switch_config::<m![C], m![T], m![C / 4, D % 4], m![T / 2, C / 2 % 2, T % 2, C % 2]>()
        };
        assert_eq!(
            cfg,
            SwitchConfig::Broadcast01 {
                slice1: 2,
                slice0: 2,
                time0: 2,
            }
        );

        let split_time =
            const { switch_config::<m![C], m![T], m![C / 4, D % 4], m![T / 2, C % 4, T % 2]>() };
        assert_eq!(
            split_time,
            SwitchConfig::Broadcast01 {
                slice1: 4,
                slice0: 1,
                time0: 2,
            }
        );
    }

    /// Swapped slice0-to-time broadcast resolves to `TransposedBroadcast1`.
    #[test]
    fn resolves_transposed_broadcast1() {
        type InSlice = m![Hidden % 1024 / 32, Cap / (Cap / 8)];
        type OutSlice = m![OutGroups, Hidden % 1024 / 128];
        type InTime = m![Cap % 8, Cap % 16 / 8];
        type OutTime = m![Cap % 8, Cap % 16 / 8, Hidden % 128 / 32, Cap / (Cap / 8)];
        let cfg = const { switch_config::<InSlice, InTime, OutSlice, OutTime>() };
        assert_eq!(
            cfg,
            SwitchConfig::TransposedBroadcast1 {
                slice1: 8,
                slice0: 32,
            }
        );
    }

    /// Multi-factor non-regular slice permutation resolves to `CustomBroadcast` with minimal ring.
    #[test]
    fn resolves_custom_broadcast() {
        let cfg =
            const { switch_config::<m![A, B], m![T], m![B % 4, B / 4, A % 4, A / 4], m![T]>() };
        assert_eq!(cfg, SwitchConfig::CustomBroadcast { ring_size: 256 });
    }

    /// Padded `1 # 8` slice axes resolve to `CustomBroadcast` while `Broadcast<8>` resolves to
    /// `Forwarding`.
    #[test]
    fn distinguishes_padded_slice_from_broadcast() {
        axes![ChoiceK = 8, ExpI = 256];
        let padded = const {
            switch_config::<
                m![ChoiceK # 16, 1 # 8, ExpI / 128],
                m![T],
                m![ChoiceK # 16, Hidden % 1024 / 128, ExpI / 128],
                m![T],
            >()
        };
        assert_eq!(padded, SwitchConfig::CustomBroadcast { ring_size: 16 });

        let bcast = const {
            switch_config::<
                m![ChoiceK # 16, 8, ExpI / 128],
                m![T],
                m![ChoiceK # 16, Hidden % 1024 / 128, ExpI / 128],
                m![T],
            >()
        };
        assert_eq!(bcast, SwitchConfig::Forwarding);
    }

    /// Contiguous-payload `InterTranspose` keeps `Hidden % 1024` contiguous in destination `Elem`.
    #[test]
    fn resolves_contiguous_payload_inter_transpose() {
        axes![Grp = 16, Blk = 32];
        type SrcSlice = m![Grp, Hidden % 1024 / 128, 1 # 2];
        type SrcElem = m![Blk / 4, Blk % 4, Hidden % 128];
        type DstSlice = m![Grp, Blk / 4, 1 # 2];
        type DstElem = m![Blk % 4, Hidden % 1024];
        let cfg = Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::config();
        assert_eq!(
            cfg,
            SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 2,
                time0: 1,
            }
        );
        let plan = const { inter_plan::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>() };
        assert!(plan.permute);
        assert_eq!(plan.slice1, 8);
        assert_eq!(plan.src_post, 32);
        assert_eq!(plan.dst_post, 8);
    }
}
