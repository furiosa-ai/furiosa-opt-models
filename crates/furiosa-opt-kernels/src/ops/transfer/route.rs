//! Compile-time `SwitchConfig` resolution and switch-routed `Dm -> Dm|Trf|Vrf` transfers.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::chunk::dm_chunk;
use super::{Transfer, check_vrf};
use crate::Module;
use crate::ops::describe::{Describe, MethodSpec, OpDesc, SwitchSpec, UnitTag};
use crate::ops::method::{Main, Sub, Switch, TensorUnit};
use crate::specialize::{SLICES, TRF};
use crate::tensor::map::{ConstMap, ConstMapping, SizeOf};
use crate::tensor::mapping::Packet;
use crate::tensor::scaled::{ScaleFormat, Scaled};

type RouteMarker<S, E, DS, DE, P> = PhantomData<fn() -> (S, E, DS, DE, P)>;

/// Relabels matching-size `Broadcast<N>` slice slots in `Self` to `Dst`'s axes before `.switch()`.
pub trait AlignSlice<Dst: M>: M {
    type Aligned: M;
}

impl<const SIZE: usize, Dst: M> AlignSlice<Dst> for Broadcast<SIZE> {
    type Aligned = Dst;
}

impl<A: AxisName, Dst: M> AlignSlice<Dst> for Symbol<A> {
    type Aligned = Self;
}

impl<L: M, F: Count, Dst: M> AlignSlice<Dst> for Stride<L, F> {
    type Aligned = Self;
}

impl<L: M, F: Count, Dst: M> AlignSlice<Dst> for Modulo<L, F> {
    type Aligned = Self;
}

impl<L: M, F: Count, Dst: M> AlignSlice<Dst> for Resize<L, F> {
    type Aligned = Self;
}

impl<L: M, F: Count, const KIND: PaddingKind, Dst: M> AlignSlice<Dst> for Padding<L, F, KIND> {
    type Aligned = Self;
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
    pub const CONFIG: SwitchConfig = Self::derive();

    pub const fn config() -> SwitchConfig {
        Self::CONFIG
    }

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

    const fn inter_plan() -> InterPlan {
        let (Some((in_t, _)), Some((out_t, _))) = (
            SrcElem::MAP.try_split_tail(Packet::SIZE),
            DstElem::MAP.try_split_tail(Packet::SIZE),
        ) else {
            return InterPlan::NONE;
        };
        let (in_s, out_s) = (SrcSlice::MAP, DstSlice::MAP);
        if in_s.size() != out_s.size() || in_t.size() != out_t.size() {
            return InterPlan::NONE;
        }
        if Route::matches_outer(in_s, out_s, in_s, in_t) && in_t.eq(out_t) {
            return InterPlan::NONE;
        }
        if in_t.eq(out_t) && Route::transpose(in_s, out_s, in_t).is_some() {
            return InterPlan::NONE;
        }
        if Route::inter_transpose(in_s, in_t, out_s, out_t).is_some() {
            return InterPlan::NONE;
        }
        match Route::permuted_inter(in_s, in_t, out_s, out_t) {
            Some(plan) => plan,
            None => InterPlan::NONE,
        }
    }

    const fn broadcast_plan() -> BroadcastPlan {
        let (Some((in_t, _)), Some((out_t, _))) = (
            SrcElem::MAP.try_split_tail(Packet::SIZE),
            DstElem::MAP.try_split_tail(Packet::SIZE),
        ) else {
            return BroadcastPlan::NONE;
        };
        let (in_s, out_s) = (SrcSlice::MAP, DstSlice::MAP);
        if in_s.size() != out_s.size() || out_t.size() <= in_t.size() {
            return BroadcastPlan::NONE;
        }
        if !out_t.size().is_multiple_of(in_t.size()) {
            return BroadcastPlan::NONE;
        }
        let ratio = out_t.size() / in_t.size();
        if !ratio.is_power_of_two() || !in_s.size().is_multiple_of(ratio) {
            return BroadcastPlan::NONE;
        }
        if Route::broadcast1(in_s, in_t, out_s, out_t, ratio).is_some()
            || Route::transposed_bcast1(in_s, in_t, out_s, out_t, ratio).is_some()
            || Route::broadcast01(in_s, in_t, out_s, out_t, ratio).is_some()
        {
            return BroadcastPlan::NONE;
        }
        match Route::permuted_bcast1(in_s, in_t, out_s, out_t, ratio) {
            Some(plan) => plan,
            None => BroadcastPlan::NONE,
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
        if Self::matches_outer(in_slice, out_slice, in_slice, elem) {
            return SwitchConfig::Forwarding;
        }
        if let Some(cfg) = Self::transpose(in_slice, out_slice, elem) {
            return cfg;
        }
        Self::custom_broadcast(in_slice, elem, out_slice, elem)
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

    const fn permuted_inter(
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

    const fn permuted_bcast1(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
        slice1: usize,
    ) -> Option<BroadcastPlan> {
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
                        return Some(BroadcastPlan {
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

    const fn broadcast1(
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
}

/// Compile-time switch specification reflected on [`Describe`] for `Switch`-routed operations.
pub trait SwitchOf<Args> {
    fn switch_spec() -> SwitchSpec;
}

impl<U: UnitTag, Dst, A> Describe<A> for Transfer<Dst, Switch<U>>
where
    Self: SwitchOf<A>,
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: MethodSpec::Switch {
                tu: U::UNIT,
                switch: Self::switch_spec(),
            },
        }
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    DstC: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    DstE: ConstMapping,
    U: TensorUnit,
> SwitchOf<&DmTensor<D, X, SrcC, SrcS, SrcE>>
    for Transfer<DmTensor<D, X, DstC, DstS, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        route::<SrcS, SrcE, DstS, DstE, Symbol<Packet<D>>>().into()
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    DstC: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    Outer: ConstMapping,
    Inner: ConstMapping,
    U: TensorUnit,
> SwitchOf<(&DmTensor<D, X, SrcC, SrcS, SrcE>, usize)>
    for Transfer<DmTensor<D, X, DstC, DstS, Pair<Outer, Inner>>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        switch_config::<
            SrcS,
            m![{ Outer }, { Inner } / ({ Symbol<Packet<D>> })],
            DstS,
            m![{ Outer }, { Inner } / ({ Symbol<Packet<D>> })],
        >()
        .into()
    }
}

impl<
    SrcD: MaterializableScalar,
    DstD: MaterializableScalar,
    X: M,
    SrcC: M,
    DstC: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    DstE: ConstMapping,
    U: TensorUnit,
> SwitchOf<&DmTensor<SrcD, X, SrcC, SrcS, SrcE>>
    for Transfer<VrfTensor<DstD, X, DstC, DstS, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        route::<SrcS, SrcE, DstS, DstE, Symbol<Packet<DstD>>>().into()
    }
}

impl<
    SrcC,
    D: MaterializableScalar,
    X: M,
    InC: M,
    DstC: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    DstE: ConstMapping,
    F: ScaleFormat,
    U: TensorUnit,
> SwitchOf<&Scaled<SrcC, DmTensor<D, X, InC, SrcS, SrcE>, F>>
    for Transfer<VrfTensor<D, X, DstC, DstS, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        route::<SrcS, SrcE, DstS, DstE, Symbol<Packet<D>>>().into()
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    DstC: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping,
    DstE: ConstMapping,
    U: TensorUnit,
> SwitchOf<&DmTensor<D, X, SrcC, SrcS, SrcE>>
    for Transfer<TrfTensor<D, X, DstC, DstS, L, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        if let Some((_, cfg)) = trf_wide_packet::<D, SrcS, SrcE, DstS, L, DstE>() {
            cfg.into()
        } else {
            switch_config::<
                SrcS,
                m![{ SrcE } / ({ Symbol<Packet<D>> })],
                DstS,
                m![{ L }, { DstE } / ({ Symbol<Packet<D>> })],
            >()
            .into()
        }
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    DstC: M,
    SrcS: ConstMapping,
    LotAxis: ConstMapping,
    ChunkElem: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping,
    DstE: ConstMapping,
    U: TensorUnit,
> SwitchOf<(&DmTensor<D, X, SrcC, SrcS, Pair<LotAxis, ChunkElem>>, usize)>
    for Transfer<TrfTensor<D, X, DstC, DstS, L, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        if let Some((_, cfg)) = trf_wide_packet::<D, SrcS, ChunkElem, DstS, L, DstE>() {
            cfg.into()
        } else {
            switch_config::<
                SrcS,
                m![{ ChunkElem } / ({ Symbol<Packet<D>> })],
                DstS,
                m![{ L }, { DstE } / ({ Symbol<Packet<D>> })],
            >()
            .into()
        }
    }
}

impl<'a, SrcC, SrcS, DstC, DstS, F: ScaleFormat, U: TensorUnit> SwitchOf<&'a Scaled<SrcC, SrcS, F>>
    for Transfer<Scaled<DstC, DstS, F>, Switch<U>>
where
    Transfer<DstC, Switch<U>>: SwitchOf<&'a SrcC>,
{
    fn switch_spec() -> SwitchSpec {
        <Transfer<DstC, Switch<U>> as SwitchOf<&'a SrcC>>::switch_spec()
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Main>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE,
                "Switch Dm -> Dm cluster count must match"
            );
        }
        // SAFETY: equivalent physical cluster count; preserves per-cluster data ownership.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, SrcSlice, SrcElem>()
        };
        switch_dm(&mut device.main, view)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE,
                "Switch Dm -> Dm cluster count must match"
            );
        }
        // SAFETY: equivalent physical cluster count; preserves per-cluster data ownership.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, SrcSlice, SrcElem>()
        };
        switch_dm(&mut device.sub, view)
    }
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, Outer, Inner>
    Module<(&'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, usize)>
    for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Switch<Main>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Outer: ConstMapping + 'static,
    Inner: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, usize),
    ) -> Self::Output {
        switch_chunk(&mut device.main, src, index)
    }
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, Outer, Inner>
    Module<(&'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, usize)>
    for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Switch<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Outer: ConstMapping + 'static,
    Inner: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, usize),
    ) -> Self::Output {
        switch_chunk(&mut device.sub, src, index)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, Lane, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar + 'static,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        switch_trf(&mut device.sub, input.view())
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, Lane, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>, Switch<Main>>
where
    D: MaterializableScalar + 'static,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        switch_trf(&mut device.main, input.view())
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, LotAxis, ChunkElem, DstSlice, Lane, DstElem>
    Module<(
        &DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<LotAxis, ChunkElem>>,
        usize,
    )> for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar + 'static,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    LotAxis: ConstMapping + 'static,
    ChunkElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (input, index): (
            &DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<LotAxis, ChunkElem>>,
            usize,
        ),
    ) -> Self::Output {
        let tile = input
            .view()
            .tile::<LotAxis, 1, m![{ LotAxis } = 1 # ({ Symbol<SizeOf<LotAxis>> }), { ChunkElem }]>(
                index % LotAxis::SIZE,
            );
        // SAFETY: outermost size-1 tiled axis drops cleanly without changing `ChunkElem` layout.
        let view = unsafe { tile.reshape::<Chips, SrcCluster, SrcSlice, ChunkElem>() };
        switch_trf(&mut device.sub, view)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, LotAxis, ChunkElem, DstSlice, Lane, DstElem>
    Module<(
        &DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<LotAxis, ChunkElem>>,
        usize,
    )> for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>, Switch<Main>>
where
    D: MaterializableScalar + 'static,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    LotAxis: ConstMapping + 'static,
    ChunkElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (input, index): (
            &DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<LotAxis, ChunkElem>>,
            usize,
        ),
    ) -> Self::Output {
        let tile = input
            .view()
            .tile::<LotAxis, 1, m![{ LotAxis } = 1 # ({ Symbol<SizeOf<LotAxis>> }), { ChunkElem }]>(
                index % LotAxis::SIZE,
            );
        // SAFETY: outermost size-1 tiled axis drops cleanly without changing `ChunkElem` layout.
        let view = unsafe { tile.reshape::<Chips, SrcCluster, SrcSlice, ChunkElem>() };
        switch_trf(&mut device.main, view)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<DstSlice>>::Aligned::SIZE,
                "Switch Dm -> Vrf cluster and aligned slice counts must match"
            );
        }
        check_vrf::<D, DstElem>();
        type SrcTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
        type SrcPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        type DstTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
        type DstPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::config();
        if const {
            matches!(
                Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG,
                SwitchConfig::Transpose { .. }
            )
        } {
            type Ring<SS, SE, DS, DE, D> = Symbol<TransposeRing<SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type S1<SS, SE, DS, DE, D> = Symbol<TransposeSlice1<SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type PreTrans<SS, SE, DS, DE, D> = m![
                { DS } / ({ Ring<SS, SE, DS, DE, D> }),
                { DS } % ({ S1<SS, SE, DS, DE, D> }),
                { DS } % ({ Ring<SS, SE, DS, DE, D> }) / ({ S1<SS, SE, DS, DE, D> })
            ];
            // SAFETY: Transpose swaps slice1/slice0 within ring; PreTrans matches physical layout.
            let view = unsafe {
                input.view().reshape::<
                    Chips,
                    DstCluster,
                    PreTrans<SrcSlice, SrcElem, DstSlice, DstElem, D>,
                    SrcElem,
                >()
            };
            return device
                .sub
                .begin(view)
                .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
                .switch::<DstSlice, DstTime<D, DstElem>>(config)
                .collect::<DstTime<D, DstElem>, DstPkt<D, DstElem>>()
                .to_vrf();
        }
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>(
                )
        };
        device
            .sub
            .begin(view)
            .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
            .switch::<DstSlice, DstTime<D, DstElem>>(config)
            .collect::<DstTime<D, DstElem>, DstPkt<D, DstElem>>()
            .to_vrf()
    }
}

impl<C, D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem, F>
    Module<&Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, F>>
    for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
    F: ScaleFormat,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, F>,
    ) -> Self::Output {
        self.forward(device, &input.scales)
    }
}

impl<SrcD, DstD, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<SrcD, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<VrfTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Switch<Main>>
where
    SrcD: MaterializableScalar + FetchCast<DstD>,
    DstD: VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = VrfTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<SrcD, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<DstSlice>>::Aligned::SIZE,
                "Switch Dm -> Vrf cluster and aligned slice counts must match"
            );
        }
        check_vrf::<DstD, DstElem>();
        type SrcTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
        type SrcPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        type DstTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
        type DstPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<DstD>>>::config();
        if const {
            matches!(
                Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<DstD>>>::CONFIG,
                SwitchConfig::Transpose { .. }
            )
        } {
            type Ring<SS, SE, DS, DE, D> = Symbol<TransposeRing<SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type S1<SS, SE, DS, DE, D> = Symbol<TransposeSlice1<SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type PreTrans<SS, SE, DS, DE, D> = m![
                { DS } / ({ Ring<SS, SE, DS, DE, D> }),
                { DS } % ({ S1<SS, SE, DS, DE, D> }),
                { DS } % ({ Ring<SS, SE, DS, DE, D> }) / ({ S1<SS, SE, DS, DE, D> })
            ];
            // SAFETY: Transpose swaps slice1/slice0 within ring; PreTrans matches physical layout.
            let view = unsafe {
                input.view().reshape::<
                    Chips,
                    DstCluster,
                    PreTrans<SrcSlice, SrcElem, DstSlice, DstElem, DstD>,
                    SrcElem,
                >()
            };
            return device
                .main
                .begin(view)
                .fetch::<SrcTime<DstD, SrcElem>, SrcPkt<DstD, SrcElem>>()
                .fetch_cast::<DstD>()
                .switch::<DstSlice, DstTime<DstD, DstElem>>(config)
                .collect::<DstTime<DstD, DstElem>, DstPkt<DstD, DstElem>>()
                .to_vrf(&mut device.sub);
        }
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>(
                )
        };
        device
            .main
            .begin(view)
            .fetch::<SrcTime<DstD, SrcElem>, SrcPkt<DstD, SrcElem>>()
            .fetch_cast::<DstD>()
            .switch::<DstSlice, DstTime<DstD, DstElem>>(config)
            .collect::<DstTime<DstD, DstElem>, DstPkt<DstD, DstElem>>()
            .to_vrf(&mut device.sub)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BroadcastPlan {
    config: SwitchConfig,
    slice1: usize,
    dst_post: usize,
    permute: bool,
}

impl BroadcastPlan {
    const NONE: Self = Self {
        config: SwitchConfig::Forwarding,
        slice1: 1,
        dst_post: 1,
        permute: false,
    };
}

#[derive(Clone, Debug)]
struct BcastSlice1<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for BcastSlice1<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("BcastSlice1");
    const SIZE: usize = Route::<SS, SE, DS, DE, P>::broadcast_plan().slice1;
}

#[derive(Clone, Debug)]
struct BcastDstPost<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for BcastDstPost<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("BcastDstPost");
    const SIZE: usize = Route::<SS, SE, DS, DE, P>::broadcast_plan().dst_post;
}

#[derive(Clone, Debug)]
struct TransposeRing<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for TransposeRing<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("TransposeRing");
    const SIZE: usize = Route::<SS, SE, DS, DE, P>::transpose_dims().0;
}

#[derive(Clone, Debug)]
struct TransposeSlice1<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for TransposeSlice1<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("TransposeSlice1");
    const SIZE: usize = Route::<SS, SE, DS, DE, P>::transpose_dims().1;
}

#[derive(Clone, Debug)]
struct WidePkt<D, SS, SE, DS, L, DE>(PhantomData<(D, SS, SE, DS, L, DE)>);

impl<
    D: MaterializableScalar + 'static,
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    L: ConstMapping + 'static,
    DE: ConstMapping + 'static,
> AxisName for WidePkt<D, SS, SE, DS, L, DE>
{
    const NAME: Ident = Ident::new("WidePkt");
    const SIZE: usize = match trf_wide_packet::<D, SS, SE, DS, L, DE>() {
        Some((wide, _)) => wide,
        None => Packet::<D>::SIZE,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InterPlan {
    config: SwitchConfig,
    slice1: usize,
    src_post: usize,
    dst_post: usize,
    permute: bool,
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

#[derive(Clone, Debug)]
struct InterSlice1<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for InterSlice1<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("InterSlice1");
    const SIZE: usize = Route::<SS, SE, DS, DE, P>::inter_plan().slice1;
}

#[derive(Clone, Debug)]
struct InterSrcPost<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for InterSrcPost<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("InterSrcPost");
    const SIZE: usize = Route::<SS, SE, DS, DE, P>::inter_plan().src_post;
}

#[derive(Clone, Debug)]
struct InterSrcPreDiv<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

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
        let p = Route::<SS, SE, DS, DE, P>::inter_plan();
        p.slice1 * p.src_post
    };
}

#[derive(Clone, Debug)]
struct InterDstPost<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

impl<
    SS: ConstMapping + 'static,
    SE: ConstMapping + 'static,
    DS: ConstMapping + 'static,
    DE: ConstMapping + 'static,
    P: Count + 'static,
> AxisName for InterDstPost<SS, SE, DS, DE, P>
{
    const NAME: Ident = Ident::new("InterDstPost");
    const SIZE: usize = Route::<SS, SE, DS, DE, P>::inter_plan().dst_post;
}

#[derive(Clone, Debug)]
struct InterDstPreDiv<SS, SE, DS, DE, P>(PhantomData<(SS, SE, DS, DE, P)>);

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
        let p = Route::<SS, SE, DS, DE, P>::inter_plan();
        p.slice1 * p.dst_post
    };
}

/// Resolves `SwitchConfig` from `(SrcSlice, SrcTime) -> (DstSlice, DstTime)` at compile time.
pub const fn switch_config<SrcSlice, SrcTime, DstSlice, DstTime>() -> SwitchConfig
where
    SrcSlice: ConstMapping,
    SrcTime: ConstMapping,
    DstSlice: ConstMapping,
    DstTime: ConstMapping,
{
    Route::resolve(SrcSlice::MAP, SrcTime::MAP, DstSlice::MAP, DstTime::MAP)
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
    Route::<SrcSlice, SrcElem, DstSlice, DstElem, Packet>::CONFIG
}

const fn trf_wide_packet<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>()
-> Option<(usize, SwitchConfig)>
where
    D: MaterializableScalar,
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
{
    let pkt = Packet::<D>::SIZE;
    let max_pkt = 128 / (D::BITS / 8);
    if SrcSlice::SIZE != DstSlice::SIZE {
        return None;
    }
    let mut wide = pkt * 2;
    while wide <= max_pkt {
        if SrcElem::SIZE.is_multiple_of(wide)
            && DstElem::SIZE.is_multiple_of(wide)
            && let Some((src_time, src_pkt)) = SrcElem::MAP.try_split_tail(wide)
            && let Some((dst_elem_time, dst_pkt)) = DstElem::MAP.try_split_tail(wide)
            && src_pkt.eq(dst_pkt)
        {
            let out_time = Lane::MAP.concat(dst_elem_time);
            let in_t = src_time.size();
            let out_t = out_time.size();
            if out_t > in_t && out_t.is_multiple_of(in_t) {
                let ratio = out_t / in_t;
                if SrcSlice::SIZE.is_multiple_of(ratio)
                    && let Some(cfg) =
                        Route::broadcast1(SrcSlice::MAP, src_time, DstSlice::MAP, out_time, ratio)
                {
                    return Some((wide, cfg));
                }
            }
        }
        wide *= 2;
    }
    None
}

fn switch_dm<const T: Tu, D, Chips, Cluster, SrcSlice, SrcElem, DstSlice, DstElem>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, D, Chips, Cluster, SrcSlice, SrcElem>,
) -> DmTensor<D, Chips, Cluster, DstSlice, DstElem>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    const {
        assert!(
            SrcSlice::SIZE == <SrcSlice as AlignSlice<DstSlice>>::Aligned::SIZE,
            "Switch Dm -> Dm aligned slice count must match"
        );
    }
    type SrcTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
    type SrcPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
    type DstTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
    type DstPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
    if const {
        Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::broadcast_plan().permute
    } {
        let bcast = const {
            Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::broadcast_plan()
        };
        type Pkt<D> = Symbol<Packet<D>>;
        type BcastTime<SS, SE, DS, DE, D> = Pair<
            SrcTime<D, SE>,
            Modulo<
                Stride<DstTime<D, DE>, Symbol<BcastDstPost<SS, SE, DS, DE, Pkt<D>>>>,
                Symbol<BcastSlice1<SS, SE, DS, DE, Pkt<D>>>,
            >,
        >;
        // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
        let view = unsafe {
            input.reshape::<Chips, Cluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>()
        };
        return tu
            .begin(view)
            .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
            .switch::<DstSlice, BcastTime<SrcSlice, SrcElem, DstSlice, DstElem, D>>(bcast.config)
            .collect::<BcastTime<SrcSlice, SrcElem, DstSlice, DstElem, D>, DstPkt<D, DstElem>>()
            .commit_trim::<DstPkt<D, DstElem>>()
            .commit();
    }
    let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::config();
    let plan =
        const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::inter_plan() };
    let is_transpose = const {
        matches!(
            Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG,
            SwitchConfig::Transpose { .. }
        )
    };
    if const {
        SrcElem::MAP.try_split_tail(Packet::<D>::SIZE).is_none()
            || (SrcElem::SIZE == DstElem::SIZE
                && (SrcElem::SIZE == Packet::<D>::SIZE
                    || matches!(
                        Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG,
                        SwitchConfig::Transpose { .. }
                    )))
    } {
        type FlatElem<E> = Symbol<SizeOf<E>>;
        type FlatTime<D, E> = m![{ FlatElem<E> } / ({ Symbol<Packet<D>> })];
        type FlatPkt<D, E> = m![{ FlatElem<E> } % ({ Symbol<Packet<D>> })];
        let out = if is_transpose {
            type Ring<SS, SE, DS, DE, D> = Symbol<TransposeRing<SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type S1<SS, SE, DS, DE, D> = Symbol<TransposeSlice1<SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type PreTrans<SS, SE, DS, DE, D> = m![
                { DS } / ({ Ring<SS, SE, DS, DE, D> }),
                { DS } % ({ S1<SS, SE, DS, DE, D> }),
                { DS } % ({ Ring<SS, SE, DS, DE, D> }) / ({ S1<SS, SE, DS, DE, D> })
            ];
            // SAFETY: identical slice/element counts; PreTrans aligns Broadcast slots for Transpose.
            let flat = unsafe {
                input.reshape::<
                    Chips,
                    Cluster,
                    PreTrans<SrcSlice, SrcElem, DstSlice, DstElem, D>,
                    FlatElem<SrcElem>,
                >()
            };
            tu.begin(flat)
                .fetch::<FlatTime<D, SrcElem>, FlatPkt<D, SrcElem>>()
                .switch::<DstSlice, FlatTime<D, DstElem>>(config)
                .collect::<FlatTime<D, DstElem>, FlatPkt<D, DstElem>>()
                .commit_trim::<FlatPkt<D, DstElem>>()
                .commit::<FlatElem<DstElem>>()
        } else {
            // SAFETY: identical slice count and flat element count; pure slice routing preserves Elem.
            let flat = unsafe {
                input.reshape::<Chips, Cluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, FlatElem<SrcElem>>()
            };
            tu.begin(flat)
                .fetch::<FlatTime<D, SrcElem>, FlatPkt<D, SrcElem>>()
                .switch::<DstSlice, FlatTime<D, DstElem>>(config)
                .collect::<FlatTime<D, DstElem>, FlatPkt<D, DstElem>>()
                .commit_trim::<FlatPkt<D, DstElem>>()
                .commit::<FlatElem<DstElem>>()
        };
        // SAFETY: SrcElem == DstElem and FlatElem<DstElem>::SIZE == DstElem::SIZE.
        return unsafe { out.reshape::<Chips, Cluster, DstSlice, DstElem>() };
    }
    if const {
        matches!(
            Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG,
            SwitchConfig::InterTranspose { .. }
        )
    } {
        if plan.permute {
            type Pkt<D> = Symbol<Packet<D>>;
            type FetchTime<SS, SE, DS, DE, D> = Pair<
                Pair<
                    Stride<SrcTime<D, SE>, Symbol<InterSrcPreDiv<SS, SE, DS, DE, Pkt<D>>>>,
                    Modulo<SrcTime<D, SE>, Symbol<InterSrcPost<SS, SE, DS, DE, Pkt<D>>>>,
                >,
                Modulo<
                    Stride<SrcTime<D, SE>, Symbol<InterSrcPost<SS, SE, DS, DE, Pkt<D>>>>,
                    Symbol<InterSlice1<SS, SE, DS, DE, Pkt<D>>>,
                >,
            >;
            type OutTime<SS, SE, DS, DE, D> = Pair<
                Pair<
                    Stride<DstTime<D, DE>, Symbol<InterDstPreDiv<SS, SE, DS, DE, Pkt<D>>>>,
                    Modulo<DstTime<D, DE>, Symbol<InterDstPost<SS, SE, DS, DE, Pkt<D>>>>,
                >,
                Modulo<
                    Stride<DstTime<D, DE>, Symbol<InterDstPost<SS, SE, DS, DE, Pkt<D>>>>,
                    Symbol<InterSlice1<SS, SE, DS, DE, Pkt<D>>>,
                >,
            >;
            return tu
                .begin(input)
                .fetch::<FetchTime<SrcSlice, SrcElem, DstSlice, DstElem, D>, SrcPkt<D, SrcElem>>()
                .switch::<DstSlice, OutTime<SrcSlice, SrcElem, DstSlice, DstElem, D>>(plan.config)
                .collect::<OutTime<SrcSlice, SrcElem, DstSlice, DstElem, D>, DstPkt<D, DstElem>>()
                .commit_trim::<DstPkt<D, DstElem>>()
                .commit();
        }
        return tu
            .begin(input)
            .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
            .switch::<DstSlice, DstTime<D, DstElem>>(config)
            .collect::<DstTime<D, DstElem>, DstPkt<D, DstElem>>()
            .commit_trim::<DstPkt<D, DstElem>>()
            .commit();
    }
    // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
    let view = unsafe {
        input.reshape::<Chips, Cluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>()
    };
    tu.begin(view)
        .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
        .switch::<DstSlice, DstTime<D, DstElem>>(config)
        .collect::<DstTime<D, DstElem>, DstPkt<D, DstElem>>()
        .commit_trim::<DstPkt<D, DstElem>>()
        .commit()
}

fn switch_trf<
    const T: Tu,
    D,
    Chips,
    SrcCluster,
    DstCluster,
    SrcSlice,
    SrcElem,
    DstSlice,
    Lane,
    DstElem,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, D, Chips, SrcCluster, SrcSlice, SrcElem>,
) -> TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>
where
    D: MaterializableScalar + 'static,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    const {
        assert!(
            SrcCluster::SIZE == DstCluster::SIZE
                && SrcSlice::SIZE == <SrcSlice as AlignSlice<DstSlice>>::Aligned::SIZE,
            "Switch Dm -> Trf cluster and aligned slice counts must match"
        );
        let bytes = Lane::SIZE * DstElem::SIZE * D::BITS / 8;
        assert!(bytes <= TRF, "Switch TRF transfer exceeds 64 KiB per slice");
        assert!(
            SrcElem::SIZE.is_multiple_of(Packet::<D>::SIZE)
                && DstElem::SIZE.is_multiple_of(Packet::<D>::SIZE),
            "Switch TRF transfer must be flit-aligned"
        );
    }
    type SrcTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
    type SrcPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
    type DstTime<D, L, E> = m![{ L }, { E } / ({ Symbol<Packet<D>> })];
    type DstPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
    let config = const {
        if let Some((_, cfg)) = trf_wide_packet::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>() {
            cfg
        } else {
            switch_config::<SrcSlice, SrcTime<D, SrcElem>, DstSlice, DstTime<D, Lane, DstElem>>()
        }
    };
    if const { trf_wide_packet::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>().is_some() } {
        type Wp<D, SS, SE, DS, L, DE> = Symbol<WidePkt<D, SS, SE, DS, L, DE>>;
        type SrcTimeW<D, SS, SE, DS, L, DE> = m![{ SE } / ({ Wp<D, SS, SE, DS, L, DE> })];
        type SrcPktW<D, SS, SE, DS, L, DE> = m![{ SE } % ({ Wp<D, SS, SE, DS, L, DE> })];
        type DstTimeW<D, SS, SE, DS, L, DE> = m![{ L }, { DE } / ({ Wp<D, SS, SE, DS, L, DE> })];
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let view = unsafe {
            input
                .reshape::<Chips, DstCluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>(
                )
        };
        return tu
            .begin(view)
            .fetch::<
                SrcTimeW<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>,
                SrcPktW<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>,
            >()
            .switch::<DstSlice, DstTimeW<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>>(config)
            .collect::<DstTime<D, Lane, DstElem>, DstPkt<D, DstElem>>()
            .to_trf();
    }
    if const {
        trf_wide_packet::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>().is_none()
            && matches!(
                switch_config::<SrcSlice, SrcTime<D, SrcElem>, DstSlice, DstTime<D, Lane, DstElem>>(
                ),
                SwitchConfig::Transpose { .. }
            )
    } {
        // SAFETY: equivalent physical cluster count; preserve SrcSlice for Transpose.
        let view = unsafe { input.reshape::<Chips, DstCluster, SrcSlice, SrcElem>() };
        return tu
            .begin(view)
            .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
            .switch::<DstSlice, DstTime<D, Lane, DstElem>>(config)
            .collect::<DstTime<D, Lane, DstElem>, DstPkt<D, DstElem>>()
            .to_trf();
    }
    // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
    let view = unsafe {
        input.reshape::<Chips, DstCluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>()
    };
    tu.begin(view)
        .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
        .switch::<DstSlice, DstTime<D, Lane, DstElem>>(config)
        .collect::<DstTime<D, Lane, DstElem>, DstPkt<D, DstElem>>()
        .to_trf()
}

fn switch_chunk<
    const T: Tu,
    D,
    Chips,
    SrcCluster,
    SrcSlice,
    SrcElem,
    DstCluster,
    DstSlice,
    Outer,
    Inner,
>(
    tu: &mut TuContext<T>,
    src: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    index: usize,
) -> DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Outer: ConstMapping + 'static,
    Inner: ConstMapping + 'static,
{
    const {
        assert!(
            SrcSlice::SIZE == <SrcSlice as AlignSlice<DstSlice>>::Aligned::SIZE,
            "Switch chunk aligned slice count must match"
        );
        assert!(
            Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
            "Switch chunk inner extent must be flit-aligned"
        );
    }
    type Time<D, O, I> = m![{ O }, { I } / ({ Symbol<Packet<D>> })];
    type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
    let config = const {
        switch_config::<SrcSlice, Time<D, Outer, Inner>, DstSlice, Time<D, Outer, Inner>>()
    };
    let view = dm_chunk::<
        D,
        Chips,
        SrcCluster,
        SrcSlice,
        SrcElem,
        DstCluster,
        <SrcSlice as AlignSlice<DstSlice>>::Aligned,
        Outer,
        Inner,
    >(src, index);
    tu.begin(view)
        .fetch::<Time<D, Outer, Inner>, Pkt<D, Inner>>()
        .switch::<DstSlice, Time<D, Outer, Inner>>(config)
        .collect::<Time<D, Outer, Inner>, Pkt<D, Inner>>()
        .commit_trim::<Pkt<D, Inner>>()
        .commit()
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

    /// Pure slice swaps resolve to `Transpose`.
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
    fn separates_padded_broadcast() {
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
    fn resolves_permuted_inter() {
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
        let plan = const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::inter_plan() };
        assert!(plan.permute);
        assert_eq!(plan.slice1, 8);
        assert_eq!(plan.src_post, 32);
        assert_eq!(plan.dst_post, 8);
    }

    /// Permuted slice-to-time broadcast resolves to `Broadcast1` with `broadcast_plan.permute`.
    #[test]
    fn resolves_permuted_broadcast() {
        axes![M = 32, K = 64, N = 16];
        type SrcSlice = m![16, M / 8, N / 4];
        type SrcElem = m![K / 16, K % 16];
        type DstSlice = m![16, N % 4, N / 4];
        type DstElem = m![M / 8, K / 16, K % 16];
        let plan =
            const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::broadcast_plan() };
        assert!(plan.permute);
        assert_eq!(
            plan.config,
            SwitchConfig::Broadcast1 {
                slice1: 4,
                slice0: 4,
            }
        );
        assert_eq!(plan.slice1, 4);
        assert_eq!(plan.dst_post, 4);
        assert_eq!(
            Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::config(),
            plan.config
        );
    }

    /// Indexed DM and TRF switch transfers reflect their `SwitchSpec` through `SwitchOf`.
    #[test]
    fn reflects_indexed_switch() {
        axes![Lots = 4, Rows = 8, Cols = 32, ClA = 2, ClB = 2];
        type DmSrc = DmTensor<bf16, m![1], m![ClA], m![C], m![Lots, Rows, Cols]>;
        type DmDst = DmTensor<bf16, m![1], m![ClB], m![C / 64, C % 2, C / 2 % 32], m![Rows, Cols]>;
        let dm_spec = <Transfer<DmDst, Switch<Main>> as SwitchOf<(&DmSrc, usize)>>::switch_spec();
        assert_eq!(
            dm_spec,
            SwitchSpec::Transpose {
                slice1: 32,
                slice0: 2,
            }
        );

        type TrfDst = TrfTensor<bf16, m![1], m![ClB], m![C], m![Rows], m![Cols]>;
        let trf_spec = <Transfer<TrfDst, Switch<Sub>> as SwitchOf<(&DmSrc, usize)>>::switch_spec();
        assert_eq!(trf_spec, SwitchSpec::Forwarding);
    }
}
