//! Routes that also permute the slices or the time of a switch: found as a plan, whose extents name
//! the axes a transfer splits its operands into.

use core::marker::{ConstParamTy, PhantomData};

use furiosa_opt_std::prelude::*;

use super::config::Route;
use crate::tensor::map::{ConstMap, ConstMapping};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BroadcastPlan {
    pub(super) config: SwitchConfig,
    pub(super) slice1: usize,
    pub(super) dst_post: usize,
    pub(super) permute: bool,
}

impl BroadcastPlan {
    pub(super) const NONE: Self = Self {
        config: SwitchConfig::Forwarding,
        slice1: 1,
        dst_post: 1,
        permute: false,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InterPlan {
    pub(super) config: SwitchConfig,
    pub(super) slice1: usize,
    pub(super) src_post: usize,
    pub(super) dst_post: usize,
    pub(super) permute: bool,
}

impl InterPlan {
    pub(super) const NONE: Self = Self {
        config: SwitchConfig::Forwarding,
        slice1: 1,
        src_post: 1,
        dst_post: 1,
        permute: false,
    };
}

/// An extent of the plan a route takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub(super) enum Part {
    /// The slices one transpose spans, and its outer count.
    Ring,
    RingOuter,
    /// A permuted broadcast's outer slices, and the time behind them.
    BroadcastSlice,
    BroadcastPost,
    /// A permuted exchange's outer slices, and the source's and destination's time behind them.
    InterSlice,
    InterSource,
    InterTarget,
}

/// Extent `PART` of a route's plan; `PRE` counts the outer slices with it.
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
        Part::Ring => "Ring",
        Part::RingOuter => "RingOuter",
        Part::BroadcastSlice => "BroadcastSlice",
        Part::BroadcastPost => "BroadcastPost",
        Part::InterSlice => "InterSlice",
        Part::InterSource => "InterSource",
        Part::InterTarget => "InterTarget",
    });
    const SIZE: usize = {
        let (extent, slices) = match PART {
            Part::Ring => (Route::<SS, SE, DS, DE, P>::transpose_dims().0, 1),
            Part::RingOuter => (Route::<SS, SE, DS, DE, P>::transpose_dims().1, 1),
            Part::BroadcastSlice => (Route::<SS, SE, DS, DE, P>::broadcast_plan().slice1, 1),
            Part::BroadcastPost => (Route::<SS, SE, DS, DE, P>::broadcast_plan().dst_post, 1),
            Part::InterSlice => (Route::<SS, SE, DS, DE, P>::inter_plan().slice1, 1),
            Part::InterSource => {
                let plan = Route::<SS, SE, DS, DE, P>::inter_plan();
                (plan.src_post, plan.slice1)
            }
            Part::InterTarget => {
                let plan = Route::<SS, SE, DS, DE, P>::inter_plan();
                (plan.dst_post, plan.slice1)
            }
        };
        if PRE { extent * slices } else { extent }
    };
}

impl<SrcSlice, SrcElem, DstSlice, DstElem, Packet>
    Route<SrcSlice, SrcElem, DstSlice, DstElem, Packet>
where
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    DstElem: ConstMapping,
    Packet: Count,
{
    pub(super) const fn inter_plan() -> InterPlan {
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

    pub(super) const fn broadcast_plan() -> BroadcastPlan {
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

    pub(super) const fn transpose_dims() -> (usize, usize) {
        match Self::CONFIG {
            SwitchConfig::Transpose { slice1, slice0 } => (slice1 * slice0, slice1),
            _ => (1, 1),
        }
    }
}

impl Route<(), (), (), (), ()> {
    pub(super) const fn permuted_inter(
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

    pub(super) const fn permuted_bcast1(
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
}
