//! The route of a switch pass between two mappings, and the order its packets take where that is not
//! the order of the elements.

use core::marker::{ConstParamTy, PhantomData};

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::layout::{ConstMap, ConstMapping};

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
    pub(super) const fn permuted_inter(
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
}

#[cfg(test)]
mod tests {
    use super::Route;
    use furiosa_opt_std::prelude::*;

    axes![Hidden = 4096];

    /// Contiguous-payload `InterTranspose` keeps `Hidden % 1024` contiguous in destination `Elem`.
    #[test]
    fn resolves_permuted_inter() {
        axes![Grp = 16, Blk = 32];
        type SrcSlice = m![Grp, Hidden % 1024 / 128, 1 # 2];
        type SrcElem = m![Blk / 4, Blk % 4, Hidden % 128];
        type DstSlice = m![Grp, Blk / 4, 1 # 2];
        type DstElem = m![Blk % 4, Hidden % 1024];
        let cfg = Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::CONFIG;
        assert_eq!(
            cfg,
            SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 2,
                time0: 1,
            }
        );
        let layout =
            const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::inter_layout() };
        assert!(layout.permute);
        assert_eq!(layout.slice1, 8);
        assert_eq!(layout.src_post, 32);
        assert_eq!(layout.dst_post, 8);
    }

    /// Permuted slice-to-time broadcast resolves to `Broadcast1` with `broadcast_layout.permute`.
    #[test]
    fn resolves_permuted_broadcast() {
        axes![M = 32, K = 64, N = 16];
        type SrcSlice = m![16, M / 8, N / 4];
        type SrcElem = m![K / 16, K % 16];
        type DstSlice = m![16, N % 4, N / 4];
        type DstElem = m![M / 8, K / 16, K % 16];
        let layout =
            const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::broadcast_layout() };
        assert!(layout.permute);
        assert_eq!(
            layout.config,
            SwitchConfig::Broadcast1 {
                slice1: 4,
                slice0: 4,
            }
        );
        assert_eq!(layout.slice1, 4);
        assert_eq!(layout.dst_post, 4);
        assert_eq!(
            Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::CONFIG,
            layout.config
        );
    }
}
