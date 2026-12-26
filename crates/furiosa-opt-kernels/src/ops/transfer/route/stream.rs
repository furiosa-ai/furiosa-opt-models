//! The stream that carries rows through the switch.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    AlignSlice,
    config::Route,
    permuted::{Extent, Part},
    switch_config,
};
use crate::specialize::TRF;
use crate::tensor::map::{ConstMapping, SizeOf};
use crate::tensor::mapping::Packet;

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

pub(super) fn switch_dm<const T: Tu, D, Chips, Cluster, SrcSlice, SrcElem, DstSlice, DstElem>(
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
                Stride<
                    DstTime<D, DE>,
                    Symbol<Extent<{ Part::BroadcastPost }, false, SS, SE, DS, DE, Pkt<D>>>,
                >,
                Symbol<Extent<{ Part::BroadcastSlice }, false, SS, SE, DS, DE, Pkt<D>>>,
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
    let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG;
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
            type Ring<SS, SE, DS, DE, D> =
                Symbol<Extent<{ Part::Ring }, false, SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type S1<SS, SE, DS, DE, D> =
                Symbol<Extent<{ Part::RingOuter }, false, SS, SE, DS, DE, Symbol<Packet<D>>>>;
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
                    Stride<
                        SrcTime<D, SE>,
                        Symbol<Extent<{ Part::InterSource }, true, SS, SE, DS, DE, Pkt<D>>>,
                    >,
                    Modulo<
                        SrcTime<D, SE>,
                        Symbol<Extent<{ Part::InterSource }, false, SS, SE, DS, DE, Pkt<D>>>,
                    >,
                >,
                Modulo<
                    Stride<
                        SrcTime<D, SE>,
                        Symbol<Extent<{ Part::InterSource }, false, SS, SE, DS, DE, Pkt<D>>>,
                    >,
                    Symbol<Extent<{ Part::InterSlice }, false, SS, SE, DS, DE, Pkt<D>>>,
                >,
            >;
            type OutTime<SS, SE, DS, DE, D> = Pair<
                Pair<
                    Stride<
                        DstTime<D, DE>,
                        Symbol<Extent<{ Part::InterTarget }, true, SS, SE, DS, DE, Pkt<D>>>,
                    >,
                    Modulo<
                        DstTime<D, DE>,
                        Symbol<Extent<{ Part::InterTarget }, false, SS, SE, DS, DE, Pkt<D>>>,
                    >,
                >,
                Modulo<
                    Stride<
                        DstTime<D, DE>,
                        Symbol<Extent<{ Part::InterTarget }, false, SS, SE, DS, DE, Pkt<D>>>,
                    >,
                    Symbol<Extent<{ Part::InterSlice }, false, SS, SE, DS, DE, Pkt<D>>>,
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

pub(super) fn switch_trf<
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
