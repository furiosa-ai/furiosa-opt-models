//! The stream that carries rows through the switch into TRF.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{AlignSlice, config::Route, switch_config};
use crate::ops::primitives::method::TRF;
use crate::tensor::map::ConstMapping;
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
