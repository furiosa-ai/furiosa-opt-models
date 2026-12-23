//! Switch-routed `Dm -> Dm`, `Dm -> Trf`, and `Dm -> Vrf` transfers with compile-time `SwitchConfig`.

use furiosa_opt_std::prelude::*;

use super::map::{ConstMapping, SizeOf};
use super::route::{
    AlignSlice, InterDstPost, InterDstPreDiv, InterSlice1, InterSrcPost, InterSrcPreDiv, Route,
    inter_plan, switch_config,
};
use super::{Transfer, check_vrf};
use crate::Op;
use crate::ops::method::{Main, Sub, Switch};
use crate::ops::scaled::{ScaleFormat, Scaled};
use crate::specialize::TRF;
use crate::tensor::mapping::Packet;

impl<D, Chips, Cluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Op<&DmTensor<D, Chips, Cluster, SrcSlice, SrcElem>>
    for Transfer<DmTensor<D, Chips, Cluster, DstSlice, DstElem>, Switch<Main>>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        switch_to_dm(&mut device.main, input.view())
    }
}

impl<D, Chips, Cluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Op<&DmTensor<D, Chips, Cluster, SrcSlice, SrcElem>>
    for Transfer<DmTensor<D, Chips, Cluster, DstSlice, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        switch_to_dm(&mut device.sub, input.view())
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, Lane, DstElem>
    Op<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice>,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        switch_to_trf(&mut device.sub, input.view())
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, Lane, DstElem>
    Op<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>, Switch<Main>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice>,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        switch_to_trf(&mut device.main, input.view())
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Op<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice>,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    DstElem: ConstMapping,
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
    Op<&Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, F>>
    for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice>,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    DstElem: ConstMapping,
    F: ScaleFormat,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, F>,
    ) -> Self::Output {
        Op::forward(self, device, &input.scales)
    }
}

impl<SrcD, DstD, Chips, Cluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Op<&DmTensor<SrcD, Chips, Cluster, SrcSlice, SrcElem>>
    for Transfer<VrfTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Switch<Main>>
where
    SrcD: MaterializableScalar + FetchCast<DstD>,
    DstD: VeScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice>,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    DstElem: ConstMapping,
{
    type Output = VrfTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<SrcD, Chips, Cluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcSlice::SIZE == <SrcSlice as AlignSlice<DstSlice>>::Aligned::SIZE,
                "Switch Dm -> Vrf aligned slice count must match"
            );
        }
        check_vrf::<DstD, DstElem>();
        type SrcTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
        type SrcPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        type DstTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
        type DstPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<DstD>>>::config();
        // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, Cluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>()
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

fn switch_to_dm<const T: Tu, D, Chips, Cluster, SrcSlice, SrcElem, DstSlice, DstElem>(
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
    let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::config();
    let plan = const { inter_plan::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>() };
    if const {
        SrcElem::MAP.try_split_inner(Packet::<D>::SIZE).is_none()
            || (SrcElem::SIZE == DstElem::SIZE
                && (SrcElem::SIZE == Packet::<D>::SIZE
                    || matches!(
                        Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::config(),
                        SwitchConfig::Transpose { .. }
                    )))
    } {
        type FlatElem<E> = Symbol<SizeOf<E>>;
        type FlatTime<D, E> = m![{ FlatElem<E> } / ({ Symbol<Packet<D>> })];
        type FlatPkt<D, E> = m![{ FlatElem<E> } % ({ Symbol<Packet<D>> })];
        if const {
            matches!(
                Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::config(),
                SwitchConfig::Transpose { .. }
            )
        } {
            // SAFETY: identical slice count and flat element count; preserve SrcSlice for Transpose.
            let flat = unsafe { input.reshape::<Chips, Cluster, SrcSlice, FlatElem<SrcElem>>() };
            let out = tu
                .begin(flat)
                .fetch::<FlatTime<D, SrcElem>, FlatPkt<D, SrcElem>>()
                .switch::<DstSlice, FlatTime<D, DstElem>>(config)
                .collect::<FlatTime<D, DstElem>, FlatPkt<D, DstElem>>()
                .commit_trim::<FlatPkt<D, DstElem>>()
                .commit::<FlatElem<DstElem>>();
            // SAFETY: SrcElem == DstElem and FlatElem<DstElem>::SIZE == DstElem::SIZE.
            return unsafe { out.reshape::<Chips, Cluster, DstSlice, DstElem>() };
        }
        // SAFETY: identical slice count and flat element count; pure slice routing preserves Elem.
        let flat = unsafe {
            input.reshape::<Chips, Cluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, FlatElem<SrcElem>>()
        };
        let out = tu
            .begin(flat)
            .fetch::<FlatTime<D, SrcElem>, FlatPkt<D, SrcElem>>()
            .switch::<DstSlice, FlatTime<D, DstElem>>(config)
            .collect::<FlatTime<D, DstElem>, FlatPkt<D, DstElem>>()
            .commit_trim::<FlatPkt<D, DstElem>>()
            .commit::<FlatElem<DstElem>>();
        // SAFETY: SrcElem == DstElem and FlatElem<DstElem>::SIZE == DstElem::SIZE.
        return unsafe { out.reshape::<Chips, Cluster, DstSlice, DstElem>() };
    }
    // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
    let view = unsafe {
        input.reshape::<Chips, Cluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>()
    };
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
        tu.begin(view)
            .fetch::<FetchTime<SrcSlice, SrcElem, DstSlice, DstElem, D>, SrcPkt<D, SrcElem>>()
            .switch::<DstSlice, OutTime<SrcSlice, SrcElem, DstSlice, DstElem, D>>(plan.config)
            .collect::<OutTime<SrcSlice, SrcElem, DstSlice, DstElem, D>, DstPkt<D, DstElem>>()
            .commit_trim::<DstPkt<D, DstElem>>()
            .commit()
    } else {
        tu.begin(view)
            .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
            .switch::<DstSlice, DstTime<D, DstElem>>(config)
            .collect::<DstTime<D, DstElem>, DstPkt<D, DstElem>>()
            .commit_trim::<DstPkt<D, DstElem>>()
            .commit()
    }
}

fn switch_to_trf<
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
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice>,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping,
    DstElem: ConstMapping,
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
        switch_config::<SrcSlice, SrcTime<D, SrcElem>, DstSlice, DstTime<D, Lane, DstElem>>()
    };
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
