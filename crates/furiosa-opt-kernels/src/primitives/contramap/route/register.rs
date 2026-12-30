//! [`Transport::Switch`] into register files.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::direct::check_vrf;
use super::super::{Contramap, PktElem, PktTime};
use super::layout::Route;
use super::{PreTrans, switch_config};
use crate::primitives::Command;
use crate::primitives::hardware::engine::{TRF, Transport};
use crate::primitives::hardware::layout::ConstMapping;
use crate::primitives::hardware::layout::Packet;
use crate::primitives::hardware::ve::Order;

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

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, Lane, DstElem>
    Command<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<
        TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>,
        { Transport::Switch(Tu::Sub) },
    >
where
    D: MaterializableScalar + 'static,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        switch_trf(&mut device.sub, input.view())
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Command<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<
        VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>,
        { Transport::Switch(Tu::Sub) },
    >
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice::NamedBy<DstSlice>>::SIZE,
                "Switch Dm -> Vrf cluster and aligned slice counts must match"
            );
        }
        check_vrf::<D, DstElem>();
        let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG;
        if const {
            matches!(
                Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG,
                SwitchConfig::Transpose { .. }
            )
        } {
            // SAFETY: Transpose swaps slice1/slice0 within ring; PreTrans matches physical layout.
            let view = unsafe {
                input.view().reshape::<
                    Chips,
                    DstCluster,
                    PreTrans<SrcSlice, SrcElem, DstSlice, DstElem, D>,
                    SrcElem,
                >()
            };
            vrf_switch(&mut device.sub, view, config)
        } else {
            // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
            let view = unsafe {
                input
                    .view()
                    .reshape::<Chips, DstCluster, SrcSlice::NamedBy<DstSlice>, SrcElem>()
            };
            vrf_switch(&mut device.sub, view, config)
        }
    }
}

/// Along the route the caller gives.
impl<'a, D, To: M, Lane: M, Chip: M, Cluster: M, Slice: M, Source: M, Elem: M, O>
    Command<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        SwitchConfig,
    )> for Contramap<TrfTensor<D, Chip, Cluster, To, Lane, Elem>, { Transport::Switch(Tu::Sub) }, O>
where
    D: MaterializableScalar,
    O: Order<D, TrfTensor<D, Chip, Cluster, To, Lane, Elem>>,
{
    type Output = TrfTensor<D, Chip, Cluster, To, Lane, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (source, route): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            SwitchConfig,
        ),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .switch::<To, O::Switched>(route)
            .collect::<O::Time, O::Packet>()
            .to_trf()
    }
}

/// Along the route the caller gives. Values can widen on their way.
impl<'a, D, V: VeScalar, To: M, Chip: M, Cluster: M, Slice: M, Source: M, Elem: M, O>
    Command<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        SwitchConfig,
    )> for Contramap<VrfTensor<V, Chip, Cluster, To, Elem>, { Transport::Switch(Tu::Sub) }, O>
where
    D: MaterializableScalar + FetchCast<V>,
    O: Order<D, VrfTensor<V, Chip, Cluster, To, Elem>>,
{
    type Output = VrfTensor<V, Chip, Cluster, To, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (source, route): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            SwitchConfig,
        ),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_cast::<V>()
            .switch::<To, O::Switched>(route)
            .collect::<O::Time, O::Packet>()
            .to_vrf()
    }
}

fn vrf_switch<
    D: MaterializableScalar + VeScalar,
    Chips: M,
    Cluster: M,
    InSlice: M,
    SrcElem: M,
    DstSlice: M,
    DstElem: M,
>(
    sub: &mut TuContext<{ Tu::Sub }>,
    view: DmTensorView<'_, D, Chips, Cluster, InSlice, SrcElem>,
    config: SwitchConfig,
) -> VrfTensor<D, Chips, Cluster, DstSlice, DstElem> {
    sub.begin(view)
        .fetch::<PktTime<D, SrcElem>, PktElem<D, SrcElem>>()
        .switch::<DstSlice, PktTime<D, DstElem>>(config)
        .collect::<PktTime<D, DstElem>, PktElem<D, DstElem>>()
        .to_vrf()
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
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    const {
        assert!(
            SrcCluster::SIZE == DstCluster::SIZE
                && SrcSlice::SIZE == <SrcSlice::NamedBy<DstSlice>>::SIZE,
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
    type DstTime<D, L, E> = m![{ L }, { PktTime<D, E> }];
    let config = const {
        if let Some((_, cfg)) = trf_wide_packet::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>() {
            cfg
        } else {
            switch_config::<SrcSlice, PktTime<D, SrcElem>, DstSlice, DstTime<D, Lane, DstElem>>()
        }
    };
    if const { trf_wide_packet::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>().is_some() } {
        type Wp<D, SS, SE, DS, L, DE> = Symbol<WidePkt<D, SS, SE, DS, L, DE>>;
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let view =
            unsafe { input.reshape::<Chips, DstCluster, SrcSlice::NamedBy<DstSlice>, SrcElem>() };
        return tu
            .begin(view)
            .fetch::<
                m![{ SrcElem } / ({ Wp<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem> })],
                m![{ SrcElem } % ({ Wp<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem> })],
            >()
            .switch::<
                DstSlice,
                m![{ Lane }, { DstElem } / ({ Wp<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem> })],
            >(config)
            .collect::<DstTime<D, Lane, DstElem>, PktElem<D, DstElem>>()
            .to_trf();
    }
    if const {
        trf_wide_packet::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>().is_none()
            && matches!(
                switch_config::<SrcSlice, PktTime<D, SrcElem>, DstSlice, DstTime<D, Lane, DstElem>>(
                ),
                SwitchConfig::Transpose { .. }
            )
    } {
        // SAFETY: equivalent physical cluster count; preserve SrcSlice for Transpose.
        let view = unsafe { input.reshape::<Chips, DstCluster, SrcSlice, SrcElem>() };
        return tu
            .begin(view)
            .fetch::<PktTime<D, SrcElem>, PktElem<D, SrcElem>>()
            .switch::<DstSlice, DstTime<D, Lane, DstElem>>(config)
            .collect::<DstTime<D, Lane, DstElem>, PktElem<D, DstElem>>()
            .to_trf();
    }
    // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
    let view =
        unsafe { input.reshape::<Chips, DstCluster, SrcSlice::NamedBy<DstSlice>, SrcElem>() };
    tu.begin(view)
        .fetch::<PktTime<D, SrcElem>, PktElem<D, SrcElem>>()
        .switch::<DstSlice, DstTime<D, Lane, DstElem>>(config)
        .collect::<DstTime<D, Lane, DstElem>, PktElem<D, DstElem>>()
        .to_trf()
}
