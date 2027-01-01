//! [`Transport::Switch`] into register files.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{Contramap, PktElem, PktTime};
use super::PreTrans;
use super::layout::Route;
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Prefix, TRF, Transport};
use crate::primitives::hardware::ve::Order;
use crate::tensor::layout::{Packet, Switched};

#[derive(Clone, Debug)]
struct WidePkt<D, SS, SE, DS, L, DE>(PhantomData<(D, SS, SE, DS, L, DE)>);

impl<
    D: MaterializableScalar + 'static,
    SS: Switched,
    SE: M + 'static,
    DS: M + 'static,
    L: M + 'static,
    DE: M + 'static,
> AxisName for WidePkt<D, SS, SE, DS, L, DE>
{
    const NAME: Ident = Ident::new("WidePkt");
    const SIZE: usize = match Self::resolve() {
        Some((wide, _)) => wide,
        None => Packet::<D>::SIZE,
    };
}

impl<
    D: MaterializableScalar,
    SS: Switched,
    SE: M + 'static,
    DS: M + 'static,
    L: M + 'static,
    DE: M + 'static,
> WidePkt<D, SS, SE, DS, L, DE>
{
    /// The widest packet, past one flit, that a broadcast moves whole, and its configuration.
    const fn resolve() -> Option<(usize, SwitchConfig)> {
        let pkt = Packet::<D>::SIZE;
        let max_pkt = 128 / (D::BITS / 8);
        if SS::SIZE != DS::SIZE {
            return None;
        }
        let mut wide = pkt * 2;
        while wide <= max_pkt {
            if SE::SIZE.is_multiple_of(wide)
                && DE::SIZE.is_multiple_of(wide)
                && let Some((src_time, src_pkt)) = SE::CONST.try_split_tail(wide)
                && let Some((dst_elem_time, dst_pkt)) = DE::CONST.try_split_tail(wide)
                && src_pkt.eq(dst_pkt)
            {
                let out_time = L::CONST.concat(dst_elem_time);
                let in_t = src_time.size();
                let out_t = out_time.size();
                if out_t > in_t && out_t.is_multiple_of(in_t) {
                    let ratio = out_t / in_t;
                    if SS::SIZE.is_multiple_of(ratio)
                        && let Some(cfg) =
                            Route::broadcast1(SS::CONST, src_time, DS::CONST, out_time, ratio)
                    {
                        return Some((wide, cfg));
                    }
                }
            }
            wide *= 2;
        }
        None
    }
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
    SrcSlice: Switched,
    SrcElem: M + 'static,
    DstSlice: M + 'static,
    Lane: M + 'static,
    DstElem: M + 'static,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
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
        let unit = &mut device.sub;
        type DstTime<D, L, E> = m![{ L }, { PktTime<D, E> }];
        let config = const {
            if let Some((_, cfg)) =
                WidePkt::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>::resolve()
            {
                cfg
            } else {
                Route::between::<SrcSlice, PktTime<D, SrcElem>, DstSlice, DstTime<D, Lane, DstElem>>(
                )
            }
        };
        if const { WidePkt::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>::resolve().is_some() } {
            type Wp<D, SS, SE, DS, L, DE> = Symbol<WidePkt<D, SS, SE, DS, L, DE>>;
            // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
            let view = unsafe {
                input
                    .view()
                    .reshape::<Chips, DstCluster, SrcSlice::NamedBy<DstSlice>, SrcElem>()
            };
            return unit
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
            WidePkt::<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem>::resolve().is_none()
                && matches!(
                    Route::between::<
                        SrcSlice,
                        PktTime<D, SrcElem>,
                        DstSlice,
                        DstTime<D, Lane, DstElem>,
                    >(),
                    SwitchConfig::Transpose { .. }
                )
        } {
            // SAFETY: equivalent physical cluster count; preserve SrcSlice for Transpose.
            let view = unsafe {
                input
                    .view()
                    .reshape::<Chips, DstCluster, SrcSlice, SrcElem>()
            };
            return unit
                .begin(view)
                .fetch::<PktTime<D, SrcElem>, PktElem<D, SrcElem>>()
                .switch::<DstSlice, DstTime<D, Lane, DstElem>>(config)
                .collect::<DstTime<D, Lane, DstElem>, PktElem<D, DstElem>>()
                .to_trf();
        }
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, SrcSlice::NamedBy<DstSlice>, SrcElem>()
        };
        unit.begin(view)
            .fetch::<PktTime<D, SrcElem>, PktElem<D, SrcElem>>()
            .switch::<DstSlice, DstTime<D, Lane, DstElem>>(config)
            .collect::<DstTime<D, Lane, DstElem>, PktElem<D, DstElem>>()
            .to_trf()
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
    SrcSlice: Switched,
    SrcElem: M + 'static,
    DstSlice: M + 'static,
    DstElem: M + 'static,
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
        Self::check();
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
            Self::pass(&mut device.sub, view, config)
        } else {
            // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
            let view = unsafe {
                input
                    .view()
                    .reshape::<Chips, DstCluster, SrcSlice::NamedBy<DstSlice>, SrcElem>()
            };
            Self::pass(&mut device.sub, view, config)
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

/// Fills the registers with the first `Row`s, a number known at run time. What they hold past those is
/// unspecified.
impl<'a, D, To: M, Lane: M, X: M, C: M, S: M, Source: M, Elem: M, Row: M, O>
    Command<(
        DmTensorView<'a, D, X, C, S, Source>,
        SwitchConfig,
        Prefix<Row>,
    )> for Contramap<TrfTensor<D, X, C, To, Lane, Elem>, { Transport::Switch(Tu::Sub) }, O>
where
    D: MaterializableScalar,
    O: Order<D, TrfTensor<D, X, C, To, Lane, Elem>>,
{
    type Output = TrfTensor<D, X, C, To, Lane, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (source, route, count): (
            DmTensorView<'a, D, X, C, S, Source>,
            SwitchConfig,
            Prefix<Row>,
        ),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .switch::<To, O::Switched>(route)
            .collect::<O::Time, O::Packet>()
            .to_trf_prefix::<Row, _, _>(count.0)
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

impl<D: MaterializableScalar + VeScalar, X: M, C: M, To: M, Elem: M>
    Contramap<VrfTensor<D, X, C, To, Elem>, { Transport::Switch(Tu::Sub) }>
{
    /// A pass along `config` that reads and writes elements in their own order.
    fn pass<From: M, Source: M>(
        unit: &mut TuContext<{ Tu::Sub }>,
        input: DmTensorView<'_, D, X, C, From, Source>,
        config: SwitchConfig,
    ) -> VrfTensor<D, X, C, To, Elem> {
        unit.begin(input)
            .fetch::<PktTime<D, Source>, PktElem<D, Source>>()
            .switch::<To, PktTime<D, Elem>>(config)
            .collect::<PktTime<D, Elem>, PktElem<D, Elem>>()
            .to_vrf()
    }
}
