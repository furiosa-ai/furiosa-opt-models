//! Compile-time `SwitchConfig` resolution and switch-routed `Dm -> Dm|Trf|Vrf` transfers.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contramap, PktElem, PktTime, check_vrf};
use crate::Module;
use crate::ops::primitives::method::{Sub, Switch, TRF};
use crate::tensor::map::{ConstMapping, SizeOf};
use crate::tensor::mapping::Packet;

use config::{Extent, Part, Route};

mod config;

type PreTrans<SS, SE, DS, DE, D> = m![
    { DS } / ({ Symbol<Extent<{ Part::Ring }, false, SS, SE, DS, DE, Symbol<Packet<D>>>> }),
    { DS } % ({ Symbol<Extent<{ Part::RingOuter }, false, SS, SE, DS, DE, Symbol<Packet<D>>>> }),
    { DS } % ({ Symbol<Extent<{ Part::Ring }, false, SS, SE, DS, DE, Symbol<Packet<D>>>> })
        / ({ Symbol<Extent<{ Part::RingOuter }, false, SS, SE, DS, DE, Symbol<Packet<D>>>> })
];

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

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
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

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, Lane, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>, Switch<Sub>>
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

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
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
                input.view().reshape::<
                    Chips,
                    DstCluster,
                    <SrcSlice as AlignSlice<DstSlice>>::Aligned,
                    SrcElem,
                >()
            };
            vrf_switch(&mut device.sub, view, config)
        }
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
    Route::resolve(SrcSlice::MAP, SrcTime::MAP, DstSlice::MAP, DstTime::MAP)
}

fn dm_switch<
    const T: Tu,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    InSlice: M,
    SrcElem: M,
    FetchTime: M,
    FetchPkt: M,
    DstSlice: M,
    OutTime: M,
    OutPkt: M,
    DstElem: M,
>(
    tu: &mut TuContext<T>,
    view: DmTensorView<'_, D, Chips, Cluster, InSlice, SrcElem>,
    config: SwitchConfig,
) -> DmTensor<D, Chips, Cluster, DstSlice, DstElem> {
    tu.begin(view)
        .fetch::<FetchTime, FetchPkt>()
        .switch::<DstSlice, OutTime>(config)
        .collect::<OutTime, OutPkt>()
        .commit_trim::<OutPkt>()
        .commit()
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

fn trf_switch<
    const T: Tu,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    InSlice: M,
    SrcElem: M,
    FetchTime: M,
    FetchPkt: M,
    DstSlice: M,
    SwitchTime: M,
    Lane: M,
    DstElem: M,
>(
    tu: &mut TuContext<T>,
    view: DmTensorView<'_, D, Chips, Cluster, InSlice, SrcElem>,
    config: SwitchConfig,
) -> TrfTensor<D, Chips, Cluster, DstSlice, Lane, DstElem> {
    tu.begin(view)
        .fetch::<FetchTime, FetchPkt>()
        .switch::<DstSlice, SwitchTime>(config)
        .collect::<m![{ Lane }, { PktTime<D, DstElem> }], PktElem<D, DstElem>>()
        .to_trf()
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
    if const {
        Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::broadcast_plan().permute
    } {
        let bcast = const {
            Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::broadcast_plan()
        };
        type Pkt<D> = Symbol<Packet<D>>;
        type BcastTime<SS, SE, DS, DE, D> = Pair<
            PktTime<D, SE>,
            Modulo<
                Stride<
                    PktTime<D, DE>,
                    Symbol<Extent<{ Part::BroadcastPost }, false, SS, SE, DS, DE, Pkt<D>>>,
                >,
                Symbol<Extent<{ Part::BroadcastSlice }, false, SS, SE, DS, DE, Pkt<D>>>,
            >,
        >;
        // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
        let view = unsafe {
            input.reshape::<Chips, Cluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>()
        };
        return dm_switch::<
            T,
            D,
            Chips,
            Cluster,
            _,
            SrcElem,
            PktTime<D, SrcElem>,
            PktElem<D, SrcElem>,
            DstSlice,
            BcastTime<SrcSlice, SrcElem, DstSlice, DstElem, D>,
            PktElem<D, DstElem>,
            DstElem,
        >(tu, view, bcast.config);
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
        let out: DmTensor<D, Chips, Cluster, DstSlice, FlatElem<DstElem>> = if is_transpose {
            // SAFETY: identical slice/element counts; PreTrans aligns Broadcast slots for Transpose.
            let flat = unsafe {
                input.reshape::<
                    Chips,
                    Cluster,
                    PreTrans<SrcSlice, SrcElem, DstSlice, DstElem, D>,
                    FlatElem<SrcElem>,
                >()
            };
            dm_switch::<
                T,
                D,
                Chips,
                Cluster,
                _,
                _,
                PktTime<D, FlatElem<SrcElem>>,
                PktElem<D, FlatElem<SrcElem>>,
                DstSlice,
                PktTime<D, FlatElem<DstElem>>,
                PktElem<D, FlatElem<DstElem>>,
                _,
            >(tu, flat, config)
        } else {
            // SAFETY: identical slice count and flat element count; pure slice routing preserves Elem.
            let flat = unsafe {
                input.reshape::<
                    Chips,
                    Cluster,
                    <SrcSlice as AlignSlice<DstSlice>>::Aligned,
                    FlatElem<SrcElem>,
                >()
            };
            dm_switch::<
                T,
                D,
                Chips,
                Cluster,
                _,
                _,
                PktTime<D, FlatElem<SrcElem>>,
                PktElem<D, FlatElem<SrcElem>>,
                DstSlice,
                PktTime<D, FlatElem<DstElem>>,
                PktElem<D, FlatElem<DstElem>>,
                _,
            >(tu, flat, config)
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
            type PermTime<const PART: Part, SS, SE, DS, DE, D, TMap> = Pair<
                Pair<
                    Stride<TMap, Symbol<Extent<PART, true, SS, SE, DS, DE, Pkt<D>>>>,
                    Modulo<TMap, Symbol<Extent<PART, false, SS, SE, DS, DE, Pkt<D>>>>,
                >,
                Modulo<
                    Stride<TMap, Symbol<Extent<PART, false, SS, SE, DS, DE, Pkt<D>>>>,
                    Symbol<Extent<{ Part::InterSlice }, false, SS, SE, DS, DE, Pkt<D>>>,
                >,
            >;
            return dm_switch::<
                T,
                D,
                Chips,
                Cluster,
                _,
                _,
                PermTime<
                    { Part::InterSource },
                    SrcSlice,
                    SrcElem,
                    DstSlice,
                    DstElem,
                    D,
                    PktTime<D, SrcElem>,
                >,
                PktElem<D, SrcElem>,
                DstSlice,
                PermTime<
                    { Part::InterTarget },
                    SrcSlice,
                    SrcElem,
                    DstSlice,
                    DstElem,
                    D,
                    PktTime<D, DstElem>,
                >,
                PktElem<D, DstElem>,
                _,
            >(tu, input, plan.config);
        }
        return dm_switch::<
            T,
            D,
            Chips,
            Cluster,
            _,
            _,
            PktTime<D, SrcElem>,
            PktElem<D, SrcElem>,
            DstSlice,
            PktTime<D, DstElem>,
            PktElem<D, DstElem>,
            _,
        >(tu, input, config);
    }
    // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
    let view = unsafe {
        input.reshape::<Chips, Cluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>()
    };
    dm_switch::<
        T,
        D,
        Chips,
        Cluster,
        _,
        _,
        PktTime<D, SrcElem>,
        PktElem<D, SrcElem>,
        DstSlice,
        PktTime<D, DstElem>,
        PktElem<D, DstElem>,
        _,
    >(tu, view, config)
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
        let view = unsafe {
            input
                .reshape::<Chips, DstCluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>(
                )
        };
        return trf_switch::<
            T,
            D,
            Chips,
            DstCluster,
            _,
            _,
            m![{ SrcElem } / ({ Wp<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem> })],
            m![{ SrcElem } % ({ Wp<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem> })],
            DstSlice,
            m![{ Lane }, { DstElem } / ({ Wp<D, SrcSlice, SrcElem, DstSlice, Lane, DstElem> })],
            Lane,
            DstElem,
        >(tu, view, config);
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
        return trf_switch::<
            T,
            D,
            Chips,
            DstCluster,
            _,
            _,
            PktTime<D, SrcElem>,
            PktElem<D, SrcElem>,
            DstSlice,
            DstTime<D, Lane, DstElem>,
            Lane,
            DstElem,
        >(tu, view, config);
    }
    // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
    let view = unsafe {
        input.reshape::<Chips, DstCluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>()
    };
    trf_switch::<
        T,
        D,
        Chips,
        DstCluster,
        _,
        _,
        PktTime<D, SrcElem>,
        PktElem<D, SrcElem>,
        DstSlice,
        DstTime<D, Lane, DstElem>,
        Lane,
        DstElem,
    >(tu, view, config)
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
        let from_route = Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::CONFIG;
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
        let cfg = Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::CONFIG;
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
            Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::CONFIG,
            plan.config
        );
    }
}
