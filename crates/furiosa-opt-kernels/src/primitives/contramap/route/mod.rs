//! [`Transport::Switch`]: a pass whose values leave their slice, along a route that two mappings
//! decide or that the caller gives.

use furiosa_opt_std::prelude::*;

use super::{Contramap, PktElem, PktTime};
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;
use crate::primitives::hardware::ve::{Order, Sink};
use crate::tensor::layout::{Cells, Packet, SizeOf, Switched};
use crate::tensor::view::{self, Rename};
use layout::{Extent, Part, Route};

mod broadcast;
mod layout;
mod register;
mod resolve;

type PreTrans<SS, SE, DS, DE, D> = m![
    { DS } / ({ Symbol<Extent<{ Part::Ring }, false, SS, SE, DS, DE, Symbol<Packet<D>>>> }),
    { DS } % ({ Symbol<Extent<{ Part::RingOuter }, false, SS, SE, DS, DE, Symbol<Packet<D>>>> }),
    { DS } % ({ Symbol<Extent<{ Part::Ring }, false, SS, SE, DS, DE, Symbol<Packet<D>>>> })
        / ({ Symbol<Extent<{ Part::RingOuter }, false, SS, SE, DS, DE, Symbol<Packet<D>>>> })
];

/// Each cluster turns its own values, which `Dst` may give a new name:
///
/// ```no_run
/// # use furiosa_opt_kernels::primitives::{Transport, contramap};
/// # use furiosa_opt_std::prelude::*;
/// # axes![Half = 2, Two = 2, Lane = 256, Width = 16];
/// type On<Cluster, Slices> = DmTensor<bf16, m![1], Cluster, Slices, m![Width]>;
/// type Turned = On<m![Two], m![Lane % 2, Lane / 2]>;
///
/// fn turn(device: &mut Device, x: &On<m![Half], m![Lane]>) -> Turned {
///     contramap::<Turned, { Transport::Switch(Tu::Sub) }, (), _>(device, x)
/// }
/// # let _: fn(&mut Device, &_) -> Turned = turn;
/// ```
///
/// A cluster that holds none takes no name:
///
/// ```compile_fail,E0080
/// # use furiosa_opt_kernels::primitives::{Transport, contramap};
/// # use furiosa_opt_std::prelude::*;
/// # axes![Half = 2, Two = 2, Lane = 256, Width = 16];
/// type On<Cluster, Slices> = DmTensor<bf16, m![1], Cluster, Slices, m![Width]>;
/// type Turned = On<m![Two], m![Lane % 2, Lane / 2]>;
///
/// fn turn(device: &mut Device, x: &On<m![1 #{!} 2], m![Lane]>) -> Turned {
///     contramap::<Turned, { Transport::Switch(Tu::Sub) }, (), _>(device, x)
/// }
/// # let _: fn(&mut Device, &_) -> Turned = turn;
/// ```
impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Command<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, { Transport::Switch(Tu::Sub) }>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: Switched,
    SrcElem: Cells,
    DstSlice: Cells,
    DstElem: M + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                <DmTensorView<'_, D, Chips, SrcCluster, SrcSlice, SrcElem> as Rename<
                    DmTensorView<'_, D, Chips, DstCluster, SrcSlice, SrcElem>,
                >>::RELABELS,
                "Switch Dm -> Dm clusters keep what they hold"
            );
        }
        let view: DmTensorView<'_, D, Chips, DstCluster, SrcSlice, SrcElem> =
            view::relabel(input.view());
        Self::between(&mut device.sub, view)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Command<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<
        DmTensor<D, Chips, DstCluster, DstSlice, DstElem>,
        { Transport::Switch(Tu::Main) },
    >
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: Switched,
    SrcElem: Cells,
    DstSlice: Cells,
    DstElem: M + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE,
                "Switch Dm -> Dm cluster count must match"
            );
        }
        let view: DmTensorView<'_, D, Chips, DstCluster, SrcSlice, SrcElem> =
            view::relabel(input.view());
        Self::between(&mut device.main, view)
    }
}

impl<D, Chips, DstCluster, DstSlice, DstElem, const BY: Transport>
    Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, BY>
where
    D: MaterializableScalar,
    Chips: M,
    DstCluster: M,
    DstSlice: Cells,
    DstElem: M + 'static,
{
    /// The pass whose route the two mappings decide.
    fn between<const T: Tu, SrcSlice: Switched, SrcElem: M + 'static>(
        unit: &mut TuContext<T>,
        view: DmTensorView<'_, D, Chips, DstCluster, SrcSlice, SrcElem>,
    ) -> DmTensor<D, Chips, DstCluster, DstSlice, DstElem> {
        type Pkt<D> = Symbol<Packet<D>>;
        type Aligned<S, To> = <S as Switched>::NamedBy<To>;
        type FlatElem<E> = Symbol<SizeOf<E>>;
        const {
            assert!(
                SrcSlice::SIZE == Aligned::<SrcSlice, DstSlice>::SIZE,
                "Switch Dm -> Dm aligned slice count must match"
            );
        }
        if const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::broadcast_layout().permute }
        {
            let bcast =
                const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::broadcast_layout() };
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
                view.reshape::<Chips, DstCluster, Aligned<SrcSlice, DstSlice>, SrcElem>()
            };
            return Self::pass::<
                _,
                _,
                _,
                PktTime<D, SrcElem>,
                BcastTime<SrcSlice, SrcElem, DstSlice, DstElem, D>,
            >(unit, view, bcast.config);
        }
        let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::CONFIG;
        if const {
            SrcElem::CONST.try_split_tail(Packet::<D>::SIZE).is_none()
                || (SrcElem::SIZE == DstElem::SIZE
                    && (SrcElem::SIZE == Packet::<D>::SIZE
                        || matches!(
                            Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::CONFIG,
                            SwitchConfig::Transpose { .. }
                        )))
        } {
            let out: DmTensor<D, Chips, DstCluster, DstSlice, FlatElem<DstElem>> = if const {
                matches!(
                    Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::CONFIG,
                    SwitchConfig::Transpose { .. }
                )
            } {
                // SAFETY: identical slice/element counts; PreTrans aligns Broadcast slots for Transpose.
                let flat = unsafe {
                    view.reshape::<
                            Chips,
                            DstCluster,
                            PreTrans<SrcSlice, SrcElem, DstSlice, DstElem, D>,
                            FlatElem<SrcElem>,
                        >()
                };
                Contramap::<DmTensor<_, _, _, _, FlatElem<DstElem>>, BY>::pass::<
                    _,
                    _,
                    _,
                    PktTime<D, FlatElem<SrcElem>>,
                    PktTime<D, FlatElem<DstElem>>,
                >(unit, flat, config)
            } else {
                // SAFETY: identical slice count and flat element count; slice routing preserves Elem.
                let flat = unsafe {
                    view.reshape::<Chips, DstCluster, Aligned<SrcSlice, DstSlice>, FlatElem<SrcElem>>()
                };
                Contramap::<DmTensor<_, _, _, _, FlatElem<DstElem>>, BY>::pass::<
                    _,
                    _,
                    _,
                    PktTime<D, FlatElem<SrcElem>>,
                    PktTime<D, FlatElem<DstElem>>,
                >(unit, flat, config)
            };
            // SAFETY: SrcElem == DstElem and FlatElem<DstElem>::SIZE == DstElem::SIZE.
            return unsafe { out.reshape::<Chips, DstCluster, DstSlice, DstElem>() };
        }
        if const {
            matches!(
                Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::CONFIG,
                SwitchConfig::InterTranspose { .. }
            )
        } {
            let layout =
                const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::inter_layout() };
            if layout.permute {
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
                return Self::pass::<
                    _,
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
                    PermTime<
                        { Part::InterTarget },
                        SrcSlice,
                        SrcElem,
                        DstSlice,
                        DstElem,
                        D,
                        PktTime<D, DstElem>,
                    >,
                >(unit, view, layout.config);
            }
            return Self::pass::<_, _, _, PktTime<D, SrcElem>, PktTime<D, DstElem>>(
                unit, view, config,
            );
        }
        // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
        let view =
            unsafe { view.reshape::<Chips, DstCluster, Aligned<SrcSlice, DstSlice>, SrcElem>() };
        Self::pass::<_, _, _, PktTime<D, SrcElem>, PktTime<D, DstElem>>(unit, view, config)
    }
}

/// Along the route the caller gives.
impl<'a, K, R, D, To: M, X: M, C: M, S: M, Source: M, Elem: M, O>
    Command<(DmTensorView<'a, D, X, C, S, Source>, SwitchConfig, K)>
    for Contramap<DmTensor<D, X, C, To, Elem>, { Transport::Switch(Tu::Main) }, O>
where
    K: Sink<D, X, C, To, Elem, Output = R>,
    D: MaterializableScalar,
    O: Order<D, DmTensor<D, X, C, To, Elem>, Kept: M>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, route, sink): (DmTensorView<'a, D, X, C, S, Source>, SwitchConfig, K),
    ) -> R {
        Self::route(&mut device.main, source, route, sink)
    }
}

/// Along the route the caller gives.
impl<'a, K, R, D, To: M, X: M, C: M, S: M, Source: M, Elem: M, O>
    Command<(DmTensorView<'a, D, X, C, S, Source>, SwitchConfig, K)>
    for Contramap<DmTensor<D, X, C, To, Elem>, { Transport::Switch(Tu::Sub) }, O>
where
    K: Sink<D, X, C, To, Elem, Output = R>,
    D: MaterializableScalar,
    O: Order<D, DmTensor<D, X, C, To, Elem>, Kept: M>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, route, sink): (DmTensorView<'a, D, X, C, S, Source>, SwitchConfig, K),
    ) -> R {
        Self::route(&mut device.sub, source, route, sink)
    }
}

impl<D: MaterializableScalar, X: M, C: M, To: M, Elem: M, O, const BY: Transport>
    Contramap<DmTensor<D, X, C, To, Elem>, BY, O>
{
    /// The packets of `source` sent by `unit` along `route`.
    fn route<const T: Tu, S: M, Source: M, K>(
        unit: &mut TuContext<T>,
        source: DmTensorView<'_, D, X, C, S, Source>,
        route: SwitchConfig,
        sink: K,
    ) -> K::Output
    where
        O: Order<D, DmTensor<D, X, C, To, Elem>, Kept: M>,
        K: Sink<D, X, C, To, Elem>,
    {
        let stream = unit
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .switch::<To, O::Switched>(route)
            .collect::<O::Time, O::Packet>();
        sink.commit(stream.commit_trim::<O::Kept>())
    }

    /// A pass along `config` that fetches in `Reads` packets and stores in `Writes`.
    fn pass<const T: Tu, From: M, Source: M, Reads: M, Writes: M>(
        unit: &mut TuContext<T>,
        input: DmTensorView<'_, D, X, C, From, Source>,
        config: SwitchConfig,
    ) -> DmTensor<D, X, C, To, Elem> {
        unit.begin(input)
            .fetch::<Reads, PktElem<D, Source>>()
            .switch::<To, Writes>(config)
            .collect::<Writes, PktElem<D, Elem>>()
            .commit_trim::<PktElem<D, Elem>>()
            .commit()
    }
}

/// The route from the packets of one mapping to those of another.
pub(crate) const fn switch_config<SrcSlice, SrcTime, DstSlice, DstTime>() -> SwitchConfig
where
    SrcSlice: Switched,
    SrcTime: M + 'static,
    DstSlice: Cells,
    DstTime: M + 'static,
{
    Route::between::<SrcSlice, SrcTime, DstSlice, DstTime>()
}
