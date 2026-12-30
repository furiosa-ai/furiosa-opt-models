//! [`Transport::Switch`]: a pass whose values leave their slice, along a route that two mappings
//! decide or that the caller gives.

use furiosa_opt_std::prelude::*;

use super::{Contramap, PktElem, PktTime};
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;
use crate::primitives::hardware::layout::{Packet, SizeOf, Switched};
use crate::primitives::hardware::ve::{Beside, Call, Order, VeOutput};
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

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Command<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, { Transport::Switch(Tu::Sub) }>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: Switched,
    SrcElem: M + 'static,
    DstSlice: M + 'static,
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
        // SAFETY: equivalent physical cluster count; preserves per-cluster data ownership.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, SrcSlice, SrcElem>()
        };
        switch_dm(&mut device.sub, view)
    }
}

/// Along the route the caller gives.
impl<'a, Args, K, R, D, To: M, X: M, C: M, S: M, Source: M, Elem: M, O> Command<Args>
    for Contramap<DmTensor<D, X, C, To, Elem>, { Transport::Switch(Tu::Main) }, O>
where
    Args: Call<Beside, Inputs = (DmTensorView<'a, D, X, C, S, Source>, SwitchConfig), Sink = K>,
    K: VeOutput<Elem> + CommitTarget<D, X, C, To, <K as VeOutput<Elem>>::Element, Output = R>,
    D: MaterializableScalar,
    O: Order<D, DmTensor<D, X, C, To, Elem>, Kept: M>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let ((source, route), sink) = args.split();
        routed::<_, O, _, _, _, _, _, To, Elem, _>(&mut device.main, source, route, sink)
    }
}

/// Along the route the caller gives.
impl<'a, Args, K, R, D, To: M, X: M, C: M, S: M, Source: M, Elem: M, O> Command<Args>
    for Contramap<DmTensor<D, X, C, To, Elem>, { Transport::Switch(Tu::Sub) }, O>
where
    Args: Call<Beside, Inputs = (DmTensorView<'a, D, X, C, S, Source>, SwitchConfig), Sink = K>,
    K: VeOutput<Elem> + CommitTarget<D, X, C, To, <K as VeOutput<Elem>>::Element, Output = R>,
    D: MaterializableScalar,
    O: Order<D, DmTensor<D, X, C, To, Elem>, Kept: M>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let ((source, route), sink) = args.split();
        routed::<_, O, _, _, _, _, _, To, Elem, _>(&mut device.sub, source, route, sink)
    }
}

fn routed<const T: Tu, O, D, X: M, C: M, S: M, Source: M, To: M, Elem: M, K>(
    unit: &mut TuContext<T>,
    source: DmTensorView<'_, D, X, C, S, Source>,
    route: SwitchConfig,
    sink: K,
) -> K::Output
where
    O: Order<D, DmTensor<D, X, C, To, Elem>, Kept: M>,
    D: MaterializableScalar,
    K: VeOutput<Elem> + CommitTarget<D, X, C, To, <K as VeOutput<Elem>>::Element>,
{
    unit.begin(source)
        .fetch::<O::FetchTime, O::Fetch>()
        .switch::<To, O::Switched>(route)
        .collect::<O::Time, O::Packet>()
        .commit_trim::<O::Kept>()
        .commit_to(sink)
}

/// Resolves `SwitchConfig` from `(SrcSlice, SrcTime) -> (DstSlice, DstTime)` at compile time.
const fn switch_config<SrcSlice, SrcTime, DstSlice, DstTime>() -> SwitchConfig
where
    SrcSlice: Switched,
    SrcTime: M + 'static,
    DstSlice: M + 'static,
    DstTime: M + 'static,
{
    Route::resolve(
        SrcSlice::CONST,
        SrcTime::CONST,
        DstSlice::CONST,
        DstTime::CONST,
    )
}

fn switch_dm<const T: Tu, D, Chips, Cluster, SrcSlice, SrcElem, DstSlice, DstElem>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, D, Chips, Cluster, SrcSlice, SrcElem>,
) -> DmTensor<D, Chips, Cluster, DstSlice, DstElem>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: Switched,
    SrcElem: M + 'static,
    DstSlice: M + 'static,
    DstElem: M + 'static,
{
    type Pkt<D> = Symbol<Packet<D>>;
    type Aligned<S, To> = <S as Switched>::NamedBy<To>;
    type FlatElem<E> = Symbol<SizeOf<E>>;
    const {
        assert!(
            SrcSlice::SIZE == Aligned::<SrcSlice, DstSlice>::SIZE,
            "Switch Dm -> Dm aligned slice count must match"
        );
    }
    if const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::broadcast_layout().permute } {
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
        let view =
            unsafe { input.reshape::<Chips, Cluster, Aligned<SrcSlice, DstSlice>, SrcElem>() };
        return pass::<
            _,
            _,
            _,
            _,
            _,
            _,
            PktTime<D, SrcElem>,
            BcastTime<SrcSlice, SrcElem, DstSlice, DstElem, D>,
            _,
            _,
        >(tu, view, bcast.config);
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
        let out: DmTensor<D, Chips, Cluster, DstSlice, FlatElem<DstElem>> = if const {
            matches!(
                Route::<SrcSlice, SrcElem, DstSlice, DstElem, Pkt<D>>::CONFIG,
                SwitchConfig::Transpose { .. }
            )
        } {
            // SAFETY: identical slice/element counts; PreTrans aligns Broadcast slots for Transpose.
            let flat = unsafe {
                input.reshape::<
                        Chips,
                        Cluster,
                        PreTrans<SrcSlice, SrcElem, DstSlice, DstElem, D>,
                        FlatElem<SrcElem>,
                    >()
            };
            whole(tu, flat, config)
        } else {
            // SAFETY: identical slice count and flat element count; slice routing preserves Elem.
            let flat = unsafe {
                input.reshape::<Chips, Cluster, Aligned<SrcSlice, DstSlice>, FlatElem<SrcElem>>()
            };
            whole(tu, flat, config)
        };
        // SAFETY: SrcElem == DstElem and FlatElem<DstElem>::SIZE == DstElem::SIZE.
        return unsafe { out.reshape::<Chips, Cluster, DstSlice, DstElem>() };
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
            return pass::<
                _,
                _,
                _,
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
                _,
                _,
            >(tu, input, layout.config);
        }
        return whole(tu, input, config);
    }
    // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
    let view = unsafe { input.reshape::<Chips, Cluster, Aligned<SrcSlice, DstSlice>, SrcElem>() };
    whole(tu, view, config)
}

/// A pass along `config` that reads and writes elements in their own order.
fn whole<const T: Tu, D: MaterializableScalar, X: M, C: M, From: M, Source: M, To: M, E: M>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, D, X, C, From, Source>,
    config: SwitchConfig,
) -> DmTensor<D, X, C, To, E> {
    pass::<_, _, _, _, _, _, PktTime<D, Source>, PktTime<D, E>, _, _>(tu, input, config)
}

/// A pass along `config` that fetches in `Reads` packets and stores in `Writes`.
fn pass<
    const T: Tu,
    D: MaterializableScalar,
    X: M,
    C: M,
    From: M,
    Source: M,
    Reads: M,
    Writes: M,
    To: M,
    E: M,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, D, X, C, From, Source>,
    config: SwitchConfig,
) -> DmTensor<D, X, C, To, E> {
    tu.begin(input)
        .fetch::<Reads, PktElem<D, Source>>()
        .switch::<To, Writes>(config)
        .collect::<Writes, PktElem<D, E>>()
        .commit_trim::<PktElem<D, E>>()
        .commit()
}
