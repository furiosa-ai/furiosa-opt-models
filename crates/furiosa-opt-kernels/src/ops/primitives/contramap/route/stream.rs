//! The stream that carries rows through the switch.

use furiosa_opt_std::prelude::*;

use super::{
    AlignSlice,
    config::Route,
    permuted::{Extent, Part},
};
use crate::tensor::map::{ConstMapping, SizeOf};
use crate::tensor::mapping::Packet;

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
