//! [`AllGather`]: the parts of several chips, joined on every one of them in one DMA command.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Contramap;
use super::dma::copy;
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;
use crate::primitives::hardware::layout::{ConstMapping, SizeOf};

type EveryChip<Chips> = Resize<Broadcast<8>, Symbol<SizeOf<Chips>>>;
type Joined<X, C, S, E, H> = m![
    { H } / ({ Symbol<JoinDim<{ JoinPart::Tail }, X, C, S, E, H>> }),
    { X },
    ({ Symbol<JoinDim<{ JoinPart::Axis }, X, C, S, E, H>> })
        % ({ Symbol<JoinDim<{ JoinPart::Half }, X, C, S, E, H>> }),
    { H } % ({ Symbol<JoinDim<{ JoinPart::Inner }, X, C, S, E, H>> })
];

type OuterJoined<X, C, S, E, H> = m![
    { X },
    ({ Symbol<JoinDim<{ JoinPart::OuterAxis }, X, C, S, E, H>> })
        % ({ Symbol<JoinDim<{ JoinPart::OuterHalf }, X, C, S, E, H>> })
        / ({ Symbol<JoinDim<{ JoinPart::OuterChunk }, X, C, S, E, H>> }),
    { H } % ({ Symbol<JoinDim<{ JoinPart::OuterRest }, X, C, S, E, H>> })
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
enum JoinPart {
    Axis,
    Half,
    Inner,
    OuterAxis,
    OuterChunk,
    OuterHalf,
    OuterRest,
    Tail,
}

#[derive(Clone, Debug)]
struct JoinDim<const PART: JoinPart, X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

impl<
    const PART: JoinPart,
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for JoinDim<PART, X, C, S, E, H>
{
    const NAME: Ident = match PART {
        JoinPart::Axis => resolve_join::<X, C, S, E, H>().0,
        JoinPart::Half => Ident::new("JoinHalf"),
        JoinPart::Inner => Ident::new("JoinInner"),
        JoinPart::Tail => Ident::new("JoinTail"),
        JoinPart::OuterAxis => resolve_outer::<X, C, S, E, H>().0,
        JoinPart::OuterHalf => Ident::new("OuterHalf"),
        JoinPart::OuterChunk => Ident::new("OuterChunk"),
        JoinPart::OuterRest => Ident::new("OuterRest"),
    };
    const SIZE: usize = match PART {
        JoinPart::Axis => resolve_join::<X, C, S, E, H>().1,
        JoinPart::Half => resolve_join::<X, C, S, E, H>().2,
        JoinPart::Inner => resolve_join::<X, C, S, E, H>().3,
        JoinPart::Tail => {
            let (_, _, half, inner) = resolve_join::<X, C, S, E, H>();
            X::SIZE * half * inner
        }
        JoinPart::OuterAxis => resolve_outer::<X, C, S, E, H>().1,
        JoinPart::OuterHalf => resolve_outer::<X, C, S, E, H>().2,
        JoinPart::OuterChunk => resolve_outer::<X, C, S, E, H>().3,
        JoinPart::OuterRest => resolve_outer::<X, C, S, E, H>().4,
    };
}

/// Every chip takes the parts that all of them hold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AllGather;

impl<D, SrcChips, Cluster, Slice, Elem, DstChips, HbmElem>
    Command<&DmTensor<D, SrcChips, Cluster, Slice, Elem>>
    for Contramap<HbmTensor<D, DstChips, HbmElem>, { Transport::Tdma }, AllGather>
where
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    DstChips: ConstMapping,
    HbmElem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, DstChips, HbmElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
                "AllGather chip count must match destination width"
            );
        }
        let mut dst = HbmTensor::new();
        if const { HbmElem::MAP.contains_map(SrcChips::MAP) } {
            input.view().to_hbm_view(
                &mut device.tdma,
                every_chip::<_, SrcChips, _, _, HbmElem>(&mut dst),
            );
        } else if const { joins_outer::<SrcChips, Cluster, Slice, Elem, HbmElem>() } {
            input.view().to_hbm_view(
                &mut device.tdma,
                every_chip::<_, SrcChips, _, _, OuterJoined<SrcChips, Cluster, Slice, Elem, HbmElem>>(
                    &mut dst,
                ),
            );
        } else {
            check_join::<SrcChips, Cluster, Slice, Elem, HbmElem>();
            input.view().to_hbm_view(
                &mut device.tdma,
                every_chip::<_, SrcChips, _, _, Joined<SrcChips, Cluster, Slice, Elem, HbmElem>>(
                    &mut dst,
                ),
            );
        }
        dst
    }
}

impl<'a, D, SrcChips, SrcElem, DstChips, HbmElem, const BY: Transport>
    Command<HbmTensorView<'a, D, SrcChips, SrcElem>>
    for Contramap<HbmTensor<D, DstChips, HbmElem>, BY, AllGather>
where
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    SrcElem: ConstMapping + 'static,
    DstChips: ConstMapping,
    HbmElem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, DstChips, HbmElem>;

    fn execute(
        self,
        device: &mut Device,
        input: HbmTensorView<'a, D, SrcChips, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
                "AllGather chip count must match destination width"
            );
        }
        let mut dst = HbmTensor::new();
        if const { HbmElem::MAP.contains_map(SrcChips::MAP) } {
            copy::<BY, _, _, _, _, _, _, _>(
                device,
                input,
                every_chip::<_, SrcChips, _, _, HbmElem>(&mut dst),
            );
        } else {
            check_join::<SrcChips, Broadcast<1>, Broadcast<1>, SrcElem, HbmElem>();
            copy::<BY, _, _, _, _, _, _, _>(
                device,
                input,
                every_chip::<
                    _,
                    SrcChips,
                    _,
                    _,
                    Joined<SrcChips, Broadcast<1>, Broadcast<1>, SrcElem, HbmElem>,
                >(&mut dst),
            );
        }
        dst
    }
}

fn every_chip<
    D: MaterializableScalar,
    SrcChips: M + 'static,
    DstChips: M,
    DstElem: M,
    ViewElem: M,
>(
    dst: &mut HbmTensor<D, DstChips, DstElem>,
) -> HbmTensorViewMut<'_, D, EveryChip<SrcChips>, ViewElem> {
    // SAFETY: every destination chip receives all source chips' parts.
    unsafe { dst.view_mut().reshape::<EveryChip<SrcChips>, ViewElem>() }
}

fn check_join<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
>() {
    const {
        let tail = JoinDim::<{ JoinPart::Tail }, X, C, S, E, H>::SIZE;
        assert!(
            tail > 0
                && H::SIZE.is_multiple_of(tail)
                && JoinDim::<{ JoinPart::Half }, X, C, S, E, H>::SIZE > 0,
            "AllGather [Outer, SrcChips, Half, Inner] -> Full join must preserve HBM element volume"
        );
    }
}

const fn resolve_join<
    SrcChips: ConstMapping + 'static,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    HbmElem: ConstMapping,
>() -> (Ident, usize, usize, usize) {
    if HbmElem::MAP.contains_map(SrcChips::MAP) {
        return (Ident::new("Half"), 1, 1, 1);
    }
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.join_axis(HbmElem::MAP, SrcChips::SIZE) {
        Some(found) => found,
        None => (Ident::new("Half"), 1, 1, 1),
    }
}

const fn joins_outer<
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    H: ConstMapping,
>() -> bool {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    all.split_outer_join(H::MAP, X::SIZE).is_some()
}

const fn resolve_outer<
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    H: ConstMapping,
>() -> (Ident, usize, usize, usize, usize) {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.split_outer_join(H::MAP, X::SIZE) {
        Some(found) => found,
        None => (Ident::new("SplitOuter"), 1, 1, 1, H::SIZE / X::SIZE),
    }
}
