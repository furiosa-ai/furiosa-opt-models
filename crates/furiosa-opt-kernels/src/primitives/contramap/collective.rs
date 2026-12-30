//! [`AllGather`]: the parts of several chips, joined on every one of them in one DMA command.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Contramap;
use super::dma::copy;
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;
use crate::primitives::hardware::layout::{SizeOf, join_axis, split_outer_join};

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
    X: M + 'static,
    C: M + 'static,
    S: M + 'static,
    E: M + 'static,
    H: M + 'static,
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
    SrcChips: M + 'static,
    Cluster: M + 'static,
    Slice: M + 'static,
    Elem: M + 'static,
    DstChips: M + 'static,
    HbmElem: M + 'static,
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
        if const { HbmElem::CONST.contains_map(SrcChips::CONST) } {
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
    SrcChips: M + 'static,
    SrcElem: M + 'static,
    DstChips: M + 'static,
    HbmElem: M + 'static,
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
        if const { HbmElem::CONST.contains_map(SrcChips::CONST) } {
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

fn check_join<X: M + 'static, C: M + 'static, S: M + 'static, E: M + 'static, H: M + 'static>() {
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
    SrcChips: M + 'static,
    C: M + 'static,
    S: M + 'static,
    E: M + 'static,
    HbmElem: M + 'static,
>() -> (Ident, usize, usize, usize) {
    if HbmElem::CONST.contains_map(SrcChips::CONST) {
        return (Ident::new("Half"), 1, 1, 1);
    }
    let all = E::CONST.concat(S::CONST).concat(C::CONST);
    match join_axis(all, HbmElem::CONST, SrcChips::SIZE) {
        Some(found) => found,
        None => (Ident::new("Half"), 1, 1, 1),
    }
}

const fn joins_outer<
    X: M + 'static,
    C: M + 'static,
    S: M + 'static,
    E: M + 'static,
    H: M + 'static,
>() -> bool {
    let all = E::CONST.concat(S::CONST).concat(C::CONST);
    split_outer_join(all, H::CONST, X::SIZE).is_some()
}

const fn resolve_outer<
    X: M + 'static,
    C: M + 'static,
    S: M + 'static,
    E: M + 'static,
    H: M + 'static,
>() -> (Ident, usize, usize, usize, usize) {
    let all = E::CONST.concat(S::CONST).concat(C::CONST);
    match split_outer_join(all, H::CONST, X::SIZE) {
        Some(found) => found,
        None => (Ident::new("SplitOuter"), 1, 1, 1, H::SIZE / X::SIZE),
    }
}
