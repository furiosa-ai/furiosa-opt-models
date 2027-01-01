//! [`AllGather`]: the parts of several chips, joined on every one of them in one DMA command.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;
use crate::tensor::layout::{SizeOf, join_axis, split_join};
pub(crate) use pairwise::AllToAll;

mod pairwise;

type Joined<X, C, S, E, H> = m![
    { H } / ({ Symbol<JoinDim<{ JoinPart::Tail }, X, C, S, E, H>> }),
    { X },
    ({ Symbol<JoinDim<{ JoinPart::Axis }, X, C, S, E, H>> })
        % ({ Symbol<JoinDim<{ JoinPart::Half }, X, C, S, E, H>> }),
    { H } % ({ Symbol<JoinDim<{ JoinPart::Inner }, X, C, S, E, H>> })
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
        JoinPart::Axis => Self::joined().0,
        JoinPart::Half => Ident::new("JoinHalf"),
        JoinPart::Inner => Ident::new("JoinInner"),
        JoinPart::Tail => Ident::new("JoinTail"),
        JoinPart::OuterAxis => Self::split().0,
        JoinPart::OuterHalf => Ident::new("OuterHalf"),
        JoinPart::OuterChunk => Ident::new("OuterChunk"),
        JoinPart::OuterRest => Ident::new("OuterRest"),
    };
    const SIZE: usize = match PART {
        JoinPart::Axis => Self::joined().1,
        JoinPart::Half => Self::joined().2,
        JoinPart::Inner => Self::joined().3,
        JoinPart::Tail => {
            let (_, _, half, inner) = Self::joined();
            X::SIZE * half * inner
        }
        JoinPart::OuterAxis => Self::split().1,
        JoinPart::OuterHalf => Self::split().2,
        JoinPart::OuterChunk => Self::split().3,
        JoinPart::OuterRest => Self::split().4,
    };
}

impl<
    const PART: JoinPart,
    X: M + 'static,
    C: M + 'static,
    S: M + 'static,
    E: M + 'static,
    H: M + 'static,
> JoinDim<PART, X, C, S, E, H>
{
    /// The axis of `H` that the chips' parts lie along, its size, half and what lies inside.
    const fn joined() -> (Ident, usize, usize, usize) {
        if H::CONST.contains_map(X::CONST) {
            return (Ident::new("Half"), 1, 1, 1);
        }
        let all = E::CONST.concat(S::CONST).concat(C::CONST);
        match join_axis(all, H::CONST, X::SIZE) {
            Some(found) => found,
            None => (Ident::new("Half"), 1, 1, 1),
        }
    }

    /// As [`joined`](Self::joined), for an axis that the parts split outermost, and the rest of `H`.
    const fn split() -> (Ident, usize, usize, usize, usize) {
        let all = E::CONST.concat(S::CONST).concat(C::CONST);
        match split_join(all, H::CONST, X::SIZE) {
            Some(found) => found,
            None => (Ident::new("SplitOuter"), 1, 1, 1, H::SIZE / X::SIZE),
        }
    }
}

/// Every chip takes the parts that all of them hold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AllGather;

impl AllGather {
    /// `dst` as each of the chips `SrcChips` writes it, for all of them.
    fn every_chip<
        D: MaterializableScalar,
        SrcChips: M + 'static,
        DstChips: M,
        DstElem: M,
        ViewElem: M,
    >(
        dst: &mut HbmTensor<D, DstChips, DstElem>,
    ) -> HbmTensorViewMut<'_, D, Resize<Broadcast<8>, Symbol<SizeOf<SrcChips>>>, ViewElem> {
        // SAFETY: every destination chip receives all source chips' parts.
        unsafe { dst.view_mut().reshape() }
    }

    /// Refuses parts that do not fill `H`.
    fn check<X: M + 'static, C: M + 'static, S: M + 'static, E: M + 'static, H: M + 'static>() {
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
}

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
                AllGather::every_chip::<_, SrcChips, _, _, HbmElem>(&mut dst),
            );
        } else if const {
            let all = Elem::CONST.concat(Slice::CONST).concat(Cluster::CONST);
            split_join(all, HbmElem::CONST, SrcChips::SIZE).is_some()
        } {
            input.view().to_hbm_view(
                &mut device.tdma,
                AllGather::every_chip::<_, SrcChips, _, _, m![
                    { SrcChips },
                    ({ Symbol<JoinDim<{ JoinPart::OuterAxis }, SrcChips, Cluster, Slice, Elem, HbmElem>> }) % ({ Symbol<JoinDim<{ JoinPart::OuterHalf }, SrcChips, Cluster, Slice, Elem, HbmElem>> }) / ({ Symbol<JoinDim<{ JoinPart::OuterChunk }, SrcChips, Cluster, Slice, Elem, HbmElem>> }),
                    { HbmElem } % ({ Symbol<JoinDim<{ JoinPart::OuterRest }, SrcChips, Cluster, Slice, Elem, HbmElem>> })
                ]>(
                    &mut dst,
                ),
            );
        } else {
            AllGather::check::<SrcChips, Cluster, Slice, Elem, HbmElem>();
            input.view().to_hbm_view(
                &mut device.tdma,
                AllGather::every_chip::<
                    _,
                    SrcChips,
                    _,
                    _,
                    Joined<SrcChips, Cluster, Slice, Elem, HbmElem>,
                >(&mut dst),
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
            Self::copy(
                device,
                input,
                AllGather::every_chip::<_, SrcChips, _, _, HbmElem>(&mut dst),
            );
        } else {
            AllGather::check::<SrcChips, Broadcast<1>, Broadcast<1>, SrcElem, HbmElem>();
            Self::copy(
                device,
                input,
                AllGather::every_chip::<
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
