//! [`Slices`] of values under tags, and of packets whose rows go to a slice each.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, InterSliceReduce, IntraSliceStage, Standalone, Tag,
};
use furiosa_opt_std::prelude::*;

use super::Reduce;
use super::slices::Slices;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Eight, Lays, Order, Packets, Sink, Stages};

/// The axes of the packets that the destination's slices name go to a slice each, and `Rows`
/// packets of a slice are left.
pub(crate) struct Dealt<Rows>(PhantomData<fn() -> Rows>);

/// The slices' values under tags, mapped before they combine.
pub struct Before<As: VeScalar, F>(TagMode<As>, F);

impl<const BY: ReduceOp, const T: Tu, Dst, Time: M, Packet: M, Kept, Wide, Fetch, Rows>
    Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T>
{
    /// Combines `f` of the slices' values, `As` in the engine.
    pub const fn dealt<As: VeScalar, X: M, C: M, S: M, F, Stage, Stashed>(
        f: F,
    ) -> Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T, Before<As, F>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, As>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, As, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Reduce(Before(TagMode::Zero, f), PhantomData)
    }
}

impl<const BY: ReduceOp, const T: Tu, Dst, Over, As: VeScalar, F>
    Reduce<BY, Dst, Over, T, Before<As, F>>
{
    /// Each value under the tag of the four `comparisons` it passes, for guarded operands.
    pub fn tagged(mut self, comparisons: [Cmp<As>; 4]) -> Self {
        self.0.0 = TagMode::Comparison(comparisons);
        self
    }
}

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    Over,
    X,
    C,
    S,
    To,
    Time,
    Packet,
    Rows,
    F,
    Stage,
    Stashed,
    As,
> Stages<T, X, C, S, Time, Packet, To, Rows, Packet, As, ()>
    for Reduce<BY, Dst, Over, T, Before<As, F>>
where
    As: VeScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Packet: M,
    Rows: M,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Packet, As>,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, As, Stashed, Standalone>,
    Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    Stashed: StashState,
{
    type As = As;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, As, X, C, To, Rows, Packet> {
        (self.0.1)(stream.vector_intra_slice_tag(self.0.0))
            .reduce_slices::<BY, To, Rows>()
            .vector_final()
    }
}

impl<'a, const T: Tu, const BY: ReduceOp, K, R, As, In, Out, X, C, S, To, Source, Elem, O, Rows, F>
    Command<(DmTensorView<'a, In, X, C, S, Source>, K)>
    for Reduce<BY, DmTensor<Out, X, C, To, Elem>, Slices<O, Dealt<Rows>>, T, F>
where
    Self: Stages<T, X, C, S, O::Time, O::Packet, To, Rows, O::Packet, Out::Lane, (), As = As>,
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, To, Elem, Output = R>,
    As: VeScalar,
    In: MaterializableScalar,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    Rows: M,
    O: Order<
            In,
            (),
            T,
            Kept: Lays<Out, <O as Order<In, (), T>>::Packet>,
            Element: FetchCast<As>,
            Position: CanApplyFetchCast,
        >,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, In, X, C, S, Source>, K),
    ) -> R {
        let begun = device.tu::<T>().begin(source);
        self.run::<O, O::Kept, Elem, _, _, _, _, _>(begun, (), sink)
    }
}
