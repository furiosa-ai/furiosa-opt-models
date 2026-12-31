//! Stage functions around an intra-slice reduction, with optional inter-slice reduction after.

use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, InterSliceReduce, IntraSliceReduce, IntraSliceStage, Tag,
};
use furiosa_opt_std::prelude::*;

use super::Reduce;
use super::intra::Within;
use crate::primitives::hardware::ve::{Eight, Four, Stages};

impl<const BY: ReduceOp, const T: Tu, Dst, Over, As: VeScalar, F, G>
    Reduce<BY, Dst, Over, T, (TagMode<As>, F, G)>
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
    X,
    C,
    S,
    Time,
    Lanes,
    As,
    Axis,
    O,
    Mid,
    Rows,
    Packet,
    Kept,
    D,
    Out,
    F,
    G,
    First,
    Last,
    Part,
    Few,
    Stashed,
> Stages<T, X, C, S, Time, Lanes, S, Rows, Packet, Out, ()>
    for Reduce<BY, Dst, Within<Axis, O, Mid, Rows, Packet, Kept, false>, T, (TagMode<As>, F, G)>
where
    X: M,
    C: M,
    S: M,
    Time: M,
    Lanes: M,
    As: VeScalar,
    Axis: AxisName,
    Mid: M,
    Rows: M,
    Packet: M,
    D: VeScalar,
    Out: VeScalar,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Lanes, As>,
    ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
    G: for<'l> Fn(
        Four<'l, T, IntraSliceReduce, X, C, S, Mid, m![{ Packet } % 4], D, Stashed>,
    ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Out, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Part: M,
    Few: M,
    Stashed: StashState,
{
    type As = As;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Lanes>,
        (): (),
    ) -> VectorFinalTensor<'l, T, Out, X, C, S, Rows, Packet> {
        let (tags, f, g) = self.0;
        let rows = f(stream.vector_intra_slice_tag(tags)).reduce::<BY, Axis, _, _>();
        g(rows).vector_final()
    }
}

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    X,
    C,
    S,
    To,
    Time,
    Lanes,
    As,
    Axis,
    O,
    Mid,
    Rows,
    Packet,
    Kept,
    D,
    Out,
    F,
    G,
    First,
    Last,
    Part,
    Few,
    Stashed,
> Stages<T, X, C, S, Time, Lanes, To, Rows, Packet, Out, ()>
    for Reduce<BY, Dst, Within<Axis, O, Mid, Rows, Packet, Kept, true>, T, (TagMode<As>, F, G)>
where
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Lanes: M,
    As: VeScalar,
    Axis: AxisName,
    Mid: M,
    Rows: M,
    Packet: M,
    D: VeScalar,
    Out: VeScalar,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Lanes, As>,
    ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
    G: for<'l> Fn(
        Four<'l, T, IntraSliceReduce, X, C, S, Mid, m![{ Packet } % 4], D, Stashed>,
    ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Out, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    Part: M,
    Few: M,
    Stashed: StashState,
{
    type As = As;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Lanes>,
        (): (),
    ) -> VectorFinalTensor<'l, T, Out, X, C, To, Rows, Packet> {
        let (tags, f, g) = self.0;
        let rows = f(stream.vector_intra_slice_tag(tags)).reduce::<BY, Axis, _, _>();
        g(rows).reduce_slices::<BY, To, Rows>().vector_final()
    }
}

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    X,
    C,
    S,
    Time,
    Lanes,
    Axis,
    O,
    Mid,
    Rows,
    Packet,
    Kept,
    D,
    Out,
    F,
    G,
    First,
    Last,
    Part,
    Few,
    Stashed,
> Stages<T, X, C, S, Time, Lanes, S, Rows, Packet, Out, ()>
    for Reduce<BY, Dst, Within<Axis, O, Mid, Rows, Packet, Kept, false>, T, ((), F, G)>
where
    X: M,
    C: M,
    S: M,
    Time: M,
    Lanes: M,
    Axis: AxisName,
    Mid: M,
    Rows: M,
    Packet: M,
    D: VeScalar,
    Out: VeScalar,
    F: for<'l> Fn(
        VectorInitTensor<'l, T, f32, X, C, S, Time, Lanes>,
    ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
    G: for<'l> Fn(
        Four<'l, T, IntraSliceReduce, X, C, S, Mid, m![{ Packet } % 4], D, Stashed>,
    ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Out, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Part: M,
    Few: M,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Lanes>,
        (): (),
    ) -> VectorFinalTensor<'l, T, Out, X, C, S, Rows, Packet> {
        let ((), f, g) = self.0;
        let rows = f(stream).reduce::<BY, Axis, _, _>();
        g(rows).vector_final()
    }
}
