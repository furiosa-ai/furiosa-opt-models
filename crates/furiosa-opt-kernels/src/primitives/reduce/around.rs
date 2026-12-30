//! Stage functions around an intra-slice reduction, with optional inter-slice reduction after.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, InterSliceReduce, IntraSliceReduce, IntraSliceStage, Tag,
};
use furiosa_opt_std::prelude::*;

use super::intra::{Everywhere, Left, Within};
use super::{Monoid, Reduce};
use crate::primitives::hardware::ve::{
    Eight, Fetched, Four, Reduced, Stages, Tags, Value, tagging,
};

/// The stage functions of a reduction over `Over`, with the tags of its source: `f` before the
/// reduction and `g` after it. Under `()`, `f` tags its stream itself.
#[derive(Clone, Copy, Debug)]
pub struct Around<const BY: Monoid, Over, Opening, F, G> {
    opening: Opening,
    f: F,
    g: G,
    over: PhantomData<fn() -> Over>,
}

impl<const BY: Monoid, Over, Opening, F, G> Around<BY, Over, Opening, F, G> {
    pub(super) const fn new(opening: Opening, f: F, g: G) -> Self {
        Self {
            opening,
            f,
            g,
            over: PhantomData,
        }
    }
}

impl<const BY: Monoid, const T: Tu, Dst, Over, As: VeScalar, F, G>
    Reduce<BY, Dst, Over, T, Around<BY, Over, Tags<As>, F, G>>
{
    /// Each value under the tag of the four `comparisons` it passes, for guarded operands.
    pub fn tagged(mut self, comparisons: [Cmp<As>; 4]) -> Self {
        self.0.opening = Some(comparisons);
        self
    }
}

impl<
    const BY: Monoid,
    const T: Tu,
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
    for Around<BY, Within<Axis, O, Mid, Rows, Packet, Kept, ()>, Tags<As>, F, G>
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
    D: Reduced,
    Out: VeScalar,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Lanes, As>,
    ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
    G: for<'l> Fn(
        Left<'l, T, X, C, S, Mid, Packet, D, Stashed>,
    ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Out, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Part: M,
    Few: M,
    Stashed: StashState,
{
    type As = As;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Lanes>,
        (): (),
    ) -> VectorFinalTensor<'l, T, Out, X, C, S, Rows, Packet> {
        let rows = (self.f)(Value(stream.vector_intra_slice_tag(tagging(self.opening))))
            .reduce::<BY, Axis, _, _>();
        (self.g)(rows).0.vector_final()
    }
}

impl<
    const BY: Monoid,
    const T: Tu,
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
    for Around<BY, Within<Axis, O, Mid, Rows, Packet, Kept, Everywhere>, Tags<As>, F, G>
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
    D: Reduced,
    Out: Reduced,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Lanes, As>,
    ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
    G: for<'l> Fn(
        Left<'l, T, X, C, S, Mid, Packet, D, Stashed>,
    ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Out, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    Part: M,
    Few: M,
    Stashed: StashState,
{
    type As = As;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Lanes>,
        (): (),
    ) -> VectorFinalTensor<'l, T, Out, X, C, To, Rows, Packet> {
        let rows = (self.f)(Value(stream.vector_intra_slice_tag(tagging(self.opening))))
            .reduce::<BY, Axis, _, _>();
        (self.g)(rows)
            .reduce_slices::<BY, To, Rows>()
            .0
            .vector_final()
    }
}

impl<
    const BY: Monoid,
    const T: Tu,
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
    for Around<BY, Within<Axis, O, Mid, Rows, Packet, Kept, ()>, (), F, G>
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
    D: Reduced,
    Out: VeScalar,
    F: for<'l> Fn(
        Fetched<'l, T, X, C, S, Time, Lanes>,
    ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
    G: for<'l> Fn(
        Left<'l, T, X, C, S, Mid, Packet, D, Stashed>,
    ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Out, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Part: M,
    Few: M,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Lanes>,
        (): (),
    ) -> VectorFinalTensor<'l, T, Out, X, C, S, Rows, Packet> {
        let rows = (self.f)(Value(stream)).reduce::<BY, Axis, _, _>();
        (self.g)(rows).0.vector_final()
    }
}
