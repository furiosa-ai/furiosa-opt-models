//! The values of an axis combined under a [`ReduceOp`], in one vector-engine pass.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Command;
use crate::tensor::layout::{Cells, SizeOf, has_copies};
pub(crate) use dealt::Dealt;
pub(crate) use intra::Within;
pub use intra::{Along, Down};
pub use slices::Slices;

mod around;
mod both;
mod dealt;
mod intra;
mod slices;

/// A pass of `UNIT` that combines an axis under `BY` and ends in `Dst`, and the functions that it
/// computes before and after.
///
/// `Over` is what the reduction removes, and the order that it reads:
///
/// - [`Along`]: an axis of a slice, the lanes of a packet too;
/// - [`Down`]: an axis of a slice, in every lane by itself;
/// - [`Slices`]: the slices that `Dst` does not tell apart, and then an axis, if an [`Along`] follows.
///
/// `F` is what opens the stream, then the functions before and after: `(opening, f, g)` within a
/// slice. Over slices it is `(f, g, span)`, where `()` maps nothing, or spans every slice.
pub struct Reduce<const BY: ReduceOp, Dst, Over, const UNIT: Tu = { Tu::Main }, F = ()>(
    F,
    PhantomData<fn() -> (Dst, Over)>,
);

/// A source alone makes a tensor of its own.
impl<'a, const BY: ReduceOp, const T: Tu, In, Out, X, C, S, To, Source, Elem, Over, F>
    Command<DmTensorView<'a, In, X, C, S, Source>>
    for Reduce<BY, DmTensor<Out, X, C, To, Elem>, Over, T, F>
where
    Self: Command<(DmTensorView<'a, In, X, C, S, Source>, ())>,
    In: Scalar,
    Out: Scalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
{
    type Output = <Self as Command<(DmTensorView<'a, In, X, C, S, Source>, ())>>::Output;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        self.execute(device, (source, ()))
    }
}

/// The slices a reduction over `Width` in `Part` chunks reduces across.
pub(crate) trait SliceReduce<Width: AxisName, Part: Count>: Cells {
    /// `Self` with the feature slices replaced by copies of their reduced value.
    type Reduced: Cells;
    /// Refuses slices that hold copies of a row, which a reduction would add too: pad them instead.
    const NO_COPIES: ();
}

impl<Width: AxisName, Part: Count + 'static> SliceReduce<Width, Part>
    for Stride<Symbol<Width>, Part>
{
    type Reduced = Resize<Broadcast<256>, Symbol<SizeOf<Self>>>;
    const NO_COPIES: () = ();
}

impl<Width: AxisName, Part: Count + 'static, Padded: Count + 'static> SliceReduce<Width, Part>
    for Padding<Stride<Symbol<Width>, Part>, Padded>
{
    type Reduced = Resize<Broadcast<256>, Symbol<SizeOf<Self>>>;
    const NO_COPIES: () = ();
}

impl<Width: AxisName, Part: Count, Outer: Cells, Inner: SliceReduce<Width, Part>>
    SliceReduce<Width, Part> for Pair<Outer, Inner>
{
    type Reduced = Pair<Outer, Inner::Reduced>;
    const NO_COPIES: () = {
        assert!(
            !has_copies(Outer::CONST),
            "a slice reduction adds the copies of a row"
        );
        Inner::NO_COPIES
    };
}

/// A function of every value of an axis, combined under `BY`, in the pass that `pass` names.
///
/// `reduce(device, Reduce::<{ ReduceOp::Sum }, Dst, Along<Width, Order, Row>>::on(|x| x.fours(),
/// |x| x.pad()), source.view())`
///
/// `args` is the source, then the part of a tensor that takes the result, if it is not a tensor of
/// its own.
pub fn reduce<const BY: ReduceOp, Dst, Over, const UNIT: Tu, F, Args>(
    device: &mut Device,
    pass: Reduce<BY, Dst, Over, UNIT, F>,
    args: Args,
) -> <Reduce<BY, Dst, Over, UNIT, F> as Command<Args>>::Output
where
    Reduce<BY, Dst, Over, UNIT, F>: Command<Args>,
{
    pass.execute(device, args)
}
