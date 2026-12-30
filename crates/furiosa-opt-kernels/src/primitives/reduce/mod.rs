//! The values of an axis combined under a [`ReduceOp`], in one vector-engine pass.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::layout::SizeOf;
use crate::primitives::hardware::layout::has_copies;
pub(crate) use intra::Everywhere;
pub use intra::{Along, Down};
pub use slices::{Across, Slices};

mod around;
mod intra;
mod slices;

/// A number known at run time: every aligned run of `2^n` slices combines, and all of its slices
/// hold the result.
#[derive(Clone, Copy, Debug)]
pub struct Span(pub usize);

/// A pass of `UNIT` that combines an axis under `BY` and ends in `Dst`, and the functions that it
/// computes before and after.
///
/// `Over` is what the reduction removes, and the order that it reads:
///
/// - [`Along`]: an axis of a slice, the lanes of a packet too;
/// - [`Down`]: an axis of a slice, in every lane by itself;
/// - [`Across`]: an axis whose rows go to a slice each;
/// - [`Slices`]: the slices that `Dst` does not tell apart.
pub struct Reduce<const BY: ReduceOp, Dst, Over, const UNIT: Tu = { Tu::Main }, F = ()>(
    F,
    PhantomData<fn() -> (Dst, Over)>,
);

impl<const BY: ReduceOp, Dst, Over, const UNIT: Tu, F: Clone> Clone
    for Reduce<BY, Dst, Over, UNIT, F>
{
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<const BY: ReduceOp, Dst, Over, const UNIT: Tu, F: Copy> Copy
    for Reduce<BY, Dst, Over, UNIT, F>
{
}

/// The slices a reduction over `Width` in `Part` chunks reduces across.
pub(crate) trait SliceReduce<Width: AxisName, Part: Count>: M {
    /// `Self` with the feature slices replaced by copies of their reduced value.
    type Reduced: M;
    /// Refuses slices that hold copies of a row, which a reduction would add too: pad them instead.
    const NO_COPIES: ();
}

type Copies<S> = Resize<Broadcast<256>, Symbol<SizeOf<S>>>;

impl<Width: AxisName, Part: Count + 'static> SliceReduce<Width, Part>
    for Stride<Symbol<Width>, Part>
{
    type Reduced = Copies<Self>;
    const NO_COPIES: () = ();
}

impl<Width: AxisName, Part: Count + 'static, Padded: Count + 'static> SliceReduce<Width, Part>
    for Padding<Stride<Symbol<Width>, Part>, Padded>
{
    type Reduced = Copies<Self>;
    const NO_COPIES: () = ();
}

impl<Width: AxisName, Part: Count, Outer: M + 'static, Inner: SliceReduce<Width, Part>>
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
/// `reduce(device, Reduce::<{ ReduceOp::Sum }, Dst, Along<Width, Order, Row>>::on(|x| x.narrow(),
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
