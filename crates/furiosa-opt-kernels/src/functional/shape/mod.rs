//! Tensors under other axes: reshaped, split into columns, or renamed where they hold copies.

use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, prelude::*, view};
use std::marker::PhantomData;

pub mod packed;

/// What holds the elements of `Out` under other axes: [`reshape`].
pub trait Reshape<Out> {
    fn forward(self, device: &mut Device) -> Out;
}

/// Rows of several tensors and where they go in one: [`cat`].
pub trait Cat {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// An axis of `A` then `B`.
#[derive(Clone, Debug)]
pub struct Sum<A, B>(PhantomData<(A, B)>);

impl<A: AxisName, B: AxisName> AxisName for Sum<A, B> {
    const NAME: Ident = Ident::new("Sum");
    const SIZE: usize = A::SIZE + B::SIZE;
}

/// How many `T`-row tiles `R` rows hold.
#[derive(Clone, Debug)]
pub struct Tiles<R, T>(PhantomData<(R, T)>);

impl<R: AxisName, T: AxisName> AxisName for Tiles<R, T> {
    const NAME: Ident = Ident::new("Tiles");
    const SIZE: usize = R::SIZE / T::SIZE;
}

/// `N` consecutive rows, as one copy moves them.
#[derive(Clone, Debug)]
pub struct Run<const N: usize>;

impl<const N: usize> AxisName for Run<N> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = N;
}

/// The same data-memory cells under other axis names.
impl<D, SP, SC, SS, SE, DP, DC, DS, DE> Reshape<DmTensor<D, DP, DC, DS, DE>>
    for DmTensor<D, SP, SC, SS, SE>
where
    D: Scalar,
    SP: M,
    SC: M,
    SS: Cells,
    SE: Cells,
    DP: M,
    DC: M,
    DS: Cells,
    DE: Cells,
{
    #[inline(always)]
    fn forward(self, _: &mut Device) -> DmTensor<D, DP, DC, DS, DE> {
        let input = self;
        view::relabel(input)
    }
}

/// The same HBM cells under other axis names.
impl<D: Scalar, P: M, Input: Cells, Output: Cells> Reshape<HbmTensor<D, P, Output>>
    for HbmTensor<D, P, Input>
{
    #[inline(always)]
    fn forward(self, _: &mut Device) -> HbmTensor<D, P, Output> {
        let input = self;
        view::relabel(input)
    }
}

/// A copy of `input` under other axis names.
impl<D: MaterializableScalar, P: M, Input: Cells, Output: Cells> Reshape<HbmTensor<D, P, Output>>
    for &HbmTensor<D, P, Input>
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<D, P, Output> {
        let input = self;
        let mut output = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<HbmTensorView<_, P, Output>, _>(input.view()),
                output.view_mut(),
            ),
        );
        output
    }
}

/// The elements of a tensor under the axes of `Out`: its own cells where it is given away, a copy
/// where it is lent.
#[inline(always)]
pub fn reshape<Out, A: Reshape<Out>>(device: &mut Device, args: A) -> Out {
    args.forward(device)
}

/// The rows of several tensors, one after another.
#[inline(always)]
pub fn cat<A: Cat>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}
