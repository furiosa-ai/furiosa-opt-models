//! Tensors under other axes: reshaped, split into columns, or renamed where they hold copies.

use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, prelude::*, view};
use std::marker::PhantomData;

pub mod packed;

/// What holds the elements of `Out` under other axes: [`reshape`].
pub trait Reshape<Out> {
    fn execute(self, device: &mut Device) -> Out;
}

/// Rows of several tensors and where they go in one: [`cat`].
pub trait Cat {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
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
impl<D, SX, SC, SS, SE, DX, DC, DS, DE> Reshape<DmTensor<D, DX, DC, DS, DE>>
    for DmTensor<D, SX, SC, SS, SE>
where
    D: Scalar,
    SX: M,
    SC: M,
    SS: Cells,
    SE: Cells,
    DX: M,
    DC: M,
    DS: Cells,
    DE: Cells,
{
    #[inline(always)]
    fn execute(self, _: &mut Device) -> DmTensor<D, DX, DC, DS, DE> {
        let input = self;
        view::relabel(input)
    }
}

/// The same HBM cells under other axis names.
impl<D: Scalar, Chips: M, Input: Cells, Output: Cells> Reshape<HbmTensor<D, Chips, Output>>
    for HbmTensor<D, Chips, Input>
{
    #[inline(always)]
    fn execute(self, _: &mut Device) -> HbmTensor<D, Chips, Output> {
        let input = self;
        view::relabel(input)
    }
}

/// A copy of `input` under other axis names.
impl<D: MaterializableScalar, Chip: M, Input: Cells, Output: Cells>
    Reshape<HbmTensor<D, Chip, Output>> for &HbmTensor<D, Chip, Input>
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> HbmTensor<D, Chip, Output> {
        let input = self;
        let mut output = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<HbmTensorView<_, Chip, Output>, _>(input.view()),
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
    args.execute(device)
}

/// The rows of several tensors, one after another.
#[inline(always)]
pub fn cat<A: Cat>(device: &mut Device, args: A) -> A::Output {
    args.execute(device)
}
