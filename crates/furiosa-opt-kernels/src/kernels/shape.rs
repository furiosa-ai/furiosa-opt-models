//! Tensors under other axes: reshaped, split into columns, or renamed where they hold copies.

use crate::primitives::{Transport, contramap};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub mod packed;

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
pub fn reshape_on_chip<D, SX, SC, SS, SE, DX, DC, DS, DE>(
    _: &mut Device,
    input: DmTensor<D, SX, SC, SS, SE>,
) -> DmTensor<D, DX, DC, DS, DE>
where
    D: Scalar,
    SX: M,
    SC: M,
    SS: M,
    SE: M,
    DX: M,
    DC: M,
    DS: M,
    DE: M,
{
    input.relabel()
}

/// The same HBM cells under other axis names.
pub fn reshape_owned<D: Scalar, Chips: M, Input: M, Output: M>(
    _: &mut Device,
    input: HbmTensor<D, Chips, Input>,
) -> HbmTensor<D, Chips, Output> {
    input.relabel()
}

/// A copy of `input` under other axis names.
pub fn reshape<D: MaterializableScalar, Chip: M, Input: M, Output: M>(
    device: &mut Device,
    input: &HbmTensor<D, Chip, Input>,
) -> HbmTensor<D, Chip, Output> {
    let mut output = HbmTensor::new();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (input.view().relabel::<Chip, Output>(), output.view_mut()),
    );
    output
}
