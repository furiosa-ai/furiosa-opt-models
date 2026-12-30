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
    const {
        assert!(
            SX::SIZE == DX::SIZE
                && SC::SIZE == DC::SIZE
                && SS::SIZE == DS::SIZE
                && SE::SIZE == DE::SIZE,
            "DM Reshape must preserve chip, cluster, slice, and element counts"
        );
    }
    // SAFETY: chip, cluster, slice, and element sizes match; storage layout is unchanged.
    unsafe { input.reshape() }
}

/// The same HBM cells under other axis names.
pub fn reshape_owned<D: Scalar, Chips: M, Input: M, Output: M>(
    _: &mut Device,
    input: HbmTensor<D, Chips, Input>,
) -> HbmTensor<D, Chips, Output> {
    // SAFETY: only contiguous element coordinates change; reshape checks the size.
    unsafe { input.reshape() }
}

/// A copy of `input` under other axis names.
pub fn reshape<D: MaterializableScalar, Chip: M, Input: M, Output: M>(
    device: &mut Device,
    input: &HbmTensor<D, Chip, Input>,
) -> HbmTensor<D, Chip, Output> {
    let mut output = HbmTensor::new();
    // SAFETY: contiguous coordinates change without changing size or chip placement.
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            unsafe { input.view().reshape::<Chip, Output>() },
            output.view_mut(),
        ),
    );
    output
}
