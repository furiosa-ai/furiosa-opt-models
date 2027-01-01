//! Layers that read and write rows by index.

pub use gather::Gather;
pub use scatter::Scatter;
pub use store::Store;

use crate::Module;
use crate::functional::elementwise::mul;
use crate::primitives::{Transport, contramap};
use crate::tensor::layout::{Packets, Single};
use crate::tensor::prelude::*;
use std::marker::PhantomData;

mod gather;
mod scatter;
mod store;

/// Convert a row index to the exact, nonnegative I32 byte offset of a row shaped `S` with elements
/// `D`, laid out as `O`. The caller supplies indices whose product with the row size fits I32.
#[derive(DeviceSend)]
pub struct ByteOffset<D, S, O = m![Single]>(PhantomData<(D, S, O)>);

impl<D: Scalar, S: M, O> ByteOffset<D, S, O> {
    /// The bytes from one row to the next.
    const STRIDE: i32 = (S::SIZE * D::BITS / 8) as i32;
}

impl<D, S, O> Clone for ByteOffset<D, S, O> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D, S, O> Copy for ByteOffset<D, S, O> {}

impl<D, S, O> Default for ByteOffset<D, S, O> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<D: Scalar, S: M, O: M, Chips: M> Module<&HbmTensor<i32, Chips, m![1]>>
    for ByteOffset<D, S, O>
{
    type Output = HbmTensor<i32, Chips, O>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<i32, Chips, m![1]>) -> Self::Output {
        let offset = mul(&mut *device, (input, Self::STRIDE));
        contramap::<HbmTensor<i32, Chips, O>, { Transport::Tdma }, (), _>(device, &offset)
    }
}

impl<D: Scalar, S: M, O: M, Rows: AxisName, Chips: M> Module<&HbmTensor<i32, Chips, Packets<Rows>>>
    for ByteOffset<D, S, O>
{
    type Output = HbmTensor<i32, Chips, O>;

    fn forward(
        &self,
        device: &mut Device,
        ids: &HbmTensor<i32, Chips, Packets<Rows>>,
    ) -> Self::Output {
        let offsets = mul(&mut *device, (ids, Self::STRIDE));
        contramap::<HbmTensor<i32, Chips, O>, { Transport::Tdma }, (), _>(device, &offsets)
    }
}
