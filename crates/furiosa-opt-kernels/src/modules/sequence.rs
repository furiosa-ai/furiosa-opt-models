//! Token sequences and feature columns joined and split.

use crate::Module;
use crate::functional::shape::Sum;
use crate::tensor::memory::Rows;
use furiosa_opt_std::prelude::*;

/// Token rows of two sequences in one, the first before the second.
#[derive(Clone, Copy, DeviceSend)]
pub struct Concat;

impl<W: AxisName, A: AxisName, B: AxisName> Module<(&Rows<f32, A, W>, &Rows<f32, B, W>)>
    for Concat
{
    type Output = Rows<f32, Sum<A, B>, W>;

    fn forward(&self, _: &mut Device, _: (&Rows<f32, A, W>, &Rows<f32, B, W>)) -> Self::Output {
        todo!("NPU concatenation of contiguous token rows, first input before second")
    }
}
