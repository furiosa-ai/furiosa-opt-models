//! A projection by a weight stored in the row groups that its passes read.

use super::Linear;
use crate::Module;
use crate::functional::linear::grouped;
pub use crate::functional::linear::grouped::{Chunk, Grouped, Layout};
use crate::tensor::live::Live;
use crate::tensor::memory::Memory;
use core::borrow::Borrow;
use furiosa_opt_std::prelude::*;

impl<'x, 'o, In: AxisName, Out: AxisName, R: AxisName, Chips: M + 'static, X: Memory>
    Module<(
        &'x HbmTensor<bf16, Chips, m![R, In]>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, Grouped<In, Out, Chips, X>>
where
    X::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, Chips, m![R, In]>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) {
        grouped::linear(device, input, output, &self.affine.weight)
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M + 'static, X: Memory>
    Module<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Linear<In, Out, Chips, Grouped<In, Out, Chips, X>>
where
    X::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output));
        output
    }
}

impl<
    'x,
    'r,
    'o,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    B: AxisName,
    Chips: M + 'static,
    X: Memory,
>
    Module<(
        &'r Live<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, Grouped<In, Out, Chips, X>>
where
    X::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = Live<(), R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'r Live<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) -> Self::Output {
        grouped::linear_prefix(device, input, output, &self.affine.weight)
    }
}

/// Allocate the usual row envelope and initialize only its checked work prefix. The owned result
/// carries that interval; allocation rows outside it are not initialized or exposed as work.
impl<'x, 'r, In: AxisName, Out: AxisName, R: AxisName, B: AxisName, Chips: M + 'static, X: Memory>
    Module<&'r Live<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>>
    for Linear<In, Out, Chips, Grouped<In, Out, Chips, X>>
where
    X::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = Live<HbmTensor<bf16, Chips, m![R, Out]>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'r Live<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
    ) -> Live<HbmTensor<bf16, Chips, m![R, Out]>, R> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output)).with(output)
    }
}
