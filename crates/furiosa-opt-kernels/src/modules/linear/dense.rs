//! A weight with its optional bias, which every form of weight projects by.

use crate::Module;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::functional::linear::{self, linear};
use crate::tensor::{memory::Transfer, prelude::*};

/// Projection coefficients in the device form a projection computes with.
#[derive(Clone, DeviceSend, Transfer)]
pub struct Linear<W, B = ()> {
    /// Projection weights in [output, input] order, or a quantized form of them.
    pub weight: W,
    /// Per-output offsets, `()` for none.
    pub bias: B,
}

impl<W, B> Linear<W, B> {
    /// Retain the weight and bias representations for the selected projection form.
    pub const fn new(weight: W, bias: B) -> Self {
        Self { weight, bias }
    }
}

impl<I, Y, W, B> Module<I> for Linear<W, B>
where
    for<'a> (I, &'a W, &'a B): linear::Linear<Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: I) -> Y {
        linear(device, (input, &self.weight, &self.bias))
    }
}

/// Rows by coefficients that no function projects yet, with zero or one bias tensor.
impl<D: Scalar, W: Scalar, I: AxisName, O: AxisName, R: AxisName, const BIAS: usize>
    Module<&HbmTensor<D, m![1], m![R, I]>>
    for Linear<HbmTensor<W, m![1], m![O, I]>, [HbmTensor<W, m![1], m![O]>; BIAS]>
{
    type Output = HbmTensor<D, m![1], m![R, O]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, m![1], m![R, I]>) -> Self::Output {
        const { assert!(BIAS <= 1) };
        todo!("NPU affine projection over contiguous rows")
    }
}

/// The same coefficients where one axis may be both the input's and the output's.
impl<D: Scalar, W: Scalar, I: AxisName, O: AxisName, R: AxisName, const BIAS: usize>
    Module<&HbmTensor<D, m![1], m![R, I]>>
    for Linear<
        HbmTensor<W, m![1], m![{ Symbol<Outputs<O>> }, { Symbol<Inputs<I>> }]>,
        [HbmTensor<W, m![1], m![{ Symbol<Outputs<O>> }]>; BIAS],
    >
{
    type Output = HbmTensor<D, m![1], m![R, O]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, m![1], m![R, I]>) -> Self::Output {
        const { assert!(BIAS <= 1) };
        todo!("NPU affine projection over contiguous rows")
    }
}
